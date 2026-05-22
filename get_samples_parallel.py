import gzip
import pickle
from pathlib import Path
import multiprocessing as mp
import threading
import queue
import time
import argparse

import ecole
import numpy as np
import os


def node2mip(obs, model):
    if obs is not None:
        bias = obs.row_features[:, 0]
        constraint_feature = bias.reshape(-1, 1)

        try:
            obj = obs.variable_features[:, 0]
            is_type_binary = obs.variable_features[:, 1]
            is_type_integer = obs.variable_features[:, 2]
            is_type_implicit_integer = obs.variable_features[:, 3]
            is_type_continuous = obs.variable_features[:, 4]
            has_lower_bound = obs.variable_features[:, 5]
            has_upper_bound = obs.variable_features[:, 6]
        except:
            obj = obs.column_features[:, 0]
            is_type_binary = obs.column_features[:, 1]
            is_type_integer = obs.column_features[:, 2]
            is_type_implicit_integer = obs.column_features[:, 3]
            is_type_continuous = obs.column_features[:, 4]
            has_lower_bound = obs.column_features[:, 5]
            has_upper_bound = obs.column_features[:, 6]

        column_list = model.getLPColsData()
        lower_bound = np.array([c.getLb() for c in column_list], dtype=np.float32)
        upper_bound = np.array([c.getUb() for c in column_list], dtype=np.float32)

        variable_feature = np.column_stack([
            is_type_binary,
            is_type_integer,
            is_type_implicit_integer,
            is_type_continuous,
            obj,
            has_lower_bound,
            has_upper_bound,
            lower_bound,
            upper_bound,
        ])

        obs.row_features = constraint_feature
        try:
            obs.variable_features = variable_feature
        except:
            obs.column_features = variable_feature

    return obs


class InstanceObs:
    def __init__(self):
        self.node_bipartite = ecole.observation.NodeBipartite()

    def before_reset(self, model):
        self.node_bipartite.before_reset(model)

    def extract(self, model, done):
        obs = self.node_bipartite.extract(model, done)
        return node2mip(obs, model.as_pyscipopt())


class ExploreThenStrongBranch:
    def __init__(self, expert_probability):
        self.expert_probability = expert_probability
        self.pseudocosts = ecole.observation.Pseudocosts()
        self.strong_scores = ecole.observation.StrongBranchingScores()

    def before_reset(self, model):
        self.pseudocosts.before_reset(model)
        self.strong_scores.before_reset(model)

    def extract(self, model, done):
        if np.random.rand() < self.expert_probability:
            return self.strong_scores.extract(model, done), True
        else:
            return self.pseudocosts.extract(model, done), False


class Worker:
    def __init__(
        self,
        worker_id,
        instances_queue,
        results_queue,
        control_queue,
        stop_event,
        data_max_samples,
        expert_probability=0.05,
        ori_base_seed = 42,
        time_limit=3600,
    ):
        self.worker_id = worker_id
        self.instances_queue = instances_queue
        self.results_queue = results_queue
        self.control_queue = control_queue
        self.stop_event = stop_event
        self.data_max_samples = data_max_samples

        self.base_seed = ori_base_seed + worker_id
        self.epoch = 0

        np.random.seed(self.base_seed)

        self.env = ecole.environment.Branching(
            observation_function=(
                ExploreThenStrongBranch(expert_probability),
                ecole.observation.Khalil2016(),
                # ecole.observation.NodeBipartite(),
                # InstanceObs(),
            ),
            scip_params={
                "separating/maxrounds": 0,
                "presolving/maxrestarts": 0,
                "limits/time": time_limit,
            },
        )

        self.env.seed(self.base_seed)

    def _check_control(self):
        try:
            msg = self.control_queue.get_nowait()
        except queue.Empty:
            return

        if msg[0] == "NEW_EPOCH":
            self.epoch = msg[1]
            seed = self.base_seed + 1000 * self.epoch
            self.env.seed(seed)
            np.random.seed(seed)
            print(f"[Worker {self.worker_id}] switch to epoch {self.epoch}, seed={seed}")

    def run(self):
        collected = 0

        while not self.stop_event.is_set() and collected < self.data_max_samples:
            self._check_control()

            try:
                instance = self.instances_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            obs, action_set, _, done, _ = self.env.reset(instance)

            while not done and not self.stop_event.is_set():
                self._check_control()

                (scores, is_expert), khalil_observation = obs
                action = action_set[scores[action_set].argmax()]

                if is_expert and collected < self.data_max_samples:
                    self.results_queue.put((
                        khalil_observation.features, action, action_set, scores[action_set]
                    ))
                    collected += 1

                obs, action_set, _, done, _ = self.env.step(action)

        print(f"[Worker {self.worker_id}] collected {collected} samples")


def collect_samples_parallel(args):
    ori_base_seed = args.ori_base_seed
    np.random.seed(ori_base_seed)

    samples_path = Path(args.samples_dir)
    samples_path.mkdir(parents=True, exist_ok=True)


    instances = [
        str(path) for path in Path(f"{args.instances_dir}/").glob("*.mps")
    ] + [
        str(path) for path in Path(f"{args.instances_dir}/").glob("*.lp")
    ] + [
        str(path) for path in Path(f"{args.instances_dir}/").glob("*.mps.gz")
    ]

    np.random.shuffle(instances)

    instances_queue = mp.Queue()
    results_queue = mp.Queue()
    control_queue = mp.Queue()
    stop_event = mp.Event()

    for inst in instances:
        instances_queue.put(inst)

    num_workers = min(mp.cpu_count(), 32)
    workers = []

    for i in range(num_workers):
        w = Worker(
            i,
            instances_queue,
            results_queue,
            control_queue,
            stop_event,
            data_max_samples=args.data_max_samples // num_workers + 5,
            ori_base_seed=args.ori_base_seed,
            expert_probability = args.expert_probability,
            time_limit=args.time_limit
        )
        p = mp.Process(target=w.run)
        p.start()
        workers.append(p)

    save_queue = queue.Queue()

    def save_worker():
        while True:
            item = save_queue.get()
            if item is None:
                save_queue.task_done()
                break
            sample_id, data = item
            with gzip.open(samples_path / f"sample_{sample_id}.pkl", "wb") as f:
                pickle.dump(data, f)
            save_queue.task_done()

    saver = threading.Thread(target=save_worker)
    saver.start()

    collected = 0
    epoch = 0

    try:
        while collected < args.data_max_samples:
            try:
                data = results_queue.get(timeout=1.0)
            except queue.Empty:
                # 所有实例都被取光 → 新 epoch
                if instances_queue.empty():
                    epoch += 1
                    print(f"[Main] start epoch {epoch}")

                    for _ in range(num_workers):
                        control_queue.put(("NEW_EPOCH", epoch))

                    for inst in instances:
                        instances_queue.put(inst)
                continue

            sample_id = args.data_start_idx + collected
            save_queue.put((sample_id, data))
            collected += 1

            if collected % 100 == 0:
                print(f"[Main] collected {collected}/{args.data_max_samples}")

    finally:
        stop_event.set()

        # 1. 终止 worker
        for p in workers:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
                p.join()

        # 2. 正确结束保存线程（关键顺序）
        save_queue.put(None)     # ← 先发 sentinel
        save_queue.join()        # ← 再等任务清空
        saver.join()             # ← 最后等线程退出

        # 3. 正确关闭 multiprocessing queues
        for q in (instances_queue, results_queue, control_queue):
            try:
                q.close()
            except Exception:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--samples_dir", type=str, default="./samples/item")
    parser.add_argument("--instances_dir", type=str, default="/data/ml4co_instances/1_item_placement/train")
    parser.add_argument("--data_max_samples", type=int, default=1000)
    # parser.add_argument("--data_max_samples", type=int, default=1000)
    parser.add_argument("--data_start_idx", type=int, default=0)
    parser.add_argument("--ori_base_seed", type=int, default=42)
    parser.add_argument("--expert_probability", type=float, default=0.05)
    parser.add_argument("--time_limit", type=float, default=300)


    args = parser.parse_args()
    import time
    start_time = time.time()
    collect_samples_parallel(args)
    end_time = time.time()
    print("--- %s seconds ---" % (end_time - start_time))
    with open(f"{args.samples_dir}/time.txt", "w") as f:
        f.write(f"{end_time - start_time}\n")