
import time
import ecole
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from scipy.stats import gmean

import numpy as np
import os
import gzip
import pickle
import json

class ExploreThenStrongBranch:
    """
    This custom observation function class will randomly return either strong branching scores (expensive expert)
    or pseudocost scores (weak expert for exploration) when called at every node.
    """

    def __init__(self, expert_probability):
        self.expert_probability = expert_probability
        self.pseudocosts_function = ecole.observation.Pseudocosts()
        self.strong_branching_function = ecole.observation.StrongBranchingScores()

    def before_reset(self, model):
        """
        This function will be called at initialization of the environment (before dynamics are reset).
        """
        self.pseudocosts_function.before_reset(model)
        self.strong_branching_function.before_reset(model)

    def extract(self, model, done):
        """
        Should we return strong branching or pseudocost scores at time node?
        """
        probabilities = [1 - self.expert_probability, self.expert_probability]
        expert_chosen = bool(np.random.choice(np.arange(2), p=probabilities))
        if expert_chosen:
            return (self.strong_branching_function.extract(model, done), True)
        else:
            return (self.pseudocosts_function.extract(model, done), False)

class BranchingEvaluationHF:
    def __init__(self, 
        instances_path, 
        eva_criteria='opt_time_wallclock', 
        instance_num = 20,
        time_limit = 60.0,
        num_workers = 25,
    ):
        """
        instances_path: instance文件路径列表
        eva_criteria: 评价指标，默认是opt_time_wallclock
        {
            'seed': seed,
            'nnodes': m.getNNodes(),
            'nLP_iterations': m.getNLPIterations(),
            'max_depth': m.getMaxDepth(),
            'status': m.getStatus(),
            'gap': m.getGap(),
            'primal_bound': m.getPrimalbound(),
            'dual_bound': m.getDualbound(),
            'primaldualintegral': m.getPrimalDualIntegral(),
            'scip_solve_time': m.getSolvingTime(),
            'scip_presolve_time': m.getPresolvingTime(),
            'opt_time_process': t1_process - t0_process,
            'opt_time_wallclock': t1 - t0,
        }
        """
        
        instances_path_list = [
            str(path) for path in Path(instances_path).glob('*.mps.gz')
        ] + [
            str(path) for path in Path(instances_path).glob('*.mps')
        ] + [
            str(path) for path in Path(instances_path).glob('*.lp')
        ]
        
        import random
        random.seed(0)
        random.shuffle(instances_path_list)
        self.instances_path_list = instances_path_list[:instance_num]
        
        self.eva_criteria = eva_criteria
        
        self.seed_list = [0]

        self.current_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        self.dagger_samples_base_path = f"./samples_dagger/{self.current_time}"
        if not os.path.exists(self.dagger_samples_base_path):
            os.makedirs(self.dagger_samples_base_path)

        self.time_limit = time_limit

        self.dagger_times = 0

        self.num_workers = num_workers

    def evaluate_dagger(self, program_str: str, function_name: str, dagger_times: int) -> float:
        
        self.dagger_times = dagger_times

        # 存储一个实例名称的记录 
        # 将self.instances_path_list中所有路径名称字符串存入一个info文件
        if not os.path.exists(f"{self.dagger_samples_base_path}/{self.dagger_times}"):
            os.makedirs(f"{self.dagger_samples_base_path}/{self.dagger_times}")

        with open(f"{self.dagger_samples_base_path}/{self.dagger_times}/info.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(self.instances_path_list))

        # 并行
        all_params = []
        for seed, instance in product(self.seed_list, self.instances_path_list):
            all_params.append((instance, seed, program_str, function_name))
            
            # 使用 ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            # 提交所有任务
            future_to_params = {
                executor.submit(self._evaluate_dagger_single, instance, seed, program_str, function_name): 
                (instance, seed)
                for instance, seed, program_str, function_name in all_params
            }
            
            # 处理完成的任务
            eva_results = []
            for future in as_completed(future_to_params):
                instance, seed = future_to_params[future]
                try:
                    eva_result = future.result()
                    eva_results.append(eva_result)
                    print(f"Instance {instance} Seed {seed} Result: {eva_result}")

                except Exception as exc:
                    print(f"Task generated an exception: {exc}")
        
        return 10.0 - gmean(eva_results)
    
    def _evaluate_dagger_single(self, instance_path: str, seed: int, program_str: str, function_name: str) -> float:
        try:
            
            # 1. 重新编译程序代码
            all_globals_namespace = {}
            exec(program_str, all_globals_namespace)
            
            # 2. 获取评估函数
            eva_func = all_globals_namespace[function_name]
            
            
            scip_parameters = {
                "separating/maxrounds": 0,
                "presolving/maxrestarts": 0,
                "limits/time": self.time_limit,
            }

            # Note how we can tuple observation functions to return complex state information
            env = ecole.environment.Branching(
                # 环境中观测时，采用哪种观测方式（返回相应的观测结果）
                observation_function=(
                    ExploreThenStrongBranch(expert_probability=0.05), # 自己写的函数，5%调用strong_branching_function，返回strong_score
                    # ecole.observation.NodeBipartite(), # 按照论文中的方式，返回问题的节点二分图观测结果
                    # ecole.observation.Khalil2016(), # 按照论文中的方式，返回问题的节点二分图观测结果
                    ecole.observation.Khalil2016(),
                    ecole.observation.NodeBipartite(),
                ),
                scip_params=scip_parameters, # scip参数设置
            )

            # This will seed the environment for reproducibility
            env.seed(seed)
            
            # instance_name = None
            # if "SC-easy" in instance_path:
            #     instance_name = 'SC'
            # elif "CA-very-easy" in instance_path:
            #     instance_name = 'CA'
            # elif "CFLP-easy" in instance_path:
            #     instance_name = 'CFLP'
            # elif "indset" in instance_path:
            #     instance_name = 'indset'

            episode_counter = instance_path.split('/')[-1].split('.')[0]
            
            # episode_path = f"samples_dagger/{self.current_time}/episode_{episode_counter}"
            episode_path = f'{self.dagger_samples_base_path}/{self.dagger_times}/episode_{episode_counter}'
            
            if not os.path.exists(episode_path):
                os.makedirs(episode_path)


            sample_counter = 0
            t0 = time.time()
            t0_process = time.process_time()
            observation, action_set, _, done, _ = env.reset(instance_path)
            while not done:
                # 动作完全用eva_func，但是随机选一些加入strong收集
                (strong_scores, scores_are_expert), khalil_observation, node_observation = observation
                
                # 存入strong branching数据
                if scores_are_expert:
                    strong_action = action_set[strong_scores[action_set].argmax()]
                    sample_counter += 1
                    data = [khalil_observation.features, node_observation, strong_action, action_set, strong_scores[action_set]]
                    filename = f"{episode_path}/sample_{sample_counter}.pkl"

                    with gzip.open(filename, "wb") as f:
                        pickle.dump(data, f)

                    action = strong_action
                
                else:
                    khalil_features = khalil_observation.features
                    try:
                        variable_features = node_observation.variable_features
                    except:
                        variable_features = node_observation.column_features
                    variable_features = variable_features[action_set, :]
                    
                    
                    # features = np.concatenate([variable_features, khalil_features], axis=1)
                    features = khalil_features

                    
                    # 归一化features
                    # features = _preprocess_branching_features(features)
                    
                    scores = []
                    for i in range(features.shape[0]):
                        score = eva_func(features[i,:])
                        scores.append(score)        

                    # scores = eva_func(features)

                    action = action_set[np.nanargmax(scores)]


                observation, action_set, _, done, _ = env.step(action)
            
            t1_process = time.process_time()
            t1 = time.time()
            m = env.model.as_pyscipopt()
            
            exp_dict = {
                'seed': seed,
                'nnodes': m.getNNodes(),
                'nLP_iterations': m.getNLPIterations(),
                'max_depth': m.getMaxDepth(),
                'status': m.getStatus(),
                'gap': m.getGap(),
                'primal_bound': m.getPrimalbound(),
                'dual_bound': m.getDualbound(),
                'primaldualintegral': m.getPrimalDualIntegral(),
                'scip_solve_time': m.getSolvingTime(),
                'scip_presolve_time': m.getPresolvingTime(),
                'opt_time_process': t1_process - t0_process,
                'opt_time_wallclock': t1 - t0,
            }
            
            return exp_dict[self.eva_criteria]
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return float('inf')


    def _evaluate_single_instance(self, instance_path: str, seed: int, program_str: str, function_name: str) -> float:
        try:
            
            # 1. 重新编译程序代码
            all_globals_namespace = {}
            exec(program_str, all_globals_namespace)
            
            # 2. 获取评估函数
            eva_func = all_globals_namespace[function_name]
            
            
            # 导入计算dual Bound的相关信息
            instance_info = None
            
            if "item_placement" in instance_path or "load_balancing" in instance_path or "anonymous" in instance_path:
                instance_json = instance_path.replace('.mps.gz', '.json')
                with open(instance_json, 'r') as f:
                    instance_info = json.load(f)
            
            
            scip_parameters = {
                "separating/maxrounds": 0,
                "presolving/maxrestarts": 0,
                "limits/time": self.time_limit,
            }

            # Note how we can tuple observation functions to return complex state information
            env = ecole.environment.Branching(
                # 环境中观测时，采用哪种观测方式（返回相应的观测结果）
                observation_function=
                    # ecole.observation.NodeBipartite(), # 按照论文中的方式，返回问题的节点二分图观测结果
                    # ecole.observation.Khalil2016(), # 按照论文中的方式，返回问题的节点二分图观测结果
                    (ecole.observation.Khalil2016(), ecole.observation.NodeBipartite())
                ,
                scip_params=scip_parameters, # scip参数设置
                information_function={
                    "nb_nodes": ecole.reward.NNodes(),
                    "time": ecole.reward.SolvingTime(),
                    # "pseudo": ecole.observation.Pseudocosts(),
                    "dual_integral": ecole.reward.DualIntegral(bound_function=lambda model: (0.0, instance_info["dual_bound"])) if instance_info else 0,
                },
            )

            # This will seed the environment for reproducibility
            env.seed(seed)
            
            
            dual_integral = 0
            t0 = time.time()
            t0_process = time.process_time()
            observation, action_set, _, done, info = env.reset(instance_path)
            
            dual_integral += info["dual_integral"]
            
            while not done:
                khalil_observation, node_observation = observation
                khalil_features = khalil_observation.features
                try:
                    variable_features = node_observation.variable_features
                except:
                    variable_features = node_observation.column_features
                variable_features = variable_features[action_set, :]
                
                
                # features = np.concatenate([variable_features, khalil_features], axis=1)
                features = khalil_features

                
                # 归一化features
                # features = _preprocess_branching_features(features)
                
                scores = []
                for i in range(features.shape[0]):
                    score = eva_func(features[i,:])
                    scores.append(score)        

                # scores = eva_func(features)

                action = action_set[np.nanargmax(scores)]
                observation, action_set, _, done, info = env.step(action)
                
                dual_integral += info["dual_integral"]
                
            
            t1_process = time.process_time()
            t1 = time.time()
            m = env.model.as_pyscipopt()
            
            exp_dict = {
                'seed': seed,
                'nnodes': m.getNNodes(),
                'nLP_iterations': m.getNLPIterations(),
                'max_depth': m.getMaxDepth(),
                'status': m.getStatus(),
                'gap': m.getGap(),
                'primal_bound': m.getPrimalbound(),
                'dual_bound': m.getDualbound(),
                'primaldualintegral': m.getPrimalDualIntegral(),
                'scip_solve_time': m.getSolvingTime(),
                'scip_presolve_time': m.getPresolvingTime(),
                'opt_time_process': t1_process - t0_process,
                'opt_time_wallclock': t1 - t0,
                'dual_integral': -dual_integral         # 注意！！！这里只有dual Integral是越大越好
            }
            
            if self.eva_criteria in ['gap', 'dual_integral']:
                return exp_dict[self.eva_criteria] + 1      # 只有gap和dual Integral可能是0，防止gmean报错
            else:
                return exp_dict[self.eva_criteria]
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return float('inf')
    
    def evaluate(self, program_str: str, function_name: str) -> float:
        
        all_params = []
        for seed, instance in product(self.seed_list, self.instances_path_list):
            all_params.append((instance, seed, program_str, function_name))
            
            # 使用 ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            # 提交所有任务
            future_to_params = {
                executor.submit(self._evaluate_single_instance, instance, seed, program_str, function_name): 
                (instance, seed)
                for instance, seed, program_str, function_name in all_params
            }
            
            # 处理完成的任务
            eva_results = []
            for future in as_completed(future_to_params):
                instance, seed = future_to_params[future]
                try:
                    eva_result = future.result()
                    eva_results.append(eva_result)
                    print(f"Instance {instance} Seed {seed} Result: {eva_result}")

                except Exception as exc:
                    print(f"Task generated an exception: {exc}")
        
        # 只有dual Integral是越大越好
        if self.eva_criteria == 'dual_integral':
            return gmean(eva_results)
        else:
            return 10.0 - gmean(eva_results)
    
    def evaluate_all_population(self, program_str_list: list[str], function_name_list: list[str]) -> list[float]:
        """
        批量评估整个种群
        
        Args:
            program_str_list: 每个个体的程序字符串列表
            function_name_list: 每个个体的函数名列表
        
        Returns:
            list[float]: 每个个体对应的分数 (10.0 - gmean)
        """
        from collections import defaultdict
        
        # 为每个个体收集所有评估结果
        individual_results = defaultdict(list)
        
        # 构建所有评估任务
        all_params = []
        for idx, (program_str, function_name) in enumerate(zip(program_str_list, function_name_list)):
            for seed, instance in product(self.seed_list, self.instances_path_list):
                all_params.append((idx, instance, seed, program_str, function_name))
        
        # 并行执行评估
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            future_to_params = {
                executor.submit(self._evaluate_single_instance, instance, seed, program_str, function_name): 
                (idx, instance, seed)
                for idx, instance, seed, program_str, function_name in all_params
            }
            
            # 收集结果，按个体分组
            cnt = 0
            for future in as_completed(future_to_params):
                idx, instance, seed = future_to_params[future]
                try:
                    eva_result = future.result()
                    individual_results[idx].append(eva_result)
                    if cnt % 10 == 0:
                        print(f"Individual {idx} Instance {instance} Seed {seed} Result: {eva_result}")
                    cnt += 1
                except Exception as exc:
                    print(f"Task generated an exception: {exc}")
                    # 可以根据需要设置一个默认惩罚值
                    individual_results[idx].append(float('inf'))
        
        # 为每个个体计算最终分数
        final_scores = []
        for idx in range(len(program_str_list)):
            if individual_results[idx]:
                # 只有dual Integral是越大越好
                if self.eva_criteria == 'dual_integral':
                    final_score = gmean(individual_results[idx])
                else:
                    final_score = 10.0 - gmean(individual_results[idx])
                    
            else:
                final_score = float('-inf')  # 如果没有成功评估，给予最低分
            final_scores.append(final_score)
        
        return final_scores