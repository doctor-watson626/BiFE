import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import random
import importlib.util
import os
import ecole
import numpy as np

def run_single_instance(instance, seed, eva_type=None, rule_file_path=None, init_times=5):
    """运行单个实例和种子的函数"""
    
    try:
        # 根据类型在子进程中加载模块
        eva_func = None
        if eva_type == 'branching_rule' and rule_file_path:
            spec = importlib.util.spec_from_file_location("branching_rule", rule_file_path)
            branching_rule = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(branching_rule)
            # 假设模块中有一个名为 'candidate_variable_score' 的函数
            eva_func = branching_rule.candidate_variable_score  # 根据实际情况调整
            # eva_func = branching_rule.score_all_candidates  # 根据实际情况调整
        
        
        # 导入计算dual Bound的相关信息
        instance_info = None
        
        if "item_placement" in instance or "load_balancing" in instance or "anonymous" in instance:
            instance_json = instance.replace('.mps.gz', '.json')
            with open(instance_json, 'r') as f:
                instance_info = json.load(f)
        
        scip_parameters = {
            "separating/maxrounds": 0,
            "presolving/maxrestarts": 0,
            "limits/time": args.time_limit,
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

        default_env = ecole.environment.Configuring(
                observation_function=None,
                information_function={
                    "nb_nodes": ecole.reward.NNodes(),
                    "time": ecole.reward.SolvingTime(),
                    # "pseudo": ecole.observation.Pseudocosts(),
                    "dual_integral": ecole.reward.DualIntegral(bound_function=lambda model: (0.0, instance_info["dual_bound"])) if instance_info else 0,
                },
                scip_params=scip_parameters,
            )
            
        # 设置环境种子
        default_env.seed(seed)
        
        
        """
        记录Dual Bound Integral
        """ 
        dual_integral = 0
        
        
        if eva_type == 'branching_rule':
            t0 = time.time()
            t0_process = time.process_time()
            
            inference_time = 0
            
            observation, action_set, _, done, info = env.reset(instance)
            
            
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
                
                inference_start_time = time.time()
                scores = []
                for i in range(features.shape[0]):
                    score = eva_func(features[i,:])
                    scores.append(score)        

                # scores = eva_func(features)

                action = action_set[np.nanargmax(scores)]
                
                inference_end_time = time.time()
                inference_time += inference_end_time - inference_start_time
                
                observation, action_set, _, done, info = env.step(action)
                
                dual_integral += info["dual_integral"]
            
            t1_process = time.process_time()
            t1 = time.time()
            m = env.model.as_pyscipopt()



        elif eva_type =='scip':
            t0 = time.time()
            t0_process = time.process_time()
            _, _, _, _, default_info = default_env.reset(instance)
            dual_integral += default_info["dual_integral"]
            _, _, _, _, default_info = default_env.step({})
            dual_integral += default_info["dual_integral"]
            t1_process = time.process_time()
            t1 = time.time()
            m = default_env.model.as_pyscipopt()
        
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
            'dual_integral': -dual_integral,        # 取一个负号，越大越好！
            'inference_time': inference_time
        }
        
        return {
            'instance': instance,
            'seed': seed,
            'eva_type': eva_type,
            'result': exp_dict,
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None
        
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--instances_path', type=str, default='/data/ml4co_instances_test/1_item_placement/test')
    parser.add_argument('--save_dir_name', type=str, default='item', help='存储在rule_file_path文件夹下的文件夹名')
    parser.add_argument('--num_workers', type=int, default=1, help='Number of worker processes')
    parser.add_argument('--num_instances', type=int, default=20, help='Number of instances to evaluate')
    parser.add_argument('--num_seeds', type=int, default=5, help='Number of seeds to evaluate')
    parser.add_argument('--is_scip', action='store_true', help='测试scip还是branching rule')
    parser.add_argument('--rule_file_path', type=str, default='./logs_branching/khalil_item/branching_rule.py')
    parser.add_argument('--init_times', type=int, default=5, help='Number of times to initialize using relpscost')
    parser.add_argument('--time_limit', type=float, default=1000.0, help='time limit')

    args = parser.parse_args()

    # args.is_scip = True
    
    rule_file_dir = os.path.dirname(args.rule_file_path)
    result_dir = f"{rule_file_dir}/{args.save_dir_name}"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    random.seed(0)
    np.random.seed(0)


    # 获取所有实例文件
    instances = [str(f) for f in Path(args.instances_path).glob('*.lp')]
    if not instances:
        instances = [str(f) for f in Path(args.instances_path).glob('*.mps')]
        if not instances:
            instances = [str(f) for f in Path(args.instances_path).glob('*.mps.gz')]
    

    np.random.shuffle(instances)
    instances = instances[:args.num_instances]


    print(f"Found {len(instances)} instances")
    print(f"Using {args.num_workers} workers")

    # 生成所有任务参数（只传递字符串和基本类型）
    all_params = []
    
    
    
    if args.is_scip:
        # 添加 SCIP 默认任务
        # for instance, seed in product(instances, range(args.num_seeds)):
        for seed, instance in product(range(args.num_seeds), instances):
            all_params.append((instance, seed, 'scip', None, args.init_times))

    else:
        # 添加 branching_rule 任务
        # for instance, seed in product(instances, range(args.num_seeds)):
        for seed, instance in product(range(args.num_seeds), instances):
            all_params.append((instance, seed, 'branching_rule', args.rule_file_path, args.init_times))
            # if instance.split('/')[-1].split('.')[0] == 'anonymous_131' and seed == 4:
                # all_params.append((instance, seed, 'branching_rule', args.rule_file_path, args.init_times))

    # 使用 ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        # 提交所有任务
        future_to_params = {
            executor.submit(run_single_instance, instance, seed, eva_type, rule_path, init_times): 
            (instance, seed, eva_type)
            for instance, seed, eva_type, rule_path, init_times in all_params
        }
        
        # 处理完成的任务
        for future in as_completed(future_to_params):
            instance, seed, eva_type = future_to_params[future]
            try:
                result = future.result()
                print(f"Completed - Instance: {Path(instance).name}, "
                      f"Seed: {seed}, EVA: {eva_type}")
                print(f"Result: {result['result']}")

                # 保存结果
                with open(f"{result_dir}/{eva_type}_{Path(instance).name.split('.')[0]}_seed{seed}.json", "w") as f:
                    json.dump(result, f, indent=4)

            except Exception as exc:
                print(f"Task generated an exception: {exc}")