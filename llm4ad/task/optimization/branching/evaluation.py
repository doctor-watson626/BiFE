# Module Name: BranchingEvaluation
# Last Revision: 2025/10/23
# Description: 



from __future__ import annotations

from typing import Any, List
import numpy as np
import math
from llm4ad.base import Evaluation
# from llm4ad.task.optimization.tsp_construct.get_instance import GetData
from llm4ad.task.optimization.branching.template import template_program, task_description


from pathlib import Path
import gzip
import pickle
import pyscipopt



import multiprocessing as mp
from functools import partial
from llm4ad.base.code import TextFunctionProgramConverter, Program

from scipy.stats import gmean
import time

import torch
import torch.nn.functional as F

# from utils import _preprocess_branching_features

__all__ = ['BranchingEvaluation']


from scipy.special import softmax
import numpy as np

import ecole
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product


def normalized_entropy_from_logits(logits):
    if len(logits) == 1:
        return 0.0
    p = softmax(np.array(logits))
    entropy = -np.sum(p * np.log(p + 1e-12))
    return float(entropy / np.log(len(logits)))
    # return float(entropy)
    
        
class BranchingEvaluation(Evaluation):
    """Evaluator for branching policy."""

    def __init__(self,
                 timeout_seconds=30,
                 samples_paths = ["samples_SC"],
                 max_samples_num = 1000,
                 **kwargs):
        
        super().__init__(
            template_program=template_program,  
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )

        self.sample_files = []
        for samples_path in samples_paths:
            self.sample_files.extend(
                [str(path) for path in Path(samples_path).glob("episode_*/sample_*.pkl")]
            )

            self.sample_files.extend(
                [str(path) for path in Path(samples_path).glob("sample_*.pkl")]
            )
        
        import random
        random.shuffle(self.sample_files)
        self.sample_files = self.sample_files[:max_samples_num]
        
        # # 计算beta
        # strong_time_list = []
        # strong_score_list = []
        # for sample_file in self.sample_files:
        #     with gzip.open(sample_file, "rb") as f:
        #         sample = pickle.load(f)
        #     strong_time = sample['strong_time']
        #     strong_score = sample['strong_score']
        #     strong_time_list.append(strong_time)
        #     strong_score_list.append(strong_score)
        

        # self.beta = np.mean(strong_score_list) / np.mean(strong_time_list)

    
    def update(self, new_sample_files):
        """更新评估器"""
        self.sample_files += new_sample_files

    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        # return self.evaluate(callable_func)
        function_name = TextFunctionProgramConverter.text_to_function(program_str).name
        return self.evaluate(program_str, function_name)
    
    # def evaluate(self, eva: callable) -> float:
    def evaluate(self, program_str: str, function_name: str) -> float:

        print(f"Starting evaluation {len(self.sample_files)} samples...")
        try:            
            # 创建部分函数，固定eva参数
            worker_func = partial(self._evaluate_single_sample, program_str = program_str, function_name = function_name)
            
            # 使用进程池并行处理
            with mp.Pool(processes=8) as pool:
                results_list = pool.map(worker_func, self.sample_files)
            
            # 过滤掉None值
            # 不能这么做！！！！一些报错的就去掉，分数会虚高！！！
            score_list = [r[0] for r in results_list]
            entropy_list = [r[1] for r in results_list]
            
            if not score_list:
                print("No valid scores obtained.")
                return None
                
            return np.mean(score_list), np.mean(entropy_list)
            
        except Exception as e:
            import traceback
            print(f"Error during evaluation: {e}")
            traceback.print_exc()
            return None
            

    def pairwise_ranking_loss(self, strong_scores, pred_scores, margin=0.1):
        """计算pairwise ranking loss"""
        target = torch.tensor(strong_scores).view(-1)
        pred = torch.tensor(pred_scores).view(-1)
        
        # 计算所有对的差异矩阵
        # pred_diff[i, j] = pred[i] - pred[j]
        pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
        target_diff = target.unsqueeze(1) - target.unsqueeze(0)
        
        # 创建mask：只考虑target有差异的对
        # 避免target相等的样本对（这些对不提供排序信息）
        mask = (target_diff != 0).float()
        
        # 期望的符号：sign(target_diff)
        # 如果 target[i] > target[j]，期望 pred[i] > pred[j]，即 sign = +1
        # 如果 target[i] < target[j]，期望 pred[i] < pred[j]，即 sign = -1
        expected_sign = torch.sign(target_diff)
        
        # Margin Ranking Loss: max(0, -y * (x1 - x2) + margin)
        # 这里 x1 = pred[i], x2 = pred[j], y = expected_sign
        # 如果 y=1，期望 pred[i] > pred[j]，loss = max(0, -(pred[i]-pred[j]) + margin)
        # 如果 y=-1，期望 pred[i] < pred[j]，loss = max(0, (pred[i]-pred[j]) + margin)
        loss_matrix = F.relu(-expected_sign * pred_diff + margin)
        
        # 应用mask，只计算有效对
        loss_matrix = loss_matrix * mask
        
        
        # 除以有效对的数量
        num_pairs = mask.sum()
        if num_pairs > 0:
            return loss_matrix.sum() / num_pairs
        else:
            return torch.tensor(0.0, device=pred.device)
    

    def _pairwise_ranking_loss_numpy(self, strong_scores, pred_scores, margin=0.1):
        """纯NumPy实现，避免PyTorch序列化问题"""
        strong = np.array(strong_scores)
        pred = np.array(pred_scores)
        
        # 计算所有对的差异
        pred_diff = pred[:, None] - pred[None, :]
        target_diff = strong[:, None] - strong[None, :]
        
        # 创建mask
        mask = (target_diff != 0).astype(float)
        
        # 期望的符号
        expected_sign = np.sign(target_diff)
        
        # Margin loss
        loss_matrix = np.maximum(0, -expected_sign * pred_diff + margin)
        loss_matrix = loss_matrix * mask
        
        num_pairs = mask.sum()
        if num_pairs > 0:
            return loss_matrix.sum() / num_pairs
        else:
            return 0.0

    def _evaluate_single_sample(self, sample_file: str, program_str: str, function_name: str) -> float:
        """单个样本的评估函数，用于多进程调用"""
        try:
            
            # 1. 重新编译程序代码
            all_globals_namespace = {}
            exec(program_str, all_globals_namespace)
            
            # 2. 获取评估函数
            eva = all_globals_namespace[function_name]
            
            with gzip.open(sample_file, "rb") as f:
                sample = pickle.load(f)
            
            if len(sample) == 5:
                khalil_features, node_observation, action, action_set, scores = sample
                try:
                    variable_features = node_observation.variable_features
                except:
                    variable_features = node_observation.column_features
                
                variable_features = variable_features[action_set, :]

                assert variable_features.shape[0] == khalil_features.shape[0]
            
            elif len(sample) == 4:
                khalil_features, action, action_set, scores = sample
            
            
            
            # 使用拼接feature
            # features = np.concatenate([variable_features, khalil_features], axis=1)
            
            # khalil feature
            features = khalil_features

            # 归一化features
            # features = _preprocess_branching_features(features)
            
            pred_scores = []
            for i in range(len(scores)):
                pred_score = eva(features[i,:])
                pred_scores.append(pred_score)

            # pred_scores = eva(features)
            

            # entropy
            # entropy越小越好
            entropy = normalized_entropy_from_logits(pred_scores)


            # # 4. 计算ranking loss
            # # 对于strong_scores和pred_scores，pred scores对于每个变量的排序，需要尽可能和strong scores一致
            # # ranking_loss = self.pairwise_ranking_loss(strong_scores, pred_scores, margin=0.1).item()
            
            # ranking_loss = self._pairwise_ranking_loss_numpy(scores, pred_scores, margin=0.001)
            # return -ranking_loss, entropy


            # 4. 计算loss，就看best var是不是一致的
            best_pred_cand = np.nanargmax(pred_scores)      # 这里一定要用nanargmax！！！自动过滤掉nan值
            best_strong_cand = np.argmax(scores)
            if best_pred_cand == best_strong_cand:
                return 1.0, entropy
            else:
                return 0.0, entropy
            

            # # 混合loss
            # ranking_loss = self._pairwise_ranking_loss_numpy(scores, pred_scores, margin=0.001)
            # best_pred_cand = np.argmax(pred_scores)
            # best_strong_cand = np.argmax(scores)
            # if best_pred_cand == best_strong_cand:
            #     return 10.0 - ranking_loss, entropy        # 选的和strong一样最重要
            # else:
            #     return 0.0 - ranking_loss, entropy

            # # 4. 计算mse loss
            # mse_loss = np.mean((np.array(strong_scores) - np.array(pred_scores))**2)
            
            
            # return -mse_loss
            

        except Exception as e:
            import traceback
            print(f"Error processing {sample_file}: {e}")
            traceback.print_exc()
            # return None
            
            # 对于报错的，不能只是一个None，而是给一个超低分
            # return -1e12, 1e12
            return float('-inf'), 1e12
        
        
        
class BranchingEvaluationRL(Evaluation):
    """Evaluator for branching policy."""

    def __init__(self,
                 instances_path,
                 timeout_seconds=120,
                 eva_criteria='opt_time_wallclock',
                 num_workers = 25,
                 instance_num = 20,
                 time_limit = 60,
                 **kwargs):
        
        super().__init__(
            template_program=template_program,  
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )
        self.eva_criteria = eva_criteria
        self.seed_list = [0]
        self.num_workers = num_workers
        
        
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
        
        self.time_limit = time_limit
    
    def update(self, new_sample_files):
        """更新评估器"""
        self.sample_files += new_sample_files

    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        # return self.evaluate(callable_func)
        function_name = TextFunctionProgramConverter.text_to_function(program_str).name
        return self.evaluate(program_str, function_name)
    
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