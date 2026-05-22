from __future__ import annotations

import math
from threading import Lock
from typing import List
import numpy as np

from ...base import *

import random

class Population:
    def __init__(self,
        pop_size,
        generation=0,
        pop: List[Function] | Population | None = None,
        use_bifidelity=False,
        hf_selection_weight=1.0,
    ):
        if pop is None:
            self._population = []
        elif isinstance(pop, list):
            self._population = pop
        else:
            self._population = pop._population

        self._pop_size = pop_size
        self._lock = Lock()
        self._next_gen_pop = []
        self._generation = generation
        self._use_bifidelity = use_bifidelity
        self._hf_selection_weight = hf_selection_weight

    def __len__(self):
        return len(self._population)

    def __getitem__(self, item) -> Function:
        return self._population[item]

    def __setitem__(self, key, value):
        self._population[key] = value

    @property
    def population(self):
        return self._population

    @property
    def generation(self):
        return self._generation

    @property
    # 精英得分阈值
    # 这里关键问题：是从_population里面筛还是_population + _next_gen_pop里面筛？
    def elite_score_threshold(self):
        # 筛选出有有效 HF 得分的个体
        valid_hf_funcs = [
            f for f in self._population 
            if f.hf_score is not None
        ]
        
        # 如果没有有效的 HF 个体，返回 None 
        if not valid_hf_funcs:
            return None
        
        # 找到 HF 得分最小的个体
        min_hf_func_index = np.argmin(f.hf_score for f in valid_hf_funcs)
        
        # 返回该个体对应的 LF 得分
        return valid_hf_funcs[min_hf_func_index].score
        

    def init_elimate_population_register(self, hf_scores_list):
        """
        一定要在初始化后的survival调用之后，调用这个函数
        args:
            hf_scores_list: hf结果的score list，对于每个个体
        """
        for i in range(len(hf_scores_list)):
            self._population[i].hf_score = hf_scores_list[i]
    
    # def reset_population(self, new_population, new_next_gen_pop):
    #     self._population = new_population
    #     self._next_gen_pop = new_next_gen_pop
        
    

    def _reevalate_register(self, new_scores, new_eval_times, new_next_pop_scores, new_next_pop_eval_times):
        for i in range(len(new_scores)):
            self._population[i].score = new_scores[i]
            self._population[i].evaluate_time = new_eval_times[i]
        
        for i in range(len(new_next_pop_scores)):
            self._next_gen_pop[i].score = new_next_pop_scores[i]
            self._next_gen_pop[i].evaluate_time = new_next_pop_eval_times[i]
            
    def survival(self):
        # 普通EoH
        if not self._use_bifidelity:
            pop = self._population + self._next_gen_pop
            pop = sorted(pop, key=lambda f: f.score, reverse=True)
            self._population = pop[:self._pop_size]
            
        
        # 使用双保真度
        else:
            pop = self._population + self._next_gen_pop
            # 给每个个体分配一个索引 ID
            pop_dict = {i: f for i, f in enumerate(pop)}
            
            # 筛选出有效的 HF 个体（hf_score 不为 None）; inf不需要判断，有inf也行
            valid_hf_items = [
                (idx, f) for idx, f in pop_dict.items() 
                if f.hf_score is not None
            ]
            
            # 还没有 HF
            if not valid_hf_items:
                pop = sorted(pop, key=lambda f: f.score, reverse=True)
                self._population = pop[:self._pop_size]
            
            
            else:
                # 按 hf_score 降序排序
                valid_hf_items = sorted(
                    valid_hf_items, key=lambda x: x[1].hf_score, reverse=True
                )
                
                # 先选择 HF 个体
                selected = []
                # 记录已选中的索引，用set是因为idx not in selected_indices的复杂度为O(1)
                selected_indices = set()
                
                hf_selected_count = min(len(valid_hf_items), self._pop_size)
                for i in range(hf_selected_count):
                    idx, func = valid_hf_items[i]
                    selected.append(func)
                    selected_indices.add(idx)
                
                # 如果 HF 个体不够，从剩余个体中用普通 score 补充
                if len(selected) < self._pop_size:
                    # 筛选出未被选中的、score 不为 inf 的个体
                    remaining_items = [
                        (idx, f) for idx, f in pop_dict.items() 
                        if idx not in selected_indices 
                    ]
                    
                    # 按 score 降序排序
                    remaining_items = sorted(remaining_items, key=lambda x: x[1].score, reverse=True)
                    
                    # 补充需要的数量
                    need_count = self._pop_size - len(selected)
                    for i in range(min(need_count, len(remaining_items))):
                        idx, func = remaining_items[i]
                        selected.append(func)
                        selected_indices.add(idx)
                
                self._population = selected

        self._next_gen_pop = []
        self._generation += 1


    def register_function(self, func: Function):
        # in population initialization, we only accept valid functions
        if self._generation == 0 and func.score is None:
            return
        # if the score is None, we still put it into the population,
        # we set the score to '-inf'
        if func.score is None:
            func.score = float('-inf')
        try:
            self._lock.acquire()
            if self.has_duplicate_function(func):
                func.score = float('-inf')
            # register to next_gen
            self._next_gen_pop.append(func)
            # update: perform survival if reach the pop size
            if len(self._next_gen_pop) >= self._pop_size:
                self.survival()
        except Exception as e:
            return
        finally:
            self._lock.release()

    def has_duplicate_function(self, func: str | Function) -> bool:
        for f in self._population:
            if str(f) == str(func) or func.score == f.score:
                return True
        for f in self._next_gen_pop:
            if str(f) == str(func) or func.score == f.score:
                return True
        return False

    def selection(self) -> Function:
        
        # 普通的EoH
        if not self._use_bifidelity:
            funcs = [f for f in self._population if not math.isinf(f.score)]
            func = sorted(funcs, key=lambda f: f.score, reverse=True)
            p = [1 / (r + len(func)) for r in range(len(func))]
            p = np.array(p)
            p = p / np.sum(p)
            return np.random.choice(func, p=p)

        # 使用双保真度的EoH — 加权混合排序
        else:
            # 筛选掉 score 为 inf 的个体
            valid_funcs = [f for f in self._population if not math.isinf(f.score)]
            if not valid_funcs:
                return None

            w = self._hf_selection_weight

            # LF rank: higher score = better rank (0 = best)
            lf_sorted = sorted(valid_funcs, key=lambda f: f.score, reverse=True)
            lf_rank = {id(f): r for r, f in enumerate(lf_sorted)}
            n_lf = len(lf_sorted)

            # HF rank for those who have valid HF scores
            hf_valid = [f for f in valid_funcs
                        if f.hf_score is not None and not math.isinf(f.hf_score)]
            if hf_valid:
                hf_sorted = sorted(hf_valid, key=lambda f: f.hf_score, reverse=True)
                hf_rank = {id(f): r for r, f in enumerate(hf_sorted)}
                n_hf = len(hf_sorted)

            # 加权混合: w * HF归一化排名 + (1-w) * LF归一化排名
            combined_pairs = []
            for f in valid_funcs:
                norm_lf = 1.0 - lf_rank[id(f)] / max(1, n_lf - 1)
                if hf_valid and id(f) in hf_rank:
                    norm_hf = 1.0 - hf_rank[id(f)] / max(1, n_hf - 1)
                    combined = w * norm_hf + (1 - w) * norm_lf
                else:
                    combined = (1 - w) * norm_lf
                combined_pairs.append((combined, f))

            # 按 combined score 降序排序，rank-based selection
            combined_pairs.sort(key=lambda x: x[0], reverse=True)
            func = [f for _, f in combined_pairs]

            p = [1 / (r + len(func)) for r in range(len(func))]
            p = np.array(p)
            p = p / np.sum(p)
            return np.random.choice(func, p=p)


    def std_sens_norm(self):
        max_std = max(f.std for f in self._population)
        max_sens = max(f.sens for f in self._population)
        for f in self._population:
            f.std = f.std / max_std if max_std != 0 else 0
            f.sens = f.sens / max_sens if max_sens != 0 else 0
    
    def entropy_selection(self) -> Function:
        # 分别选出score最大和entropy最小的function
        best_score_index = np.argmax(f.score for f in self._population)
        best_entropy_index = np.argmin(f.entropy for f in self._population)
        if best_score_index == best_entropy_index:
            return None

        return [
            self._population[best_score_index],
            self._population[best_entropy_index]
        ]

    def bayes_selection(self) -> List[Function]:
        # 分别选出score最大和std最小的function
        best_score_index = np.argmax(f.score for f in self._population)
        best_std_index = np.argmin(f.std for f in self._population)
        if best_score_index == best_std_index:
            return None

        return [
            self._population[best_score_index],
            self._population[best_std_index]
        ]