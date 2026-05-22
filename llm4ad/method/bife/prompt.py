from __future__ import annotations

import copy
from typing import List, Dict

from ...base import *


class EoHPrompt:
    @classmethod
    def create_instruct_prompt(cls, prompt: str) -> List[Dict]:
        content = [
            {'role': 'system', 'message': cls.get_system_prompt()},
            {'role': 'user', 'message': prompt}
        ]
        return content

    @classmethod
    def get_system_prompt(cls) -> str:
        return ''

    @classmethod
    def get_prompt_i1(cls, task_prompt: str, template_function: Function):
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prompt content
        prompt_content = f'''{task_prompt}
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}. 
2. Next, implement the following Python function:
{str(temp_func)}
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_e1(cls, task_prompt: str, indivs: List[Function], template_function: Function):
        for indi in indivs:
            assert hasattr(indi, 'algorithm')
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prompt content for all individuals
        indivs_prompt = ''
        for i, indi in enumerate(indivs):
            indi.docstring = ''
            indivs_prompt += f'No. {i + 1} algorithm and the corresponding code are:\n{indi.algorithm}\n{str(indi)}'
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have {len(indivs)} existing algorithms with their codes as follows:
{indivs_prompt}
Please help me create a new algorithm that has a totally different form from the given ones. 
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Next, implement the following Python function:
{str(temp_func)}
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_e2(cls, task_prompt: str, indivs: List[Function], template_function: Function):
        for indi in indivs:
            assert hasattr(indi, 'algorithm')

        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prompt content for all individuals
        indivs_prompt = ''
        for i, indi in enumerate(indivs):
            indi.docstring = ''
            indivs_prompt += f'No. {i + 1} algorithm and the corresponding code are:\n{indi.algorithm}\n{str(indi)}'
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have {len(indivs)} existing algorithms with their codes as follows:
{indivs_prompt}
Please help me create a new algorithm that has a totally different form from the given ones but can be motivated from them.
1. Firstly, identify the common backbone idea in the provided algorithms. 
2. Secondly, based on the backbone idea describe your new algorithm in one sentence. The description must be inside within boxed {{}}.
3. Thirdly, implement the following Python function:
{str(temp_func)}
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_m1(cls, task_prompt: str, indi: Function, template_function: Function):
        assert hasattr(indi, 'algorithm')
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''

        # create prmpt content
        prompt_content = f'''{task_prompt}
I have one algorithm with its code as follows. Algorithm description:
{indi.algorithm}
Code:
{str(indi)}
Please assist me in creating a new algorithm that has a different form but can be a modified version of the algorithm provided.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Next, implement the following Python function:
{str(temp_func)}
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_m2(cls, task_prompt: str, indi: Function, template_function: Function):
        assert hasattr(indi, 'algorithm')
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have one algorithm with its code as follows. Algorithm description:
{indi.algorithm}
Code:
{str(indi)}
Please identify the main algorithm parameters and assist me in creating a new algorithm that has a different parameter settings of the score function provided.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Next, implement the following Python function:
{str(temp_func)}
Do not give additional explanations.'''
        return prompt_content

    
    # ======================== 新增算子 m3 ========================
    @classmethod
    def get_prompt_branching(cls,
                      task_prompt: str,
                      pred_algo: Function,    # fitness 最高
                      sharp_algo: Function,   # scores 熵最低
                      template_function: Function):
        assert hasattr(pred_algo, 'algorithm')
        assert hasattr(sharp_algo, 'algorithm')

        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        pred_algo.docstring = ''
        sharp_algo.docstring = ''

        prompt_content = f'''{task_prompt}
Algorithm A (best fitness): {pred_algo.algorithm}
{str(pred_algo)}
Algorithm B (lowest score entropy, strongest discrimination): {sharp_algo.algorithm}
{str(sharp_algo)}
Create a new algorithm combining A's branching decision accuracy with B's score sharpening ability.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Next, implement the following Python function:
{str(temp_func)}
Do not give additional explanations.'''
        return prompt_content



class BayesEoHPrompt:
    @classmethod
    def create_instruct_prompt(cls, prompt: str) -> List[Dict]:
        content = [
            {'role': 'system', 'message': cls.get_system_prompt()},
            {'role': 'user', 'message': prompt}
        ]
        return content

    @classmethod
    def get_system_prompt(cls) -> str:
        return ''

    @classmethod
    def get_prompt_i1(cls, task_prompt: str, template_function: Function):
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prompt content
        prompt_content = f'''{task_prompt}
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}. 
2. Second, specify the hyperparameters of your algorithm in JSON format. The hyperparameters should be key-value pairs where keys are parameter names and values are default values. Format: {{"param1": value1, "param2": value2, ...}}
3. Next, implement the following Python function:
{str(temp_func)}
Define hyperparameters as variables at the start of Python function body. Do not use magic numbers.
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_e1(cls, task_prompt: str, indivs: List[Function], template_function: Function):
        for indi in indivs:
            assert hasattr(indi, 'algorithm')
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prompt content for all individuals
        indivs_prompt = ''
        for i, indi in enumerate(indivs):
            indi.docstring = ''
            indivs_prompt += f'No. {i + 1} algorithm and the corresponding code are:\n{indi.algorithm}\n{str(indi)}'
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have {len(indivs)} existing algorithms with their codes as follows:
{indivs_prompt}
Please help me create a new algorithm that has a totally different form from the given ones. 
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Second, specify the hyperparameters of your algorithm in JSON format. The hyperparameters should be key-value pairs where keys are parameter names and values are default values. Format: {{"param1": value1, "param2": value2, ...}}
3. Next, implement the following Python function:
{str(temp_func)}
Define hyperparameters as variables at the start of Python function body. Do not use magic numbers.
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_e2(cls, task_prompt: str, indivs: List[Function], template_function: Function):
        for indi in indivs:
            assert hasattr(indi, 'algorithm')

        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prompt content for all individuals
        indivs_prompt = ''
        for i, indi in enumerate(indivs):
            indi.docstring = ''
            indivs_prompt += f'No. {i + 1} algorithm and the corresponding code are:\n{indi.algorithm}\n{str(indi)}'
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have {len(indivs)} existing algorithms with their codes as follows:
{indivs_prompt}
Please help me create a new algorithm that has a totally different form from the given ones but can be motivated from them.
1. Firstly, identify the common backbone idea in the provided algorithms. 
2. Secondly, based on the backbone idea describe your new algorithm in one sentence. The description must be inside within boxed {{}}.
3. Thirdly, specify the hyperparameters of your algorithm in JSON format. The hyperparameters should be key-value pairs where keys are parameter names and values are default values. Format: {{"param1": value1, "param2": value2, ...}}
4. Fourthly, implement the following Python function:
{str(temp_func)}
Define hyperparameters as variables at the start of Python function body. Do not use magic numbers.
Do not give additional explanations.'''
        return prompt_content


#     @classmethod
#     def get_prompt_e3(cls, task_prompt: str, indivs: List[Function], template_function: Function):
#         """
#         把鲁棒性最好的和适应度最好的算法做一个融合
#         """
#         for indi in indivs:
#             assert hasattr(indi, 'algorithm')
#         # template
#         temp_func = copy.deepcopy(template_function)
#         temp_func.body = ''
#         # create prompt content for all individuals
#         indivs_prompt = ''
#         for i, indi in enumerate(indivs):
#             indi.docstring = ''
#             indivs_prompt += f'No. {i + 1} algorithm and the corresponding code are:\n{indi.algorithm}\n{str(indi)}'
#         # create prmpt content
#         prompt_content = f'''{task_prompt}
# I have {len(indivs)} existing algorithms with their codes as follows:
# {indivs_prompt}
# No. 1 algorithm has the best performance, and No. 2 algorithm has the best parameter robustness. 
# Please help me design a totally new algorithm that combines the advantages of both.
# 1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
# 2. Second, specify the hyperparameters of your algorithm in JSON format. The hyperparameters should be key-value pairs where keys are parameter names and values are default values. Format: {{"param1": value1, "param2": value2, ...}}
# 3. Next, implement the following Python function:
# {str(temp_func)}
# Define hyperparameters as variables at the start of Python function body. Do not use magic numbers.
# Do not give additional explanations.'''


        # return prompt_content

    
    @classmethod
    def get_prompt_m3(cls, task_prompt: str, indi: Function, template_function: Function):
        
        """
        基于算法对instances的泛化性和算法的参数敏感性，调整算法
        """
        assert hasattr(indi, 'algorithm')
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''

        # create prmpt content
        prompt_content = f'''{task_prompt}
I have one algorithm with its code as follows. Algorithm description:
{indi.algorithm}
Code:
{str(indi)}
The std of the algorithm's scores for all instances is {indi.std}, and the prediction variance (parameter sensitivity) is sens = {indi.sens}. Both have been normalized within the current population to the range [0, 1].
If std is high and sens is low, the algorithm logic has poor generalization. If both are high, the parameter design leads to poor generalization.
Based on this, please create a new algorithm by modifying the original one.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Second, specify the hyperparameters of your algorithm in JSON format. The hyperparameters should be key-value pairs where keys are parameter names and values are default values. Format: {{"param1": value1, "param2": value2, ...}}
3. Next, implement the following Python function:
{str(temp_func)}
Define hyperparameters as variables at the start of Python function body. Do not use magic numbers.
Do not give additional explanations.'''
        return prompt_content


    @classmethod
    def get_prompt_m1(cls, task_prompt: str, indi: Function, template_function: Function):
        assert hasattr(indi, 'algorithm')
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''

        # create prmpt content
        prompt_content = f'''{task_prompt}
I have one algorithm with its code as follows. Algorithm description:
{indi.algorithm}
Code:
{str(indi)}
Please assist me in creating a new algorithm that has a different form but can be a modified version of the algorithm provided.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Second, specify the hyperparameters of your algorithm in JSON format. The hyperparameters should be key-value pairs where keys are parameter names and values are default values. Format: {{"param1": value1, "param2": value2, ...}}
3. Next, implement the following Python function:
{str(temp_func)}
Define hyperparameters as variables at the start of Python function body. Do not use magic numbers.
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_m2(cls, task_prompt: str, indi: Function, template_function: Function):
        assert hasattr(indi, 'algorithm')
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have one algorithm with its code as follows. Algorithm description:
{indi.algorithm}
Code:
{str(indi)}
Please identify the main algorithm parameters and assist me in creating a new algorithm that has a different parameter settings of the score function provided.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Second, specify the hyperparameters of your algorithm in JSON format. The hyperparameters should be key-value pairs where keys are parameter names and values are default values. Format: {{"param1": value1, "param2": value2, ...}}
3. Next, implement the following Python function:
{str(temp_func)}
Define hyperparameters as variables at the start of Python function body. Do not use magic numbers.
Do not give additional explanations.'''
        return prompt_content
