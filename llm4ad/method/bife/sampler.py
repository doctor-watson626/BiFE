from __future__ import annotations

import re
from typing import Tuple, List, Dict

from .prompt import EoHPrompt
from ...base import LLM, SampleTrimmer, Function, Program
from ...base.modify_code import ModifyCode

from typing import Any, Optional
import json

class EoHSampler:
    def __init__(self, llm: LLM, template_program: str | Program):
        self.llm = llm
        self._template_program = template_program

    def get_thought_and_function(self, prompt: str) -> Tuple[str, Function]:
        response = self.llm.draw_sample(prompt)
        thought = self.__class__.trim_thought_from_response(response)
        code = SampleTrimmer.trim_preface_of_function(response)

        function = SampleTrimmer.sample_to_function(code, self._template_program)
        return thought, function

    @classmethod
    def trim_thought_from_response(cls, response: str) -> str | None:
        try:
            pattern = r'\{.*?\}'  # Compared with r'\{(.*)\}'
            # bracketed_texts = re.findall(pattern, response)
            bracketed_texts = re.findall(pattern, response, re.DOTALL)  # 添加 re.DOTALL
            return bracketed_texts[0]
        except:
            return None


class EnhancedEoHSampler(EoHSampler):
    """增强的EoH采样器，支持提取超参数"""
    
    def get_thought_and_function(self, prompt: str) -> Tuple[str, Function, Dict[str, Any]]:
        """
        Returns:
            thought: 算法思想描述
            function: 函数对象
            hyperparameters: 超参数字典 {param_name: default_value}
        """
        # 调用LLM生成代码
        response = self.llm.draw_sample(prompt)
        
        # # 提取thought
        # thought = self.__class__.trim_thought_from_response(response)
        
        # # 提取代码
        # code = SampleTrimmer.trim_preface_of_function(response)
        
        # # 提取超参数信息
        # hyperparameters = self.__class__.extract_hyperparameters(response, code)
        
        
        thought, hyperparams, code = self.__class__.parse_structured_response(response)
        
        # 创建function对象
        function = SampleTrimmer.sample_to_function(code, self._template_program)
        
        return thought, function, hyperparams
    
    @classmethod
    def parse_structured_response(cls, response: str) -> Tuple[Optional[str], Optional[Dict], Optional[str]]:
        """
        按照prompt要求的顺序解析响应
        Returns:
            (thought, hyperparameters, code)
        """
        # 1. 提取thought（第一个花括号中的内容）
        thought = None
        thought_match = re.search(r'\{(.*?)\}', response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()
        
        # 2. 提取超参数（第一个JSON对象，可能在thought之后）
        hyperparams = {}
        # 找到thought之后的内容
        remaining = response
        if thought_match:
            remaining = response[thought_match.end():]
        
        # 在剩余内容中找JSON
        json_match = re.search(r'\{\s*"[^"]+"\s*:\s*[^,}]+\s*(?:,\s*"[^"]+"\s*:\s*[^,}]+\s*)*\}', remaining, re.DOTALL)
        if json_match:
            try:
                hyperparams = json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # 3. 提取代码（剩下的部分）
        code = SampleTrimmer.trim_preface_of_function(response)
        
        return thought, hyperparams, code