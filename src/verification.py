#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
事实验证模块

提供基于检索证据和关系对的事实验证功能。
"""

import json
from typing import Any, Dict, Iterable, List, Optional, Union
from API import APIClient
import os
# 从集中管理的 prompt 模块导入
from get_all_prompt import VERIFICATION_PROMPT


class Verifier:
    """事实验证器类，用于基于检索证据和关系对验证声明"""
    
    def __init__(self, api_client: APIClient):
        """
        初始化事实验证器
        
        Args:
            api_client: APIClient 实例，用于调用 API 进行事实验证
        """
        self.api_client = api_client
    
    def verify_claim(
        self,
        sentence: str,
        evidence: Union[str, List[str]],
        pairs: List[List[str]],
        **kwargs
    ) -> Optional[Any]:
        """
        基于检索证据和关系对验证声明
        
        Args:
            sentence: 待验证的声明文本
            evidence: 检索到的证据，可以是字符串或字符串列表
            pairs: 关系对列表，格式为 [["head", "tail"], ...]
            **kwargs: 其他可选参数（如 question、sentence 等上下文信息）
            
        Returns:
            验证结果，格式由 prompt 和 API 返回决定
            如果 API 调用失败则返回 None
        """
        # 格式化证据输入
        if isinstance(evidence, str):
            evidence_text = evidence
        elif isinstance(evidence, list):
            evidence_text = "\n".join([f"- {e}" for e in evidence if isinstance(e, str) and e.strip()])
        else:
            evidence_text = str(evidence)
        
        # 格式化关系对
        pairs_text = json.dumps(pairs, ensure_ascii=False, indent=2)
        
        # 构建提示词（后续会完善 prompt）
        if VERIFICATION_PROMPT and VERIFICATION_PROMPT.strip():
            try:
                prompt = VERIFICATION_PROMPT.format(
                    sentence=sentence,
                    evidence=evidence_text,
                    pairs=pairs_text,
                    **kwargs
                )
            except:
                raise ValueError("Invalid prompt format")
        
        # 调用 API 进行验证
        response = self.api_client.call_chat_json(prompt=prompt)
        # print(response)
        # print("-"*100)
        # 针对后端错误进行容错处理
        if isinstance(response, list):
            if len(response) == 1:
                first_item = response[0]
                if first_item is None:
                    return None
                if isinstance(first_item, str):
                    lowered = first_item.lower()
                    error_markers = [
                        "error code",
                        "does not exist",
                        "notfounderror",
                        "invalid json content returned by model",
                    ]
                    if any(marker in lowered for marker in error_markers):
                        return None
        
        # 返回验证结果
        return response
    
    def verify_claim_with_sentence(
        self,
        sentence: str,
        evidence: Union[str, List[str]],
        pairs: List[List[str]],
        **kwargs
    ) -> Optional[Any]:
        """
        基于句子、检索证据和关系对验证声明
        
        Args:
            claim: 待验证的声明文本
            sentence: 包含声明的句子文本
            evidence: 检索到的证据，可以是字符串或字符串列表
            pairs: 关系对列表，格式为 [["head", "tail"], ...]
            **kwargs: 其他可选参数
            
        Returns:
            验证结果，格式由 prompt 和 API 返回决定
            如果 API 调用失败则返回 None
        """
        return self.verify_claim(
            evidence=evidence,
            pairs=pairs,
            sentence=sentence,
            **kwargs
        )
    
if __name__ == "__main__":
    api_client = APIClient(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_BASE_URL"])
    verifier = Verifier(api_client)
    
    
    
    
    result = verifier.verify_claim(sentence="The sky is blue", evidence="The sky is blue", pairs=[["sky", "blue"]])
    print(result)