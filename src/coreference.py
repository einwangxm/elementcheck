#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
指代消解与可核查性改写模块

提供段落级别的指代消解和可核查性改写功能。
"""

import os
from typing import Any, Dict, List, Optional, Union
from utils import safe_extract_json
from API import APIClient
import json
# 从集中管理的 prompt 模块导入
from get_all_prompt import COREFERENCE_PROMPT

os.environ.setdefault("OPENAI_API_KEY", "")
os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:7777/v1")


class CoreferenceResolver:
    """指代消解与可核查性改写器类，用于对段落进行指代消解和改写"""
    
    def __init__(self, api_client: APIClient):
        """
        初始化指代消解器
        
        Args:
            api_client: APIClient 实例，用于调用 API 进行指代消解和改写
        """
        self.api_client = api_client
    
    def resolve_sentences(self, question: str, sentences: List[str]) -> List[str]:
        """
        对句子列表进行指代消解和可核查性改写
        
        Args:
            question: 问题文本，用于提供上下文
            sentences: 输入的句子列表
            
        Returns:
            改写后的句子列表，每个元素是一个改写后的句子（不可验证的句子返回空字符串）
            如果 API 调用失败则返回空列表
        """
        if not sentences:
            return []
                
        # 将句子列表格式化为 JSON 字符串
        text_list_json = json.dumps(sentences, ensure_ascii=False)
        
        # 构建提示词（延迟加载，带缓存）
        prompt = COREFERENCE_PROMPT.format(question=question, text_list=text_list_json)
        
        # 调用 API 进行指代消解和改写
        response = self.api_client.call_chat_json(prompt=prompt)
        # 针对后端错误（例如模型不存在、JSON 解析失败）进行容错：
        # APIClient 在全部重试失败时会返回 [str(exc)] 或 [None]，对于这种情况直接返回空列表，避免后续流程继续运行。

        if isinstance(response, list):
            if len(response) == 1:
                first_item = response[0]
                if first_item is None:
                    return []
                if isinstance(first_item, str):
                    lowered = first_item.lower()

                    error_markers = [
                        "Error code",
                        "does not exist",
                        "NotFoundError",
                        "Invalid JSON content returned by model",
                        "Connection Error"
                    ]
                    if any(marker.lower() in lowered for marker in error_markers):
                        print(f'The process of coreference resolution is failed, error: {response}')
                        return []
        
        if response is None:
            return []
        
        # 期望返回的是字符串列表（JSON 数组）
        if isinstance(response, list):
            result = []
            for item in response:
                # 如果元素是字符串，直接添加（包括空字符串，表示不可验证的句子）
                if isinstance(item, str):
                    result.append(item)
                elif isinstance(item, dict):
                    # 尝试从字典中提取文本字段
                    for key in ["rewritten", "output", "result", "text", "sentence"]:
                        if key in item and isinstance(item[key], str):
                            result.append(item[key])
                            break
            return result
        
        # 如果返回的是字符串，尝试解析为 JSON
        if isinstance(response, str):
            try:
                parsed = json.loads(response)
                if isinstance(parsed, list):
                    return [str(item) if item is not None else "" for item in parsed]
            except Exception:
                pass
            # 如果无法解析，作为单个句子返回
            return [response] if response.strip() else []
        
        # 如果返回的是字典，尝试提取列表字段
        if isinstance(response, dict):
            for key in ["output", "result", "sentences", "rewritten", "text_list"]:
                if key in response:
                    value = response[key]
                    if isinstance(value, list):
                        return [str(item) if item is not None else "" for item in value]
                    elif isinstance(value, str):
                        try:
                            parsed = json.loads(value)
                            if isinstance(parsed, list):
                                return [str(item) if item is not None else "" for item in parsed]
                        except Exception:
                            pass
            # 如果没有找到列表字段，返回空列表
            return []
        
        # 其他情况
        raise ValueError(f"Unsupported response format: {type(response)}")
    
    def resolve_paragraph(
        self,
        question: str,
        paragraph: str,
        sentence_splitter=None
    ) -> List[str]:
        """
        对单个段落进行指代消解和可核查性改写
        
        需要先将段落分割为句子列表，然后调用 resolve_sentences
        
        Args:
            question: 问题文本，用于提供上下文
            paragraph: 输入的段落文本
            sentence_splitter: 句子分割器（SentenceSplitter 实例），如果为 None 则使用简单分割
            
        Returns:
            改写后的句子列表，每个元素是一个改写后的句子（不可验证的句子返回空字符串）
        """
        if not paragraph or not paragraph.strip():
            return []
        
        # 如果提供了句子分割器，使用它分割段落
        if sentence_splitter is not None:
            sentences = sentence_splitter.split_paragraph_to_sentences(paragraph)
        else:
            # 简单分割：按句号、问号、感叹号分割
            import re
            from utils import SENTENCE_END_PUNCTUATION
            # 使用正则表达式分割句子
            pattern = rf'[{"".join([re.escape(p) for p in SENTENCE_END_PUNCTUATION])}]'
            raw_sentences = re.split(pattern, paragraph)
            sentences = [s.strip() for s in raw_sentences if s.strip()]
        
        if not sentences:
            return []
        
        return self.resolve_sentences(question, sentences)
    

    
    def resolve_text(
        self,
        question: str,
        text: Union[str, List[str]],
        sentence_splitter=None
    ) -> List[str]:
        """
        对文本进行指代消解和改写
        
        Args:
            question: 问题文本，用于提供上下文
            text: 输入的文本，可以是字符串或句子列表
            sentence_splitter: 句子分割器（SentenceSplitter 实例）
                - 如果 text 是字符串，必须提供 sentence_splitter 来分割句子
                - 如果 text 是句子列表，sentence_splitter 将被忽略
            
        Returns:
            改写后的句子列表，每个元素是一个改写后的句子（不可验证的句子返回空字符串）
            
        Raises:
            ValueError: 如果 text 是字符串但未提供 sentence_splitter
        """
        if isinstance(text, str):
            if sentence_splitter is None:
                raise ValueError("string text need to provide sentence_splitter to split sentences")
            return self.resolve_paragraph(question, text, sentence_splitter)
        elif isinstance(text, list):
            # 如果输入已经是句子列表，直接处理，不需要分割
            return self.resolve_sentences(question, text)
        else:
            raise ValueError(f"Unsupported input type: {type(text)}, should be str or List[str]")



if __name__ == "__main__":
    question = "What is the test about?"
    text_list = "[This is a test. This is a test. This is a test., This is a test. This is a test. This is a test.]"
    print(text_list)
    print(safe_extract_json(text_list))
    # print(json.dumps(text_list, ensure_ascii=False))
    
    coreference_resolver = CoreferenceResolver(APIClient(api_key=os.environ['OPENAI_API_KEY'],
                                    base_url=os.environ['OPENAI_BASE_URL'],
                                    model='gpt-4o',
                                    max_retries=3))
    print(coreference_resolver.resolve_text(question, safe_extract_json(text_list)))
