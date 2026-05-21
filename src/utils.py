#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数模块

提供文本处理相关的工具函数，包括段落切分、规范化等。
"""

import os
import re
import json
from typing import Any, List, Optional


# 正则表达式模式
ALPHABET_PATTERN = re.compile(r"[A-Za-z]")
"""匹配字母的正则表达式模式，用于检测文本是否包含字母"""

FOOTNOTE_PATTERN = re.compile(r"\[\^\d+\^\]")
"""匹配脚注标记的正则表达式模式，用于清理脚注"""

# 句子结束标点符号
SENTENCE_END_PUNCTUATION = ".!?:。！？："
"""句子结束标点符号集合，用于检测句子边界"""

# JSON 块匹配正则表达式
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.S)
"""匹配 JSON 块的正则表达式模式"""


def get_paragraphs(text: str) -> List[str]:
    """
    将文本按双换行符分割为段落列表
    
    Args:
        text: 输入的文本
        
    Returns:
        段落列表
    """
    segments = []
    paragraphs = re.split(r'\n\n', text)
    for paragraph in paragraphs:
        paragraph = normalize_segment(paragraph)
        if paragraph:
            segments.append(paragraph)
    return segments


def normalize_segment(paragraph: str) -> Optional[str]:
    """
    规范化段落文本，确保以字母开头并以标点符号结尾
    
    处理流程：
    1. 去除首尾空白
    2. 找到第一个字母位置
    3. 移除脚注标记
    4. 规范化空白字符
    5. 确保以句子结束标点结尾
    
    Args:
        paragraph: 输入的段落文本
        
    Returns:
        规范化后的段落文本，如果无法规范化则返回 None
    """
    stripped_paragraph = paragraph.strip()
    if not stripped_paragraph:
        return None
    
    # 找到第一个字母的位置
    start_match = ALPHABET_PATTERN.search(stripped_paragraph)
    if not start_match:
        return None
    
    candidate = stripped_paragraph[start_match.start():].strip()
    if not candidate:
        return None
    
    # 移除脚注标记
    candidate = FOOTNOTE_PATTERN.sub("", candidate)
    # 规范化空白字符（多个空白字符替换为单个空格）
    candidate = re.sub(r"\s+", " ", candidate).strip()
    
    # 确保包含字母
    if not ALPHABET_PATTERN.search(candidate):
        return None
    
    # 找到最后一个句子结束标点，并截取到该位置
    punctuation_match = re.search(
        rf"[{re.escape(SENTENCE_END_PUNCTUATION)}](?!.*[{re.escape(SENTENCE_END_PUNCTUATION)}])",
        candidate
    )
    if punctuation_match:
        candidate = candidate[:punctuation_match.end()]
    
    # 移除末尾重复的标点符号
    candidate = re.sub(
        rf"([{re.escape(SENTENCE_END_PUNCTUATION)}])\1+$",
        r"\1",
        candidate
    ).strip()
    
    return candidate or None


def split_response_into_segments(response_text: str) -> List[str]:
    """
    将响应文本分割为多个段落（segments）
    
    按双换行符分割，然后对每个段落进行规范化处理，
    只保留能够成功规范化的段落。
    
    Args:
        response_text: 输入的响应文本
        
    Returns:
        规范化后的段落列表
    """
    if not response_text:
        return []
    
    # 按双换行符分割
    raw_segments = re.split(r"\n\s*\n", response_text.strip())
    normalized_segments: List[str] = []
    
    for segment in raw_segments:
        trimmed_segment = normalize_segment(segment)
        if trimmed_segment:
            normalized_segments.append(trimmed_segment)
    
    return normalized_segments


def clean_sentence(sentence: str) -> Optional[str]:
    """
    清理单个句子文本
    
    处理流程：
    1. 移除脚注标记
    2. 去除首尾空白
    3. 规范化空白字符
    4. 移除开头的列表标记（-、•、* 等）
    5. 找到第一个字母位置
    6. 确保以句子结束标点结尾
    
    Args:
        sentence: 输入的句子文本
        
    Returns:
        清理后的句子文本，如果无法清理则返回 None
    """
    # 移除脚注标记
    cleaned_sentence = FOOTNOTE_PATTERN.sub("", sentence)
    cleaned_sentence = cleaned_sentence.strip()
    
    if not cleaned_sentence:
        return None
    
    # 规范化空白字符
    cleaned_sentence = re.sub(r"\s+", " ", cleaned_sentence)
    # 移除开头的列表标记
    cleaned_sentence = cleaned_sentence.lstrip("-•* ").strip()
    
    if not cleaned_sentence:
        return None
    
    # 找到第一个字母的位置
    match = ALPHABET_PATTERN.search(cleaned_sentence)
    if not match:
        return None
    
    cleaned_sentence = cleaned_sentence[match.start():].strip()
    if not cleaned_sentence:
        return None
    
    # 找到最后一个句子结束标点
    punctuation_match = re.search(
        rf"[{re.escape(SENTENCE_END_PUNCTUATION)}](?!.*[{re.escape(SENTENCE_END_PUNCTUATION)}])",
        cleaned_sentence,
    )
    if punctuation_match:
        cleaned_sentence = cleaned_sentence[:punctuation_match.end()]
    
    # 移除末尾重复的标点符号
    cleaned_sentence = re.sub(
        rf"([{re.escape(SENTENCE_END_PUNCTUATION)}])\1+$",
        r"\1",
        cleaned_sentence
    ).strip()
    
    return cleaned_sentence or None


def safe_extract_json(text: str) -> Optional[Any]:
    """
    从文本中安全提取 JSON 数据，支持损坏的 JSON 格式
    
    支持多种格式：
    - 单个 JSON 对象（dict）
    - JSON 数组（list）
    - JSONL 格式（每行一个 JSON 对象）
    - 文本中的多个 JSON 对象
    - 损坏的 JSON（使用 json_repair 自动修复）
    
    优先级：
    1. 首先尝试解析整个文本为单个 JSON（对象或数组）
    2. 如果失败，尝试使用 json_repair 修复后解析
    3. 尝试按行解析（JSONL 格式）
    4. 最后尝试使用正则表达式提取并修复 JSON 对象
    
    Args:
        text: 输入的文本，可能包含 JSON 数据（可能格式不正确）
        
    Returns:
        解析后的 JSON 对象，可能是：
        - dict: 单个 JSON 对象
        - list: JSON 数组或 JSONL 多个对象的列表
        - 其他 JSON 可序列化类型（str, int, float, bool 等）
        如果无法提取则返回 None
    """
    if not text or not text.strip():
        return None
    
    text = text.strip()
    
    # 移除 markdown 代码块标记（如果存在）
    # 支持 ```json 和 ``` 两种格式
    text = re.sub(r'^```(?:json)?\n?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\n?```$', '', text)
    text = text.strip()
    
    # 尝试解析为单个 JSON 对象或数组（最高优先级）
    try:
        parsed = json.loads(text)
        # 如果是列表或字典，直接返回
        if isinstance(parsed, (list, dict)):
            return parsed
        # 其他类型也返回（str, int, float, bool, None 等）
        return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    
    # 尝试使用 json_repair 修复后解析
    try:
        from json_repair import repair_json
        repaired_text = repair_json(text)
        parsed = json.loads(repaired_text)
        if isinstance(parsed, (list, dict)):
            return parsed
        return parsed
    except (ImportError, Exception):
        # 如果 json_repair 不可用或修复失败，继续其他方法
        pass
    
    # 尝试按行解析（JSONL 格式）
    # 检查是否是 JSONL 格式（每行一个完整的 JSON 对象或数组）
    lines = text.split('\n')
    objs = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            objs.append(obj)
        except (json.JSONDecodeError, ValueError):
            # 尝试修复该行后解析
            try:
                from json_repair import repair_json
                repaired_line = repair_json(line)
                obj = json.loads(repaired_line)
                objs.append(obj)
            except (ImportError, Exception):
                continue
    
    if objs:
        # 如果有多行且都是列表，可能需要合并（但这里保持原样）
        # 如果只有一行，返回该对象；否则返回列表
        return objs if len(objs) > 1 else objs[0]
    
    # 回退：尝试使用正则表达式提取 JSON 对象或数组
    # 首先尝试匹配数组
    array_pattern = re.compile(r'\[[\s\S]*?\]', re.MULTILINE)
    array_matches = array_pattern.findall(text)
    if array_matches:
        # 尝试解析找到的数组，优先选择最长的（最可能是完整的）
        array_matches.sort(key=len, reverse=True)
        for match in array_matches:
            try:
                obj = json.loads(match)
                if isinstance(obj, list):
                    return obj
            except (json.JSONDecodeError, ValueError):
                # 尝试修复后解析
                try:
                    from json_repair import repair_json
                    repaired_match = repair_json(match)
                    obj = json.loads(repaired_match)
                    if isinstance(obj, list):
                        return obj
                except (ImportError, Exception):
                    continue
    
    # 尝试匹配对象
    blocks = JSON_BLOCK_RE.findall(text)
    objs = []
    for block in blocks:
        try:
            obj = json.loads(block)
            objs.append(obj)
        except (json.JSONDecodeError, ValueError):
            # 尝试修复后解析
            try:
                from json_repair import repair_json
                repaired_block = repair_json(block)
                obj = json.loads(repaired_block)
                objs.append(obj)
            except (ImportError, Exception):
                continue
    
    if not objs:
        return None
    return objs if len(objs) > 1 else objs[0]
