#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关系抽取模块

提供二元关系抽取功能，从句子中提取实体对（pairs）和指代消解（coref）信息。
"""

import json
from typing import Any, Dict, Iterable, List, Optional, Union
from API import APIClient



# 从集中管理的 prompt 模块导入
from get_all_prompt import RELATION_EXTRACTION_PROMPT

class RelationExtractor:
    """关系抽取器类，用于从句子中提取二元关系和指代消解信息"""
    
    def __init__(self, api_client: APIClient):
        """
        初始化关系抽取器
        
        Args:
            api_client: APIClient 实例，用于调用 API 进行关系抽取
        """
        self.api_client = api_client
    
    def _format_text_input(self, text: Union[str, Iterable[str]]) -> str:
        """
        格式化文本输入为 JSON 格式的字符串列表
        
        Args:
            text: 输入文本，可以是字符串或字符串可迭代对象（如列表）
            
        Returns:
            格式化的 JSON 字符串，如果输入是列表则转换为 JSON 数组字符串
            
        Raises:
            TypeError: 当输入类型不支持时
        """
        if isinstance(text, str):
            return text
        if isinstance(text, Iterable):
            sentences: List[str] = []
            for sentence in text:
                if not isinstance(sentence, str):
                    continue
                stripped_sentence = sentence.strip()
                if stripped_sentence:
                    sentences.append(stripped_sentence)
            return json.dumps(sentences, ensure_ascii=False)

        raise TypeError(f"Unsupported text input type: {type(text)}")
    

    def _extract_entities_from_rel(self, rel: Dict[str, Any]) -> List[str]:
        """
        从单条关系抽取结果中提取实体字符串
        
        提取来源：
        - pairs: 提取 (head, tail) 中的所有实体
        - coref: 提取 (mention, resolved_to) 中的所有实体
        
        Args:
            rel: 关系抽取结果字典，包含 "pairs" 和 "coref" 字段
            
        Returns:
            实体字符串列表（已去重并保持顺序，不区分大小写）
        """
        entities: List[str] = []
        
        # 从 pairs 中提取实体
        for pair in rel.get("pairs", []):
            if len(pair) != 2:
                continue
            h, t = pair
            if isinstance(h, str) and h.strip():
                entities.append(h.strip())
            if isinstance(t, str) and t.strip():
                entities.append(t.strip())
        
        # 从 coref 中提取实体
        for c in rel.get("coref", []):
            if len(c) != 2:
                continue
            m, r = c
            if isinstance(m, str) and m.strip():
                entities.append(m.strip())
            if isinstance(r, str) and r.strip():
                entities.append(r.strip())
        
        # 去重并保持顺序（不区分大小写）
        seen = set()
        deduped = []
        for e in entities:
            key = e.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(e)
        return deduped
    
    def _token_in_text(self, token: str, text: str) -> bool:
        """
        检查 token 是否以"单词"形式出现在 text 中
        
        单词形式要求前后字符非字母（或位于字符串边界）
        例如："cat" 在 "The cat sat" 中匹配，但在 "category" 中不匹配
        
        Args:
            token: 要查找的 token（已转小写）
            text: 目标文本（已转小写）
            
        Returns:
            如果 token 以单词形式出现在 text 中，返回 True；否则返回 False
        """
        start = text.find(token)
        while start != -1:
            end = start + len(token)
            before_ok = start == 0 or not text[start - 1].isalpha()
            after_ok = end == len(text) or not text[end].isalpha()
            if before_ok and after_ok:
                return True
            start = text.find(token, start + 1)
        return False
    
    def _entities_in_text(self, entities: List[str], text: str) -> bool:
        """
        检查所有实体的单词是否都能在文本中找到
        
        将实体字符串按空格拆分，检查每个单词是否以单词形式出现在文本中
        （忽略大小写）
        
        若 entities 为空，则视为 True（不约束，表示关系无实体信息时默认匹配）
        
        Args:
            entities: 实体字符串列表
            text: 目标文本
            
        Returns:
            如果所有实体的单词都能在文本中找到，返回 True；否则返回 False
        """
        if not entities:
            return True
        
        text_lower = text.lower()
        for entity in entities:
            # 将实体拆分为单词，并清理标点符号
            tokens = [
                token.strip(" ,.;:()[]{}\"'")
                for token in entity.split()
            ]
            tokens = [token.lower() for token in tokens if token]
            if not tokens:
                continue
            # 检查每个单词是否都在文本中
            for token in tokens:
                if not self._token_in_text(token, text_lower):
                    return False
        return True
    
    def _aggregate_entities(self, rel_slice: List[Dict[str, Any]]) -> List[str]:
        """
        合并多个关系抽取结果的实体
        
        Args:
            rel_slice: 关系抽取结果列表
            
        Returns:
            合并后的实体字符串列表
        """
        aggregated: List[str] = []
        for rel in rel_slice:
            aggregated.extend(self._extract_entities_from_rel(rel))
        return aggregated
    
    def conduct_mapping(
        self,
        sentences: List[str],
        relations: Optional[List[Dict[str, Any]]],
        max_window_size: int = 10
    ) -> List[Dict[str, Any]]:
        """
        将关系抽取结果映射到句子列表
        
        处理句子和关系数量不一致的情况，使用滑动窗口策略进行对齐：
        
        1. 如果句子数量 == 关系数量：按索引一一对应（简单情况）
        2. 如果关系数量为 0：为所有句子返回空关系
        3. 一般情况下使用滑动窗口对齐：
           - 尝试不同的句子窗口大小（1..max_window_size）
           - 尝试不同的关系窗口大小（1..max_window_size）
           - 合并窗口内关系的实体，检查是否匹配句子窗口文本
           - 若关系内无实体（pairs 与 coref 皆空），视为直接匹配
        4. 若无法匹配：使用就近句子 fallback，避免死循环
        5. 处理完所有关系后：为剩余句子补空关系
        
        注意：此函数返回的关系列表长度与 sentences 相同，每个元素对应一个句子
        
        Args:
            sentences: 句子列表
            relations: 关系抽取结果列表，每个元素包含 {"pairs": [...], "coref": [...]}
                      如果为 None，则为所有句子返回空关系
            max_window_size: 滑动窗口的最大大小，默认 10
            
        Returns:
            映射后的关系列表，长度与 sentences 相同，每个元素包含：
            {
                "sentence": ...,  # 句子文本
                "pairs": [...],  # 二元关系对列表
                "coref": [...]   # 指代消解列表
            }
        """
        n_s = len(sentences)
        
        # 处理 relations 为 None 的情况
        if relations is None:
            return [{"sentence": s, "pairs": [], "coref": []} for s in sentences]
        
        n_r = len(relations)
        
        # ===== 情况1：句子数量 == 关系数量，简单一一对应 =====
        if n_s == n_r and n_s > 0:
            mapped_relations = []
            for s, rel in zip(sentences, relations):
                mapped_relations.append({
                    "sentence": s,
                    "pairs": rel.get("pairs", []),
                    "coref": rel.get("coref", [])
                })
            return mapped_relations
        
        # ===== 情况2：关系数量为 0，所有句子返回空关系 =====
        if n_r == 0:
            return [{"sentence": s, "pairs": [], "coref": []} for s in sentences]
        
        # ===== 情况3：使用滑动窗口对齐策略 =====
        # 初始化：为每个句子创建空关系
        mapped_relations: List[Dict[str, Any]] = [
            {"sentence": sentences[i], "pairs": [], "coref": []} for i in range(n_s)
        ]
        
        # 用于标记哪些句子已经分配了关系
        sentence_assigned = [False] * n_s
        relation_idx = 0
        
        # 遍历所有关系，尝试匹配到句子
        while relation_idx < n_r:
            matched = False
            best_match = None
            best_score = -1
            
            # 尝试不同的句子窗口大小，找到最佳匹配
            for sentence_start in range(n_s):
                for sentence_window in range(1, max_window_size + 1):
                    sentence_end = min(n_s, sentence_start + sentence_window)
                    
                    # 跳过已经分配了关系的句子（除非窗口包含未分配的句子）
                    if all(sentence_assigned[i] for i in range(sentence_start, sentence_end)):
                        continue
                    
                    window_sentences = sentences[sentence_start:sentence_end]
                    window_text = " ".join(window_sentences)
                    
                    # 尝试不同的关系窗口大小
                    candidate_relation_windows = []
                    for relation_window in range(1, max_window_size + 1):
                        relation_end = min(n_r, relation_idx + relation_window)
                        relation_slice = relations[relation_idx:relation_end]
                        
                        # 检查是否有 coref（优先级更高）
                        has_coref = any(
                            bool(rel.get("coref")) for rel in relation_slice
                        )
                        
                        # 计算匹配分数：优先有 coref，其次窗口大小
                        score = (1 if has_coref else 0) * 1000 + relation_window
                        
                        candidate_relation_windows.append({
                            "relation_end": relation_end,
                            "relation_slice": relation_slice,
                            "has_coref": has_coref,
                            "length": relation_end - relation_idx,
                            "score": score,
                        })
                        
                        if relation_end == n_r:
                            break
                    
                    # 排序：优先选择有 coref 的，然后选择长度更长的
                    candidate_relation_windows.sort(
                        key=lambda item: (not item["has_coref"], -item["length"])
                    )
                    
                    # 尝试匹配每个候选窗口
                    for candidate in candidate_relation_windows:
                        relation_end = candidate["relation_end"]
                        relation_slice = candidate["relation_slice"]
                        entities = self._aggregate_entities(relation_slice)
                        
                        # 如果关系中有实体，检查实体是否在句子窗口中
                        # 如果关系中没有实体，视为直接匹配
                        tokens_match = True
                        if entities:
                            tokens_match = self._entities_in_text(entities, window_text)
                        
                        if tokens_match:
                            # 匹配成功：记录最佳匹配
                            match_score = candidate["score"] + (sentence_window * 10)
                            if match_score > best_score:
                                best_score = match_score
                                best_match = {
                                    "sentence_start": sentence_start,
                                    "sentence_end": sentence_end,
                                    "relation_idx": relation_idx,
                                    "relation_end": relation_end,
                                    "relation_slice": relation_slice,
                                }
                            matched = True
                            break
            
            # 如果找到匹配，分配关系
            if best_match is not None:
                sentence_start = best_match["sentence_start"]
                sentence_end = best_match["sentence_end"]
                relation_slice = best_match["relation_slice"]
                
                # 合并窗口内所有关系的 pairs 和 coref
                merged_pairs = []
                merged_coref = []
                for rel in relation_slice:
                    merged_pairs.extend(rel.get("pairs", []))
                    merged_coref.extend(rel.get("coref", []))
                
                # 将合并后的关系分配给句子窗口的每个句子
                for sentence_idx in range(sentence_start, sentence_end):
                    if not sentence_assigned[sentence_idx]:
                        mapped_relations[sentence_idx] = {
                            "sentence": sentences[sentence_idx],
                            "pairs": merged_pairs.copy() if sentence_idx == sentence_start else [],
                            "coref": merged_coref.copy() if sentence_idx == sentence_start else [],
                        }
                        sentence_assigned[sentence_idx] = True
                
                # 前进关系索引
                relation_idx = best_match["relation_end"]
            else:
                # 如果无法匹配，使用 fallback 策略：分配到最近的未分配句子
                if relation_idx < n_r:
                    current_rel = relations[relation_idx]
                    
                    # 找到最近的未分配句子
                    closest_idx = None
                    min_distance = float('inf')
                    for i in range(n_s):
                        if not sentence_assigned[i]:
                            distance = abs(i - (n_s // 2))  # 优先选择中间的句子
                            if distance < min_distance:
                                min_distance = distance
                                closest_idx = i
                    
                    if closest_idx is not None:
                        mapped_relations[closest_idx] = {
                            "sentence": sentences[closest_idx],
                            "pairs": current_rel.get("pairs", []),
                            "coref": current_rel.get("coref", [])
                        }
                        sentence_assigned[closest_idx] = True
                    
                    relation_idx += 1
                else:
                    break
        
        return mapped_relations


    def extract_relations(self, sentences: Union[str, List[str]]) -> Optional[List[Dict[str, Any]]]:
        """
        从句子列表中提取关系
        
        对每个句子提取：
        - pairs: 二元关系对列表，格式为 [["head", "tail"], ...]
        - coref: 指代消解列表，格式为 [["mention", "resolved_to"], ...]
        
        Args:
            sentences: 句子列表或句子字符串
            
        Returns:
            关系抽取结果列表，每个元素对应一个句子，格式为：
            [
                {
                    "pairs": [["head1", "tail1"], ...],
                    "coref": [["mention1", "resolved_to1"], ...]
                },
                ...
            ]
            如果 API 调用失败则返回 None
        """
        # 格式化输入文本
        formatted_text = self._format_text_input(sentences)
        
        # 构建提示词（延迟加载，带缓存）
        prompt = RELATION_EXTRACTION_PROMPT.format(text=formatted_text)
        
        # 调用 API 进行关系抽取
        response = self.api_client.call_chat_json(prompt=prompt)
        
        # 对于 qwen 系列在指令遵循和错误返回上的问题，进行一步容错过滤。
        # 在这一层我们假设 response 为列表，按需要的 "pairs" 和 "coref" 字段做一次清洗：
        # - 过滤掉非 dict 元素
        # - 过滤掉既没有 pairs 也没有 coref 的非结构化元素
        # - 对保留下来的元素，仅保留规范化后的 "pairs" / "coref" 字段
        if isinstance(response, list):
            cleaned: List[Dict[str, Any]] = []
            for item in response:
                # 筛选item中是否有pairs和dict， item可以为list/dict

                if not isinstance(item, dict):
                    # 丢弃字符串错误信息等非 dict 元素
                    continue
                pairs = item.get("pairs")
                coref = item.get("coref")
                # 如果两者都不存在或类型不为 list，则视为无效结构
                if not isinstance(pairs, list) and not isinstance(coref, list):
                    continue
                if not isinstance(pairs, list):
                    pairs = []
                if not isinstance(coref, list):
                    coref = []
                cleaned.append({"pairs": pairs, "coref": coref})
            # 无论是否清洗出有效元素，这里都直接返回标准化后的列表
            return cleaned
        
        # 验证响应格式（非 list 的兜底逻辑）
        if response is None:
            return None
        
        if isinstance(response, dict):
            # 如果返回的是单个字典，包装成列表，保持向后兼容
            return [response]
        
        # 其他情况统一视为错误格式
        raise ValueError(f"wrong response format: {type(response)}")
    
    def extract_relations_for_navie_paragraph(
        self,
        paragraph: str,
        sentence_splitter=None
    ) -> Optional[Dict[str, Any]]:
        """
        从段落中提取关系（需要先分割为句子）
        
        Args:
            paragraph: 输入的段落文本
            sentence_splitter: 句子分割器（SentenceSplitter 实例），如果为 None 则不分割
            
        Returns:
            包含句子和关系的字典：
            {
                "sentences": [...],  # 句子列表
                "relation_output": [...]  # 关系抽取结果列表
            }
            如果句子分割失败或关系抽取失败则返回 None
        """
        # 如果提供了句子分割器，先分割段落为句子
        if sentence_splitter is not None:
            sentences = sentence_splitter.split_paragraph_to_sentences(paragraph)
        else:
            # 如果没有分割器，将整个段落作为单个句子
            sentences = [paragraph] if paragraph.strip() else []
        
        if not sentences:
            return None
        
        # 提取关系
        relation_output = self.extract_relations(sentences)
        
        return {
            "sentences": sentences,
            "relation_output": relation_output if relation_output is not None else []
        }

