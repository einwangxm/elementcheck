#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
句子分割模块

提供段落级别的句子分割功能，使用 wtpsplit.SaT 模型进行句子切分。
"""

import os
from typing import List, Optional
from utils import clean_sentence

# Check if SaT model is cached locally before importing wtpsplit.
# If not cached, skip the import entirely to avoid hanging on network download.
_HAS_SAT = False
_SAT_CACHE_DIR = os.path.join(
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    "hub", "models--segment-any-text--sat-12l-sm", "snapshots",
)
if os.path.isdir(_SAT_CACHE_DIR) and any(
    os.path.isdir(os.path.join(_SAT_CACHE_DIR, d))
    and len(os.listdir(os.path.join(_SAT_CACHE_DIR, d))) > 1
    for d in os.listdir(_SAT_CACHE_DIR)
):
    try:
        from wtpsplit import SaT
        _HAS_SAT = True
    except ImportError:
        pass

if not _HAS_SAT:
    SaT = None  # type: ignore

os.environ.setdefault('SENTENCE_MODEL_NAME', "sat-12l-sm")
os.environ.setdefault('SENTENCE_MODEL_DEVICE', "cpu")

class SentenceSplitter:
    """句子分割器类，优先使用 SaT 模型，不可用时自动回退到 spaCy"""
    
    def __init__(
        self,
        model_name: str = "sat-12l-sm",
        device: Optional[str] = None,
        threshold: float = 0.2,
    ) -> None:
        self.model_name = model_name
        self.device = device if device and device != "cpu" else None
        self.threshold = threshold
        self._splitter = None
        self._use_spacy = False
        self._spacy_nlp = None
        self._initialize_splitter()
    
    def _initialize_splitter(self) -> None:
        """Try SaT first; fall back to spaCy if model download / load fails."""
        if _HAS_SAT:
            try:
                if self.device:
                    self._splitter = SaT(self.model_name, device=self.device)
                else:
                    self._splitter = SaT(self.model_name)
                return
            except Exception as exc:
                if self.device and self.device != "cpu":
                    try:
                        self._splitter = SaT(self.model_name)
                        self.device = None
                        return
                    except Exception:
                        pass
                print(f"[SentenceSplitter] SaT 加载失败 ({exc})，回退到 spaCy")

        # Fallback: spaCy
        try:
            import spacy
            self._spacy_nlp = spacy.load("en_core_web_sm")
            self._use_spacy = True
            print("[SentenceSplitter] 使用 spaCy en_core_web_sm 作为句子分割器")
        except Exception as spacy_exc:
            raise RuntimeError(
                f"SaT 和 spaCy 均不可用，无法初始化句子分割器: {spacy_exc}"
            ) from spacy_exc
    
    def split_paragraph_to_sentences(self, paragraph: str) -> List[str]:
        """
        将段落分割为句子列表
        
        Args:
            paragraph: 输入的段落文本
            
        Returns:
            清理后的句子列表，已过滤空句子和无效句子
        """
        if not paragraph or not paragraph.strip():
            return []
        
        try:
            if self._use_spacy:
                raw_sentences = [sent.text.strip() for sent in self._spacy_nlp(paragraph).sents]
            else:
                raw_sentences = self._splitter.split(paragraph, threshold=self.threshold)
        except Exception as exc:
            print(f"警告: 句子分割失败，使用原始文本。错误: {exc}")
            raw_sentences = [paragraph]
        
        # 清理每个句子
        cleaned_sentences: List[str] = []
        for raw_sentence in raw_sentences:
            cleaned = clean_sentence(raw_sentence)
            if cleaned:
                cleaned_sentences.append(cleaned)
        
        return cleaned_sentences
    
    def split_segments_to_sentences(self, segments: List[str]) -> List[List[str]]:
        """
        批量将多个段落分割为句子列表
        
        Args:
            segments: 段落列表
            
        Returns:
            每个段落对应的句子列表
        """
        return [self.split_paragraph_to_sentences(seg) for seg in segments]






# if __name__ == "__main__":
#     sentence_splitter = create_default_splitter()
#     print(sentence_splitter.split_paragraph_to_sentences("This is a test. This is a test. Mr. Smith, This is a test."))
