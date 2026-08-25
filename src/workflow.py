#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
事实核查工作流模块 (Fact-checking Workflow)

提供完整的事实核查流水线，支持分步处理和中间结果存储。

处理流程：
├── Step 1: 句子分割 (Sentence Split)
│   └── 将回答文本分割为段落和句子 -> step1_sentences.jsonl
├── Step 2: 共指消解 (Coreference Resolution)
│   └── 解析代词等指代关系 -> step2_coref.jsonl
├── Step 3: 关系抽取 (Relation Extraction)
│   └── 提取事实元素对 -> step3_relations.jsonl
├── Step 4: 证据检索 (Evidence Retrieval)
│   └── 搜索相关证据 -> step4_evidences.jsonl
└── Step 5: 验证 (Verification)
    └── 验证事实的准确性 -> step5_verification.jsonl

支持特性：
- 中间结果存储：每个步骤完成后自动保存到 JSONL 文件
- 断点续处理：可从任意步骤恢复处理
- 并发处理：支持多线程加速

使用示例：
    >>> workflow = Workflow(model='gpt-4o')
    >>> results = workflow.process_jsonl_with_checkpoints(
    ...     'input.jsonl', 
    ...     output_dir='./checkpoints'
    ... )
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ==============================================================================
# 模块导入
# ==============================================================================

# 核心处理模块
from coreference import CoreferenceResolver
from relation_extraction import RelationExtractor
from sentence_sep import SentenceSplitter
from serpersearch import SearchCondition, SerperSearch
from verification import Verifier
from graph_guided_verification import DEFAULT_DIAMETER_THRESHOLD, GraphGuidedVerifier

from get_evidence_v2 import JinaEvidenceRetriever

# API 与工具模块
from API import APIClient
from utils import normalize_segment, get_paragraphs

# 标准库
import os
import json
from typing import Any, Dict, List, Tuple, Optional
from tqdm import tqdm
import re
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from enum import Enum
from dataclasses import dataclass, field


# ==============================================================================
# 环境变量配置（默认值，可通过参数覆盖）
# ==============================================================================

os.environ.setdefault("OPENAI_API_KEY", "")
os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:7777/v1")
os.environ.setdefault('SENTENCE_MODEL_NAME', "sat-12l-sm")
os.environ.setdefault('SENTENCE_MODEL_DEVICE', "cpu")
os.environ.setdefault('SERPER_CACHE_DIR', "./cache")
os.environ.setdefault('SERPER_API_KEY', "")


# ==============================================================================
# 数据类定义
# ==============================================================================

class ProcessingStep(Enum):
    """
    处理步骤枚举
    
    用于标识工作流中的五个处理阶段，支持断点续处理。
    """
    SENTENCE_SPLIT = "step1_sentences"
    COREFERENCE = "step2_coref"
    RELATION_EXTRACTION = "step3_relations"
    EVIDENCE_RETRIEVAL = "step4_evidences"
    VERIFICATION = "step5_verification"


@dataclass
class WorkflowConfig:
    """
    工作流配置类
    
    集中管理所有配置项，按功能模块分组。
    """
    # ----- API 配置 -----
    api_key: str = field(default_factory=lambda: os.environ.get('OPENAI_API_KEY', ''))
    base_url: str = field(default_factory=lambda: os.environ.get('OPENAI_BASE_URL', ''))
    model: str = 'gpt-4o'
    max_retries: int = 3
    
    # ----- 搜索与证据检索配置 -----
    serper_api_key: str = field(default_factory=lambda: os.environ.get('SERPER_API_KEY', ''))
    jina_api_key: str = field(default_factory=lambda: os.environ.get('JINA_KEY', ''))
    num_results: int = 10  # Serper 搜索结果数量
    top_urls: int = 5      # Jina 抓取的 URL 数量
    top_chunks: int = 5    # 返回的证据块数量
    retrieve_mode: str = 'claim'  # 检索模式: claim, dual, jina
    
    # ----- 句子分割配置 -----
    sentence_model_name: str = field(default_factory=lambda: os.environ.get('SENTENCE_MODEL_NAME', 'sat-12l-sm'))
    sentence_model_device: str = field(default_factory=lambda: os.environ.get('SENTENCE_MODEL_DEVICE', 'cpu'))
    sentence_model_threshold: float = 0.2
    
    # ----- Complexity-Aware Verification 配置 -----
    diameter_threshold: int = DEFAULT_DIAMETER_THRESHOLD
    use_graph_guided: bool = True

    # ----- 并发配置 -----
    max_workers: int = 10

    def __post_init__(self):
        if self.retrieve_mode not in ('claim', 'dual', 'jina'):
            raise ValueError(f"Invalid retrieve_mode: {self.retrieve_mode!r}, must be claim/dual/jina")


# ==============================================================================
# 主工作流类
# ==============================================================================

class Workflow:
    """
    事实核查工作流主类
    
    提供完整的事实核查流水线，支持分步处理和中间结果存储。
    
    处理流程：
    1. 文本预处理：句子分割 -> step1_sentences.jsonl
    2. 共指消解：解析指代关系 -> step2_coref.jsonl
    3. 关系抽取：提取事实元素对 -> step3_relations.jsonl
    4. 证据检索：搜索相关证据 -> step4_evidences.jsonl
    5. 验证：验证事实准确性 -> step5_verification.jsonl
    """

    def __init__(self, config: Optional[WorkflowConfig] = None, **kwargs):
        """
        初始化工作流
        
        Args:
            config: WorkflowConfig 配置对象，如果为 None 则使用默认配置
            **kwargs: 配置参数，可覆盖 config 中的值
        
        配置参数分类：
        1. API 配置: api_key, base_url, model, max_retries
        2. 搜索配置: serper_api_key, jina_api_key, num_results, top_urls, top_chunks
        3. 句子分割: sentence_model_name, sentence_model_device, sentence_model_threshold
        4. 并发配置: max_workers
        """
        # 构建配置对象
        if config is None:
            config = WorkflowConfig()
        
        # 使用 kwargs 覆盖配置
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        self.config = config
        
        # ==================================================================
        # 1. API 客户端初始化
        # ==================================================================
        # 用于调用 LLM 进行共指消解、关系抽取和验证
        self.api_client = APIClient(
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.model,
            max_retries=config.max_retries
        )

        # ==================================================================
        # 2. 搜索与证据检索模块
        # ==================================================================
        self.serper_api_key = config.serper_api_key
        self.jina_api_key = config.jina_api_key
        self.num_results = config.num_results
        
        # 检索模式：控制使用哪种证据检索策略
        # - serper_only: 只使用 Serper snippets
        # - full: Serper + Jina + BM25 完整流程
        # - serper_claim_only: 只用 claim 搜索（不做关键词扩展）
        self.retrieve_mode = config.retrieve_mode
        
        # 证据检索器：整合 Serper 搜索 + Jina 抓取 + BM25 排序
        self.evidence_retriever = JinaEvidenceRetriever(
            serper_api_key=self.serper_api_key,
            jina_api_key=self.jina_api_key,
            serper_top_k=self.num_results,
            top_urls=config.top_urls,
            top_chunks=config.top_chunks,
        )
        
        # ==================================================================
        # 3. NLP 处理模块
        # ==================================================================
        # 句子分割器：将段落分割为句子
        self.sentence_splitter = SentenceSplitter(
            model_name=config.sentence_model_name,
            device=config.sentence_model_device,
            threshold=config.sentence_model_threshold
        )
        # 共指消解器：解析代词等指代关系
        self.coreference_resolver = CoreferenceResolver(self.api_client)
        # 关系抽取器：从句子中提取实体对和指代信息
        self.relation_extractor = RelationExtractor(self.api_client)
        
        # ==================================================================
        # 4. 验证模块
        # ==================================================================
        self.verifier = Verifier(self.api_client)

        # Complexity-Aware Verification: routes sentences to Direct or
        # Element-based verification based on Element Graph topology.
        self._serper_search = SerperSearch(
            api_key=self.serper_api_key,
            num_results=config.num_results,
        )
        self.graph_guided_verifier = GraphGuidedVerifier(
            api_client=self.api_client,
            diameter_threshold=config.diameter_threshold,
            search_engine=self._serper_search,
        )
        self.use_graph_guided = config.use_graph_guided

        # ==================================================================
        # 5. 并发配置
        # ==================================================================
        self.max_workers = config.max_workers

    # ==========================================================================
    # 公共接口方法
    # ==========================================================================

    def process_jsonl_with_checkpoints(
        self,
        jsonl_file: str,
        output_dir: str,
        resume_from_step: Optional[ProcessingStep] = None
    ) -> List[Dict[str, Any]]:
        """
        带检查点的 JSONL 文件处理（保存中间结果）
        
        每个步骤完成后自动保存结果到 JSONL 文件，支持从任意步骤恢复处理。
        
        中间结果文件：
        - {output_dir}/step1_sentences.jsonl - 句子分割结果
        - {output_dir}/step2_coref.jsonl - 共指消解结果
        - {output_dir}/step3_relations.jsonl - 关系抽取结果
        - {output_dir}/step4_evidences.jsonl - 证据检索结果
        - {output_dir}/step5_verification.jsonl - 最终验证结果
        
        Args:
            jsonl_file: 输入 JSONL 文件路径，每行格式：{"question": "...", "response": "..."}
            output_dir: 输出目录，用于保存中间结果
            resume_from_step: 从哪个步骤恢复处理，若为 None 则从头开始
            
        Returns:
            最终处理结果列表
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 定义中间文件路径
        checkpoint_files = {
            ProcessingStep.SENTENCE_SPLIT: os.path.join(output_dir, "step1_sentences.jsonl"),
            ProcessingStep.COREFERENCE: os.path.join(output_dir, "step2_coref.jsonl"),
            ProcessingStep.RELATION_EXTRACTION: os.path.join(output_dir, "step3_relations.jsonl"),
            ProcessingStep.EVIDENCE_RETRIEVAL: os.path.join(output_dir, "step4_evidences.jsonl"),
            ProcessingStep.VERIFICATION: os.path.join(output_dir, "step5_verification.jsonl"),
        }
        
        # 确定从哪个步骤开始
        start_step = resume_from_step
        
        print(f"\n{'='*60}")
        print(f"Fact-checking Workflow with Checkpoints")
        print(f"{'='*60}")
        print(f"  Input:        {jsonl_file}")
        print(f"  Output dir:   {output_dir}")
        print(f"  Retrieve mode: {self.retrieve_mode}")
        print(f"  Complexity-Aware: {self.use_graph_guided} (delta={self.config.diameter_threshold})")
        print(f"  Start from:   {start_step.value if start_step else 'Step 1 (beginning)'}")
        print(f"{'='*60}\n")
        
        usage_log: Dict[str, Dict[str, int]] = {}
        self.api_client.snapshot_and_reset_usage()
        
        # Step 1: 句子分割
        if start_step is None or start_step == ProcessingStep.SENTENCE_SPLIT:
            print("[Step 1/5] Sentence splitting...")
            items = self._load_jsonl_items(jsonl_file)
            print(f"  Loaded {len(items)} items from input file")
            step1_results = self._batch_sentence_split(items)
            self._save_checkpoint(step1_results, checkpoint_files[ProcessingStep.SENTENCE_SPLIT])
            start_step = ProcessingStep.COREFERENCE
        else:
            step1_results = self._load_checkpoint(checkpoint_files[ProcessingStep.SENTENCE_SPLIT])
        
        # Step 2: 共指消解
        if start_step == ProcessingStep.COREFERENCE:
            print("[Step 2/5] Coreference resolution...")
            self.api_client.snapshot_and_reset_usage()
            step2_results = self._batch_coreference_resolution(step1_results)
            usage_log["step2_coreference"] = self.api_client.snapshot_and_reset_usage()
            self._print_step_usage("Step 2 Coreference", usage_log["step2_coreference"])
            self._save_checkpoint(step2_results, checkpoint_files[ProcessingStep.COREFERENCE])
            start_step = ProcessingStep.RELATION_EXTRACTION
        else:
            step2_results = self._load_checkpoint(checkpoint_files[ProcessingStep.COREFERENCE])
        
        # Step 3: 关系抽取
        if start_step == ProcessingStep.RELATION_EXTRACTION:
            print("[Step 3/5] Relation extraction...")
            self.api_client.snapshot_and_reset_usage()
            step3_results = self._batch_relation_extraction(step2_results)
            usage_log["step3_relation"] = self.api_client.snapshot_and_reset_usage()
            self._print_step_usage("Step 3 Relation", usage_log["step3_relation"])
            self._save_checkpoint(step3_results, checkpoint_files[ProcessingStep.RELATION_EXTRACTION])
            start_step = ProcessingStep.EVIDENCE_RETRIEVAL
        else:
            step3_results = self._load_checkpoint(checkpoint_files[ProcessingStep.RELATION_EXTRACTION])
        
        # Step 4: 证据检索
        if start_step == ProcessingStep.EVIDENCE_RETRIEVAL:
            print("[Step 4/5] Evidence retrieval...")
            step4_results = self._batch_evidence_retrieval(step3_results)
            self._save_checkpoint(step4_results, checkpoint_files[ProcessingStep.EVIDENCE_RETRIEVAL])
            start_step = ProcessingStep.VERIFICATION
        else:
            step4_results = self._load_checkpoint(checkpoint_files[ProcessingStep.EVIDENCE_RETRIEVAL])
        
        # Step 5: 验证 (Complexity-Aware or legacy Element-based)
        if start_step == ProcessingStep.VERIFICATION:
            self.api_client.snapshot_and_reset_usage()
            if self.use_graph_guided:
                print("[Step 5/5] Complexity-Aware Verification...")
                step5_results = self._batch_graph_guided_verification(step4_results)
            else:
                print("[Step 5/5] Element-based Verification (legacy)...")
                step5_results = self._batch_verification(step4_results)
            usage_log["step5_verification"] = self.api_client.snapshot_and_reset_usage()
            self._print_step_usage("Step 5 Verification", usage_log["step5_verification"])
            self._save_checkpoint(step5_results, checkpoint_files[ProcessingStep.VERIFICATION])
        else:
            step5_results = self._load_checkpoint(checkpoint_files[ProcessingStep.VERIFICATION])
        
        # Token usage summary
        total_prompt = sum(u["prompt_tokens"] for u in usage_log.values())
        total_completion = sum(u["completion_tokens"] for u in usage_log.values())
        total_tokens = sum(u["total_tokens"] for u in usage_log.values())
        usage_log["total"] = {
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
        }
        
        usage_file = os.path.join(output_dir, "token_usage.json")
        with open(usage_file, 'w', encoding='utf-8') as f:
            json.dump(usage_log, f, indent=2, ensure_ascii=False)
        
        print(f"\n{'='*60}")
        print(f"Processing Complete!")
        print(f"{'='*60}")
        print(f"  Total items: {len(step5_results)}")
        print(f"  Final results: {checkpoint_files[ProcessingStep.VERIFICATION]}")
        self._print_usage_summary(usage_log)
        print(f"  Usage saved:  {usage_file}")
        print(f"{'='*60}\n")
        
        return step5_results

    # ==========================================================================
    # Step 1: 句子分割
    # ==========================================================================

    def _batch_sentence_split(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量句子分割
        
        将每个 item 的 response 分割为句子
        
        Args:
            items: 输入数据列表
            
        Returns:
            处理后的数据列表
        """
        results = []
        
        for item in tqdm(items, desc="  Sentence splitting"):
            question, paragraphs = self._prepare_inputs(item['question'], item['text'])
            para_sentences = self._split_paragraphs_to_sentences(paragraphs)
            
            results.append({
                'id': item.get('id'),
                'question': question,
                'response': item['text'],
                'paragraphs': paragraphs,
                'para_sentences': para_sentences,
            })
        
        return results

    def _prepare_inputs(self, question: str, text: str) -> Tuple[str, List[str]]:
        """
        准备输入数据
        
        - 规范化问题文本
        - 将回答分割为段落
        """
        normalized_question = normalize_segment(question)
        paragraphs = get_paragraphs(text)
        return normalized_question, paragraphs

    def _split_paragraphs_to_sentences(self, paragraphs: List[str]) -> List[List[str]]:
        """将段落列表分割为句子"""
        para_sentences: List[List[str]] = []
        for paragraph in paragraphs:
            sentences = self.sentence_splitter.split_paragraph_to_sentences(paragraph)
            para_sentences.append(sentences)
        return para_sentences

    # ==========================================================================
    # Step 2: 共指消解
    # ==========================================================================

    def _batch_coreference_resolution(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Flatten all paragraphs across all items, resolve concurrently in one pool."""
        all_tasks = []
        for item_idx, item in enumerate(items):
            question = item['question']
            for para_idx, sentences in enumerate(item['para_sentences']):
                all_tasks.append((item_idx, para_idx, question, sentences))

        print(f"  Total paragraphs: {len(all_tasks)}")
        resolved_map: Dict[Tuple[int, int], List[str]] = {}

        def resolve_single(task):
            item_idx, para_idx, question, sentences = task
            try:
                resolved = self.coreference_resolver.resolve_sentences(question, sentences)
                cleaned = [s for s in resolved if s.strip()]
                return (item_idx, para_idx, cleaned)
            except Exception as e:
                print(f"    Coref error item={item_idx} para={para_idx}: {e}")
                return (item_idx, para_idx, sentences)

        batch_timeout = max(300, len(all_tasks) * 2)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_task = {executor.submit(resolve_single, t): t for t in all_tasks}
            try:
                for future in tqdm(as_completed(future_to_task, timeout=batch_timeout),
                                   total=len(all_tasks), desc="  Coreference resolution"):
                    try:
                        i_idx, p_idx, resolved = future.result(timeout=30)
                        resolved_map[(i_idx, p_idx)] = resolved
                    except Exception as exc:
                        t = future_to_task[future]
                        print(f"    WARNING: Coref timeout, discarded item={t[0]} para={t[1]}: {exc}")
            except TimeoutError:
                discarded = sum(1 for t in future_to_task.values() if (t[0], t[1]) not in resolved_map)
                for f in future_to_task:
                    f.cancel()
                print(f"    WARNING: coreference batch timed out, discarded {discarded} tasks")

        results = []
        for item_idx, item in enumerate(items):
            result = item.copy()
            result['para_sentences_resolved'] = [
                resolved_map[(item_idx, pi)]
                for pi in range(len(item['para_sentences']))
                if (item_idx, pi) in resolved_map
            ]
            results.append(result)
        return results

    # ==========================================================================
    # Step 3: 关系抽取
    # ==========================================================================

    def _batch_relation_extraction(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Flatten all paragraphs across all items, extract relations concurrently."""
        all_tasks = []
        for item_idx, item in enumerate(items):
            for para_idx, resolved_sentences in enumerate(item['para_sentences_resolved']):
                all_tasks.append((item_idx, para_idx, resolved_sentences))

        print(f"  Total paragraphs: {len(all_tasks)}")
        relation_map: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

        def extract_single(task):
            item_idx, para_idx, resolved_sentences = task
            if not resolved_sentences:
                return (item_idx, para_idx, [])
            try:
                relations = self.relation_extractor.extract_relations(resolved_sentences)
                mapped = self.relation_extractor.conduct_mapping(
                    resolved_sentences, relations, max_window_size=10
                )
                filtered = [r for r in mapped if r.get('pairs') and len(r.get('pairs', [])) > 0]
                return (item_idx, para_idx, filtered)
            except Exception as e:
                print(f"    Relation error item={item_idx} para={para_idx}: {e}")
                return (item_idx, para_idx, [])

        batch_timeout = max(300, len(all_tasks) * 2)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_task = {executor.submit(extract_single, t): t for t in all_tasks}
            try:
                for future in tqdm(as_completed(future_to_task, timeout=batch_timeout),
                                   total=len(all_tasks), desc="  Relation extraction"):
                    try:
                        i_idx, p_idx, relations = future.result(timeout=30)
                        relation_map[(i_idx, p_idx)] = relations
                    except Exception as exc:
                        t = future_to_task[future]
                        print(f"    WARNING: Relation timeout, discarded item={t[0]} para={t[1]}: {exc}")
            except TimeoutError:
                discarded = sum(1 for t in future_to_task.values() if (t[0], t[1]) not in relation_map)
                for f in future_to_task:
                    f.cancel()
                print(f"    WARNING: relation extraction batch timed out, discarded {discarded} tasks")

        results = []
        for item_idx, item in enumerate(items):
            result = item.copy()
            result['para_relations'] = [
                relation_map[(item_idx, pi)]
                for pi in range(len(item['para_sentences_resolved']))
                if (item_idx, pi) in relation_map
            ]
            results.append(result)
        return results

    # ==========================================================================
    # Step 4: 证据检索
    # ==========================================================================

    def _batch_evidence_retrieval(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量证据检索 — 将所有 item 的 claims 拉平后统一并发检索。
        """
        all_claims_data = []
        index_map = []  # (item_idx, para_idx, rel_idx)

        for item_idx, item in enumerate(items):
            for para_idx, para_relation in enumerate(item['para_relations']):
                for rel_idx, relation in enumerate(para_relation):
                    sentence = relation["sentence"]
                    coref = relation.get("coref", [])
                    checking_sentence = self._apply_coref_to_sentence(sentence, coref)
                    relation['checking_sentence'] = checking_sentence

                    all_claims_data.append({
                        'claim': checking_sentence,
                        'pairs': relation.get("pairs", []),
                    })
                    index_map.append((item_idx, para_idx, rel_idx))

        print(f"  Total claims to retrieve: {len(all_claims_data)}")

        if not all_claims_data:
            return [item.copy() for item in items]

        condition = SearchCondition()
        try:
            if self.retrieve_mode == 'dual':
                batch_results = self.evidence_retriever.retrieve_for_claims_batch_serper_only(
                    claims_data=all_claims_data, search_condition=condition, verbose=False)
            elif self.retrieve_mode == 'jina':
                batch_results = self.evidence_retriever.retrieve_for_claims_batch(
                    claims_data=all_claims_data, search_condition=condition, verbose=False)
            elif self.retrieve_mode == 'claim':
                batch_results = self.evidence_retriever.retrieve_for_claims_batch_serper_claim_only(
                    claims_data=all_claims_data, search_condition=condition, verbose=False)
            else:
                batch_results = self.evidence_retriever.retrieve_for_claims_batch_serper_claim_only(
                    claims_data=all_claims_data, search_condition=condition, verbose=False)
        except Exception as e:
            print(f"    Error in batch evidence retrieval ({self.retrieve_mode}): {e}")
            batch_results = [{'evidences': [], 'evidence_text': ''} for _ in all_claims_data]

        for result_idx, (item_idx, para_idx, rel_idx) in enumerate(index_map):
            result = batch_results[result_idx] if result_idx < len(batch_results) else {}
            items[item_idx]['para_relations'][para_idx][rel_idx]['evidences'] = result.get('evidence_text', '')
            items[item_idx]['para_relations'][para_idx][rel_idx]['evidence_list'] = result.get('evidences', [])

        return [item.copy() for item in items]

    def _search_evidences_for_relations(
        self,
        para_relations: List[List[Dict[str, Any]]],
        condition: SearchCondition = SearchCondition(),
        top_k: int = 5,
    ) -> List[List[Dict[str, Any]]]:
        """
        批量检索证据
        
        处理流程：
        1. 收集所有待检索的 claims
        2. 应用共指消解到句子
        3. 批量调用 Serper 搜索
        4. 将结果映射回原始关系
        """
        # 收集所有 claims 及其索引
        claims_data = []
        index_map = []  # (para_idx, relation_idx)
        
        for para_idx, para_relation in enumerate(para_relations):
            for rel_idx, relation in enumerate(para_relation):
                sentence, coref = relation["sentence"], relation.get("coref", [])
                # 应用共指消解
                sentence = self._apply_coref_to_sentence(sentence, coref)
                pairs = relation.get("pairs", [])
                
                claims_data.append({
                    'claim': sentence,
                    'pairs': pairs,
                })
                index_map.append((para_idx, rel_idx))
                
                # 保存处理后的句子
                relation['checking_sentence'] = sentence
        
        if not claims_data:
            return para_relations
        
        # 批量检索证据（根据 retrieve_mode 选择不同的检索方法）
        try:
            if self.retrieve_mode == 'dual':
                # 只使用 Serper snippets 作为证据
                batch_results = self.evidence_retriever.retrieve_for_claims_batch_serper_only(
                    claims_data=claims_data,
                    search_condition=condition,
                    verbose=False,
                )
            elif self.retrieve_mode == 'jina':
                # 完整检索：Serper + Jina + BM25
                batch_results = self.evidence_retriever.retrieve_for_claims_batch(
                    claims_data=claims_data,
                    search_condition=condition,
                    verbose=False,
                )
            elif self.retrieve_mode == 'claim': # RetrieveMode.SERPER_CLAIM_ONLY
                # 只用 claim 文本搜索（不做关键词扩展）
                batch_results = self.evidence_retriever.retrieve_for_claims_batch_serper_claim_only(
                    claims_data=claims_data,
                    search_condition=condition,
                    verbose=False,
                )
        except Exception as e:
            print(f"    Error in batch evidence retrieval ({self.retrieve_mode}): {e}")
            batch_results = [{'evidences': [], 'evidence_text': ''} for _ in claims_data]
        
        # 映射结果到原始关系
        for result_idx, (para_idx, rel_idx) in enumerate(index_map):
            result = batch_results[result_idx] if result_idx < len(batch_results) else {}
            para_relations[para_idx][rel_idx]['evidences'] = result.get('evidence_text', '')
            para_relations[para_idx][rel_idx]['evidence_list'] = result.get('evidences', [])
        
        return para_relations

    def _apply_coref_to_sentence(self, sentence: str, coref: List) -> str:
        """
        将共指信息应用到句子
        
        替换句子中的指代词为其指代的实体。
        """
        if not coref or len(coref) == 0:
            return sentence
        
        for c in coref:
            if not isinstance(c, (list, tuple)) or len(c) != 2:
                continue
            mention, resolved_to = c
            if mention:
                # 使用词边界匹配，避免误替换
                pattern = r'(?<![A-Za-z])' + re.escape(mention) + r'(?![A-Za-z])'
                matches = list(re.finditer(pattern, sentence))
                if len(matches) > 1:
                    print(f"    Multiple coref matches for '{mention}' in: \"{sentence}\"")
                if matches:
                    # 使用 lambda 避免 resolved_to 被当作替换模板解析（防止反斜杠转义问题）
                    sentence = re.sub(pattern, lambda m: resolved_to, sentence)
        
        return sentence

    # ==========================================================================
    # Step 5: 验证
    # ==========================================================================

    def _batch_verification(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Flatten all relations across all items, verify concurrently in one pool."""
        all_tasks = []
        for item_idx, item in enumerate(items):
            for para_idx, para_relation in enumerate(item['para_relations']):
                for rel_idx, relation in enumerate(para_relation):
                    all_tasks.append((item_idx, para_idx, rel_idx, relation))

        print(f"  Total relations to verify: {len(all_tasks)}")
        result_map: Dict[Tuple[int, int, int], Dict[str, Any]] = {}

        def verify_single(task):
            item_idx, para_idx, rel_idx, relation = task
            sentence = relation.get("checking_sentence", relation.get("sentence", ""))
            evidence = relation.get("evidences", "")
            pairs = relation.get("pairs", [])

            verification = {"not_enough_evidence": pairs}
            try:
                raw = self.verifier.verify_claim(sentence=sentence, evidence=evidence, pairs=pairs)
                if isinstance(raw, dict):
                    verification = {
                        'support': raw.get("Support", []),
                        'refute': raw.get("Refute", []),
                        'not_enough_evidence': raw.get("Not Enough Evidence", []),
                        'conflicting_evidence': raw.get("Conflicting Evidence", []),
                    }
                elif raw is not None:
                    verification = str(raw)
            except Exception as e:
                print(f"    Verification error: {e}")

            return (item_idx, para_idx, rel_idx, {
                "sentence": sentence, "pairs": pairs,
                "coref": relation.get("coref", []),
                "evidences": evidence,
                "evidence_list": relation.get("evidence_list", []),
                "verification": verification,
            })

        batch_timeout = max(300, len(all_tasks) * 2)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_task = {executor.submit(verify_single, t): t for t in all_tasks}
            try:
                for future in tqdm(as_completed(future_to_task, timeout=batch_timeout),
                                   total=len(all_tasks), desc="  Verification"):
                    try:
                        i_idx, p_idx, r_idx, sr = future.result(timeout=30)
                        result_map[(i_idx, p_idx, r_idx)] = sr
                    except Exception as exc:
                        t = future_to_task[future]
                        print(f"    WARNING: Verify timeout, discarded item={t[0]} para={t[1]} rel={t[2]}: {exc}")
            except TimeoutError:
                discarded = sum(1 for t in future_to_task.values() if (t[0], t[1], t[2]) not in result_map)
                for f in future_to_task:
                    f.cancel()
                print(f"    WARNING: verification batch timed out, discarded {discarded} tasks")

        results = []
        for item_idx, item in enumerate(items):
            sentences_result = []
            for para_idx, para_relation in enumerate(item['para_relations']):
                for rel_idx in range(len(para_relation)):
                    key = (item_idx, para_idx, rel_idx)
                    if key in result_map:
                        sentences_result.append(result_map[key])
            results.append({
                'id': item.get('id'),
                'question': item['question'],
                'response': item['response'],
                'sentences_result': sentences_result,
            })
        return results

    @staticmethod
    def _fallback_sentence_result(relation: Dict[str, Any]) -> Dict[str, Any]:
        sentence = relation.get("checking_sentence", relation.get("sentence", ""))
        return {
            "sentence": sentence,
            "pairs": relation.get("pairs", []),
            "coref": relation.get("coref", []),
            "evidences": relation.get("evidences", ""),
            "evidence_list": relation.get("evidence_list", []),
            "verification": {"not_enough_evidence": relation.get("pairs", [])},
        }

    # ==========================================================================
    # Step 5: Complexity-Aware Verification
    # ==========================================================================

    def _batch_graph_guided_verification(
        self, items: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Flatten all relations across all items, run Complexity-Aware Verification concurrently."""
        all_tasks = []
        for item_idx, item in enumerate(items):
            for para_idx, para_relation in enumerate(item["para_relations"]):
                for rel_idx, relation in enumerate(para_relation):
                    all_tasks.append((item_idx, para_idx, rel_idx, relation))

        print(f"  Total relations to verify (complexity-aware): {len(all_tasks)}")
        result_map: Dict[Tuple[int, int, int], Dict[str, Any]] = {}

        def verify_single(task):
            item_idx, para_idx, rel_idx, relation = task
            sentence = relation.get("checking_sentence", relation.get("sentence", ""))
            evidence = relation.get("evidences", "")
            pairs = relation.get("pairs", [])
            evidence_list = relation.get("evidence_list", [])

            try:
                gg_result = self.graph_guided_verifier.verify_sentence(
                    sentence=sentence, pairs=pairs,
                    evidence=evidence, evidence_list=evidence_list,
                )
            except Exception as exc:
                print(f"    Complexity-Aware error: {exc}")
                gg_result = {
                    "method": "error", "verdict": "not_enough_evidence",
                    "verification": {}, "reverify_info": None, "graph_info": {},
                }

            return (item_idx, para_idx, rel_idx, {
                "sentence": sentence, "pairs": pairs,
                "coref": relation.get("coref", []),
                "evidences": evidence, "evidence_list": evidence_list,
                "method": gg_result.get("method", ""),
                "verdict": gg_result.get("verdict", ""),
                "verification": gg_result.get("verification", {}),
                "reverify_info": gg_result.get("reverify_info"),
                "graph_info": gg_result.get("graph_info", {}),
            })

        def _gg_fallback(relation):
            sentence = relation.get("checking_sentence", relation.get("sentence", ""))
            return {
                "sentence": sentence, "pairs": relation.get("pairs", []),
                "coref": relation.get("coref", []),
                "evidences": relation.get("evidences", ""),
                "evidence_list": relation.get("evidence_list", []),
                "method": "timeout", "verdict": "not_enough_evidence",
                "verification": {}, "reverify_info": None, "graph_info": {},
            }

        batch_timeout = max(300, len(all_tasks) * 2)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_task = {executor.submit(verify_single, t): t for t in all_tasks}
            try:
                for future in tqdm(as_completed(future_to_task, timeout=batch_timeout),
                                   total=len(all_tasks), desc="  Complexity-Aware Verification"):
                    try:
                        i_idx, p_idx, r_idx, sr = future.result(timeout=30)
                        result_map[(i_idx, p_idx, r_idx)] = sr
                    except Exception as exc:
                        t = future_to_task[future]
                        print(f"    WARNING: GG verify timeout, discarded item={t[0]} para={t[1]} rel={t[2]}: {exc}")
            except TimeoutError:
                discarded = sum(1 for t in future_to_task.values() if (t[0], t[1], t[2]) not in result_map)
                for f in future_to_task:
                    f.cancel()
                print(f"    WARNING: complexity-aware batch timed out, discarded {discarded} tasks")

        results = []
        for item_idx, item in enumerate(items):
            sentences_result = []
            for para_idx, para_relation in enumerate(item["para_relations"]):
                for rel_idx, relation in enumerate(para_relation):
                    key = (item_idx, para_idx, rel_idx)
                    if key in result_map:
                        sentences_result.append(result_map[key])
            results.append({
                "id": item.get("id"),
                "question": item["question"],
                "response": item["response"],
                "sentences_result": sentences_result,
            })
        return results

    # ==========================================================================
    # 辅助方法：Token Usage 统计
    # ==========================================================================

    @staticmethod
    def _print_step_usage(step_name: str, usage: Dict[str, int]):
        p = usage.get("prompt_tokens", 0)
        c = usage.get("completion_tokens", 0)
        t = usage.get("total_tokens", 0)
        print(f"  [{step_name}] PromptTokens={p:,}  ResponseTokens={c:,}  Total={t:,}")

    @staticmethod
    def _print_usage_summary(usage_log: Dict[str, Dict[str, int]]):
        print(f"  {'─'*50}")
        print(f"  {'Step':<25} {'Prompt':>10} {'Response':>10} {'Total':>10}")
        print(f"  {'─'*50}")
        for step, u in usage_log.items():
            label = step.replace("_", " ").title()
            print(f"  {label:<25} {u['prompt_tokens']:>10,} {u['completion_tokens']:>10,} {u['total_tokens']:>10,}")
        print(f"  {'─'*50}")

    # ==========================================================================
    # 辅助方法：数据加载与保存
    # ==========================================================================

    def _load_jsonl_items(self, jsonl_file: str) -> List[Dict[str, Any]]:
        """
        从 JSONL 文件加载数据
        
        期望输入格式（每行一个 JSON 对象）：
            {"question": "...", "response": "...", "id": "..."(可选)}
            兼容: response 缺失时使用 answer 或 text 作为模型回答正文。
        """
        items = []
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                try:
                    sample = json.loads(line.strip())
                    question = sample.get('question', '')
                    text = (
                        sample.get('response')
                        or sample.get('answer')
                        or sample.get('text')
                        or ''
                    )
                    if not isinstance(text, str):
                        text = str(text)
                    text = text.strip()
                    
                    if not question or not text:
                        print(f"  Warning: Skipping item {idx + 1} due to missing question or response")
                        continue
                    
                    items.append({
                        'id': sample.get('id') or sample.get('question_id'),
                        'question': question,
                        'text': text,
                    })
                except json.JSONDecodeError as e:
                    print(f"  Error parsing JSON at line {idx + 1}: {e}")
                    continue
        
        return items

    def _save_checkpoint(self, data: List[Dict[str, Any]], filepath: str):
        """保存检查点数据到 JSONL 文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"  Saved {len(data)} items to {filepath}")

    def _load_checkpoint(self, filepath: str) -> List[Dict[str, Any]]:
        """从 JSONL 文件加载检查点数据"""
        items = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                items.append(json.loads(line.strip()))
        print(f"  Loaded {len(items)} items from {filepath}")
        return items


# ==============================================================================
# 主程序入口
# ==============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Fact-checking Workflow - 事实核查工作流',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 完整处理（从头开始）
  python workflow.py --file input.jsonl --output_dir ./checkpoints

  # 从指定步骤恢复处理
  python workflow.py --file input.jsonl --output_dir ./checkpoints --resume_from step2_coref
        """
    )
    
    # 输入输出配置
    parser.add_argument('--file', type=str, required=True, help='输入 JSONL 文件路径')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录（保存中间结果）')
    parser.add_argument('--resume_from', type=str, default='step1_sentences',
                        choices=['step1_sentences', 'step2_coref', 'step3_relations', 
                                'step4_evidences', 'step5_verification'],
                        help='从指定步骤恢复处理')
    
    # API 配置
    parser.add_argument('--model', type=str, default='gpt-4o-mini', help='Model name')
    parser.add_argument('--api_key', type=str, default=os.environ.get('OPENAI_API_KEY'), help='OpenAI API Key')
    # base_url=os.environ.get('OPENAI_BASE_URL')
    parser.add_argument('--base_url', type=str, default="http://localhost:7777/v1", help='OpenAI API Base URL')
    parser.add_argument('--max_retries', type=int, default=6, help='API 调用最大重试次数')
    
    # 搜索配置
    parser.add_argument('--num_results', type=int, default=10, help='Serper 搜索结果数量')
    parser.add_argument('--serper_api_key', type=str, default=os.environ.get('SERPER_API_KEY'), help='Serper API Key')
    parser.add_argument('--retrieve_mode', type=str, default='claim',
                        choices=['dual', 'jina', 'claim'],
                        help='证据检索模式: dual(claim & key), jina(只用Jina), claim(只用claim搜索)')
    
    # 句子分割配置
    parser.add_argument('--sentence_model_name', type=str, default='sat-12l-sm', help='句子分割模型名称')
    parser.add_argument('--sentence_model_device', type=str, default='cpu', help='句子分割模型设备')
    parser.add_argument('--sentence_model_threshold', type=float, default=0.2, help='句子分割阈值')
    
    # Complexity-Aware Verification 配置
    parser.add_argument('--diameter_threshold', type=int, default=DEFAULT_DIAMETER_THRESHOLD,
                        help='Element Graph 直径阈值 (delta)')
    parser.add_argument('--use_graph_guided', type=str, default='true',
                        choices=['true', 'false'],
                        help='是否启用 Complexity-Aware Verification (true/false)')

    # 并发配置
    parser.add_argument('--max_workers', type=int, default=20, help='最大并发线程数')
    
    args = parser.parse_args()

    # 构建配置
    config = WorkflowConfig(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        max_retries=args.max_retries,
        num_results=args.num_results,
        serper_api_key=args.serper_api_key,
        retrieve_mode=args.retrieve_mode,
        sentence_model_name=args.sentence_model_name,
        sentence_model_device=args.sentence_model_device,
        sentence_model_threshold=args.sentence_model_threshold,
        diameter_threshold=args.diameter_threshold,
        use_graph_guided=(args.use_graph_guided == 'true'),
        max_workers=args.max_workers,
    )
    
    # 初始化工作流
    workflow = Workflow(config=config)
    
    # 解析恢复步骤
    resume_step = None
    if args.resume_from:
        resume_step = ProcessingStep(args.resume_from)
    
    # 处理数据
    results = workflow.process_jsonl_with_checkpoints(
        args.file, 
        args.output_dir,
        resume_from_step=resume_step
    )
    
    print(f'Processing done! Total items: {len(results)}')
