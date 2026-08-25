#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
证据获取与检索模块 (V2)

基于 Serper 和 Jina Reader API 的高效证据获取:
- 双查询检索：原始 claim + Top4 高频实体
- 动态覆盖贪心筛选（Top-3 URL）
- 并发 Jina 抓取
- BM25 切片排序 + 上下文扩展
"""

import os
import json
import re
import requests
import hashlib
from typing import List, Dict, Any, Optional, Set
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from rank_bm25 import BM25Okapi
from nltk.tokenize import sent_tokenize

from serpersearch import SerperSearch, SearchCondition, SearchResult


def _sent_tokenize_without_download(text: str) -> List[str]:
    """Tokenize locally and avoid network access during module import."""
    try:
        return sent_tokenize(text)
    except LookupError:
        return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


# ==================== 配置 ====================

os.environ.setdefault('SERPER_API_KEY', "")
os.environ.setdefault('JINA_KEY', '')

DEFAULT_SERPER_TOP_K = 10
DEFAULT_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
DEFAULT_JINA_CACHE_DIR = os.path.join(DEFAULT_CACHE_DIR, "jina_reader")


# ==================== JinaEvidenceRetriever ====================

class JinaEvidenceRetriever:
    """
    High-efficiency evidence retriever using Serper search and Jina Reader API.
    
    Pipeline:
    1. Search with claim + top4 frequent entities
    2. Greedy coverage-based URL selection (Top-3)
    3. Concurrent Jina crawling
    4. Chunking and BM25 ranking
    5. Context expansion
    """
    
    DEFAULT_JINA_TIMEOUT = 25
    DEFAULT_CHUNK_SIZE = 300  # characters
    DEFAULT_CHUNK_OVERLAP = 40  # characters
    DEFAULT_TOP_URLS = 3
    DEFAULT_TOP_CHUNKS = 5
    
    def __init__(
        self,
        serper_api_key: Optional[str] = None,
        jina_api_key: Optional[str] = None,
        serper_top_k: int = DEFAULT_SERPER_TOP_K,
        top_urls: int = DEFAULT_TOP_URLS,
        top_chunks: int = DEFAULT_TOP_CHUNKS,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        jina_timeout: int = DEFAULT_JINA_TIMEOUT,
        max_workers: int = 20,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize JinaEvidenceRetriever.
        
        Args:
            serper_api_key: Serper API key (defaults to env SERPER_API_KEY)
            jina_api_key: Jina API key (defaults to env JINA_KEY)
            serper_top_k: Number of results from Serper
            top_urls: Number of top URLs to crawl (default: 3)
            top_chunks: Number of top chunks to return (default: 5)
            chunk_size: Chunk size in characters (default: 200)
            chunk_overlap: Chunk overlap in characters (default: 40)
            jina_timeout: Jina request timeout in seconds (default: 10)
            max_workers: Max concurrent workers for Jina crawling
            cache_dir: Cache directory path
        """
        self.serper_api_key = serper_api_key or os.getenv("SERPER_API_KEY")
        self.jina_api_key = jina_api_key or os.getenv("JINA_KEY")
        self.serper_top_k = serper_top_k
        self.top_urls = top_urls
        self.top_chunks = top_chunks
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.jina_timeout = jina_timeout
        self.max_workers = max_workers
        
        # Jina cache directory (stores each URL as a separate JSON file)
        self.jina_cache_dir = DEFAULT_JINA_CACHE_DIR
        os.makedirs(self.jina_cache_dir, exist_ok=True)
        
        # Serper search with SQLite cache at: .../cache/serper_search_cache.sqlite
        self.serper = SerperSearch(
            api_key=self.serper_api_key,
            num_results=serper_top_k,
            cache_dir=DEFAULT_CACHE_DIR,
        )
    
    # ==================== Jina Cache Methods ====================
    
    def _get_jina_cache_key(self, url: str) -> str:
        """Generate a cache key for URL using MD5 hash."""
        return hashlib.md5(url.encode()).hexdigest()
    
    def _get_jina_cache_file(self, cache_key: str) -> str:
        """Get cache file path for a URL."""
        return os.path.join(self.jina_cache_dir, f"{cache_key}.json")
    
    def _load_jina_cache(self, url: str) -> Optional[Dict[str, Any]]:
        """Load cached Jina result for a URL."""
        cache_key = self._get_jina_cache_key(url)
        cache_file = self._get_jina_cache_file(cache_key)
        
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    cached = json.load(f)
                    cached['from_cache'] = True
                    return cached
            except Exception:
                return None
        return None
    
    def _save_jina_cache(self, url: str, content: str):
        """Save Jina result to cache."""
        cache_key = self._get_jina_cache_key(url)
        cache_file = self._get_jina_cache_file(cache_key)
        
        try:
            data = {
                'url': url,
                'content': content,
                'error': None,
            }
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception as e:
            print(f"Warning: Failed to save Jina cache for {url[:50]}: {e}")
    
    # ==================== Entity Extraction ====================
    
    def _extract_top_entities_from_pairs(
        self,
        pairs: List[List[str]],
        top_k: int = 4
    ) -> List[str]:
        """
        Extract top-k most frequent entities from pairs.
        
        Args:
            pairs: List of entity pairs [["entity1", "entity2"], ...]
            top_k: Number of top entities to return
            
        Returns:
            List of top-k frequent entities
        """
        entity_counter = Counter()
        for pair in pairs:
            for entity in pair:
                if entity and isinstance(entity, str):
                    entity = entity.strip()
                    if entity:
                        entity_counter[entity] += 1
        
        # Sort by frequency descending, then alphabetically
        sorted_entities = sorted(
            entity_counter.items(),
            key=lambda x: (-x[1], x[0])
        )
        
        return [e for e, _ in sorted_entities[:top_k]]
    
    def _extract_keywords_from_entities(self, entities: List[str]) -> Set[str]:
        """Extract keywords from entity list for coverage scoring."""
        keywords = set()
        for entity in entities:
            if entity:
                keywords.add(entity.lower().strip())
                for word in entity.lower().split():
                    word = word.strip()
                    if len(word) > 2:
                        keywords.add(word)
        return keywords
    
    def _keyword_matches_whole_word(self, keyword: str, text: str) -> bool:
        """
        Check if keyword appears as whole word(s) in text.
        Avoids substring false positives (e.g., 'in' matching 'interesting').
        """
        pattern = r'\b' + re.escape(keyword) + r'\b'
        return bool(re.search(pattern, text, re.IGNORECASE))
    
    def _compute_global_frequency(
        self,
        search_results: List[SearchResult],
        keywords: Set[str]
    ) -> Dict[str, int]:
        """Compute global frequency of keywords across all snippets using whole-word matching."""
        freq_map = Counter()
        
        for result in search_results:
            snippet_lower = (result.snippet or "").lower()
            title_lower = (result.title or "").lower()
            combined_text = f"{title_lower} {snippet_lower}"
            
            for keyword in keywords:
                if self._keyword_matches_whole_word(keyword, combined_text):
                    freq_map[keyword] += 1
        
        return dict(freq_map)
    
    def _greedy_coverage_selection(
        self,
        search_results: List[SearchResult],
        keywords: Set[str],
        top_k: int = 3
    ) -> List[SearchResult]:
        """
        Greedy selection with hard priority for high-frequency keywords.
        
        Selection criteria (in order):
        1. HARD PRIORITY: Cover highest-frequency uncovered keyword first
        2. SOFT PRIORITY: Among equal max-freq, prefer more keyword coverage
        
        Args:
            search_results: List of search results from Serper
            keywords: Set of keywords to cover
            top_k: Number of snippets to select
            
        Returns:
            Selected search results prioritizing high-frequency keyword coverage
        """
        if not search_results or not keywords:
            return []
        
        freq_map = self._compute_global_frequency(search_results, keywords)
        
        # Pre-compute which keywords each result covers (using whole-word matching)
        result_keyword_map = {}
        all_matched_keywords = set()
        
        for idx, result in enumerate(search_results):
            snippet_lower = (result.snippet or "").lower()
            title_lower = (result.title or "").lower()
            combined_text = f"{title_lower} {snippet_lower}"
            
            matched_keywords = set()
            for keyword in keywords:
                if self._keyword_matches_whole_word(keyword, combined_text):
                    matched_keywords.add(keyword)
            result_keyword_map[idx] = matched_keywords
            all_matched_keywords.update(matched_keywords)
        
        # If no snippet covers any keyword, fall back to Serper ranking order
        if not all_matched_keywords:
            return search_results[:top_k]
        
        # Check if all keyword frequencies are equal (typically all 1s)
        # In this case, only coverage count matters
        freq_values = [freq_map.get(kw, 0) for kw in all_matched_keywords]
        all_freq_equal = len(set(freq_values)) <= 1
        
        selected_results = []
        covered_keywords = set()
        remaining_indices = list(range(len(search_results)))
        
        for round_idx in range(top_k):
            if not remaining_indices:
                break
            
            best_result = None
            best_idx = -1
            best_max_freq = -1      # Hard priority: max frequency of uncovered keywords
            best_coverage = -1      # Soft priority: number of uncovered keywords
            best_total_match = -1   # Fallback: total keywords matched (for redundancy)
            best_new_keywords = set()
            
            for idx in remaining_indices:
                matched_keywords = result_keyword_map[idx]
                uncovered_in_result = matched_keywords - covered_keywords
                total_matched = len(matched_keywords)
                
                if not uncovered_in_result:
                    # This result covers no new keywords, use total match as tiebreaker
                    max_freq = -1
                    coverage_count = 0
                else:
                    # Soft priority: count of new keywords covered
                    coverage_count = len(uncovered_in_result)
                    
                    if all_freq_equal:
                        # All frequencies equal: only compare by coverage count
                        max_freq = 0
                    else:
                        # Hard priority: find max frequency among uncovered keywords
                        max_freq = max(freq_map.get(kw, 0) for kw in uncovered_in_result)
                
                # Compare: (max_freq, coverage_count, total_matched) - higher is better
                if (max_freq, coverage_count, total_matched) > (best_max_freq, best_coverage, best_total_match):
                    best_max_freq = max_freq
                    best_coverage = coverage_count
                    best_total_match = total_matched
                    best_result = search_results[idx]
                    best_idx = idx
                    best_new_keywords = uncovered_in_result
            
            # Continue selection even if no new keywords (for redundancy/diversity)
            # Only stop if no result found at all
            if best_result is None:
                break
            
            if best_idx in remaining_indices:
                selected_results.append(best_result)
                covered_keywords.update(best_new_keywords)
                remaining_indices.remove(best_idx)
        
        # If we still need more URLs, fill from remaining by Serper order
        if len(selected_results) < top_k and remaining_indices:
            selected_urls = {r.url for r in selected_results}
            for idx in range(len(search_results)):
                if len(selected_results) >= top_k:
                    break
                if search_results[idx].url not in selected_urls:
                    selected_results.append(search_results[idx])
                    selected_urls.add(search_results[idx].url)
        
        return selected_results
    
    def _clean_content(self, text: str) -> str:
        """
        Clean fetched content: remove noise, navigation, images, links, etc.
        """
        if not text:
            return ""
        
        # Remove markdown image syntax: ![alt](url) or ![alt]
        text = re.sub(r'!\[([^\]]*)\]\([^)]*\)', '', text)
        text = re.sub(r'!\[[^\]]*\]', '', text)
        
        # Remove markdown links but keep text: [text](url) -> text
        text = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', text)
        
        # Remove standalone URLs
        text = re.sub(r'https?://\S+', '', text)
        
        # Remove common noise patterns
        noise_patterns = [
            r'Cookie[s]?\s*(Policy|Settings|Preferences)',
            r'Privacy\s*Policy',
            r'Terms\s+of\s+(Service|Use)',
            r'Subscribe.*?newsletter',
            r'Sign\s+up.*?free',
            r'Advertisement',
            r'\[.*?AD.*?\]',
            r'Skip\s+to\s+(main\s+)?content',
            r'Menu\s*Close',
            r'Share\s+(on|via|this)',
            r'Follow\s+us\s+on',
            r'Related\s+Articles?:?',
            r'Read\s+More:?',
            r'See\s+Also:?',
            r'Tags?:',
            r'Categories?:',
            r'Log\s+In\s*\n*Forgot\s+Account\?',
            r'All\s+reactions:.*?shares',
            r'Like\s*Comment\s*Share',
            r'Most\s+relevant.*?filtered\s+out\.',
            r'Free\s+online\s+reading.*',
            r'Save\s+and\s+organize\s+content.*',
            r'Link\s+account\s+to\s+institutional.*',
            r'Download\s*\n',
            r'XML\s*\n',
            r'PDF\s*\n',
            r'\*\s*\*\s*\*',  # markdown horizontal rules
            r'_{3,}',         # underline separators
            r'-{3,}',         # dash separators
            r'={3,}',         # equal separators
        ]
        
        for pattern in noise_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove lines that are just navigation or too short
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            # Skip empty lines, very short lines, or lines with only special chars
            if not line:
                continue
            if len(line) < 15 and not any(c.isalpha() for c in line):
                continue
            # Skip lines that look like navigation menus
            if line.startswith('*') and len(line) < 50 and line.count('*') > 2:
                continue
            cleaned_lines.append(line)
        
        text = '\n'.join(cleaned_lines)
        
        # Remove excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        return text.strip()
    
    def _fetch_url_jina(self, url: str, use_cache: bool = True) -> Dict[str, Any]:
        """Fetch URL content using Jina Reader API with caching."""
        # Check cache first
        if use_cache:
            cached = self._load_jina_cache(url)
            if cached and cached.get('content'):
                return cached
        
        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {self.jina_api_key}',
            'X-Return-Format': 'markdown',
            'X-Timeout': str(self.jina_timeout),
        }
        
        try:
            request_url = f"https://r.jina.ai/{url}"
            resp = requests.get(request_url, headers=headers, timeout=self.jina_timeout)
            
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    if isinstance(data, dict) and 'data' in data:
                        inner_data = data.get('data', {})
                        content = inner_data.get('content', '') or inner_data.get('text', '')
                    else:
                        content = resp.text
                except json.JSONDecodeError:
                    content = resp.text
                
                # Clean the content to remove noise
                content = self._clean_content(content)
                
                # Save to cache if content is meaningful
                if content and len(content) > 50:
                    self._save_jina_cache(url, content)
                
                return {'url': url, 'content': content, 'error': None}
            else:
                return {'url': url, 'content': '', 'error': f"HTTP {resp.status_code}"}
        
        except requests.exceptions.Timeout:
            return {'url': url, 'content': '', 'error': 'Timeout'}
        except Exception as e:
            return {'url': url, 'content': '', 'error': str(e)}
    
    def _fetch_urls_concurrent(self, urls: List[str], verbose: bool = True) -> List[Dict[str, Any]]:
        """Fetch multiple URLs concurrently with caching."""
        results = []
        failed = []
        cache_hits = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_url = {executor.submit(self._fetch_url_jina, url): url for url in urls}
            
            for future in as_completed(future_to_url):
                result = future.result()
                if result['content'] and not result['error']:
                    results.append(result)
                    if result.get('from_cache'):
                        cache_hits += 1
                else:
                    failed.append((result['url'], result.get('error', 'Empty content')))
        
        if verbose:
            cache_info = f" ({cache_hits} from cache)" if cache_hits > 0 else ""
            print(f"  Jina fetch: {len(results)}/{len(urls)} succeeded{cache_info}")
            if failed:
                for url, err in failed[:3]:  # Show first 3 failures
                    print(f"    Failed: {url[:50]}... ({err})")
        
        return results
    
    def _chunk_text_by_sentences(
        self,
        text: str,
        target_chunk_size: int = 500,
        overlap: int = 50
    ) -> List[str]:
        """
        Chunk text by word count with sentence boundary preservation.
        Based on FaStfact/pipeline/retriever.py implementation.
        
        Args:
            text: Input text to chunk
            target_chunk_size: Target chunk size in words
            overlap: Number of overlapping words between chunks
            
        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []
        
        text = text.strip()
        # Remove empty lines
        text = "\n".join(line for line in text.splitlines() if line.strip())
        
        # Prefer NLTK when its data is installed; otherwise use a local fallback.
        sentences = _sent_tokenize_without_download(text)
        
        if not sentences:
            return [text] if text else []
        
        chunks = []
        current_chunk = []
        current_word_count = 0
        
        for sentence in sentences:
            sentence_word_count = len(sentence.split())
            
            # If adding this sentence exceeds target size and chunk is not empty, finalize
            if current_word_count + sentence_word_count > target_chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                
                # Start new chunk with overlap (last N words from previous chunk)
                if overlap > 0:
                    overlap_words = " ".join(current_chunk).split()[-overlap:]
                    current_chunk = overlap_words + [sentence]
                    current_word_count = len(overlap_words) + sentence_word_count
                else:
                    current_chunk = [sentence]
                    current_word_count = sentence_word_count
            else:
                current_chunk.append(sentence)
                current_word_count += sentence_word_count
        
        # Add the last chunk if not empty
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks
    
    def _rank_chunks_bm25(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Rank chunks using BM25 with simple whitespace tokenization.
        Based on FaStfact/pipeline/retriever.py implementation.
        """
        if not chunks:
            return []
        
        # Tokenize chunks using simple split (matching retriever.py)
        tokenized_chunks = []
        for chunk in chunks:
            text = chunk.get('text', '').strip()
            tokenized = text.split() if text else []
            tokenized_chunks.append(tokenized)
        
        # Tokenize query
        tokenized_query = query.split()
        
        try:
            bm25 = BM25Okapi(tokenized_chunks)
            # Get top_k indices using get_top_n
            top_indices = bm25.get_top_n(tokenized_query, range(len(chunks)), n=top_k)
            
            # Build result with scores
            ranked_chunks = []
            scores = bm25.get_scores(tokenized_query)
            
            for idx in top_indices:
                chunk_copy = chunks[idx].copy()
                chunk_copy['bm25_score'] = float(scores[idx])
                ranked_chunks.append(chunk_copy)
            
            return ranked_chunks
            
        except Exception as e:
            # Fallback: return first top_k chunks if BM25 fails
            print(f"Warning: BM25 ranking failed: {e}")
            return chunks[:top_k]
    
    def _expand_context(
        self,
        selected_chunks: List[Dict[str, Any]],
        all_chunks: List[Dict[str, Any]],
        url_to_chunks: Dict[str, List[int]]
    ) -> List[Dict[str, Any]]:
        """
        Expand selected chunks with surrounding context.
        For each selected chunk i, include chunks i-1 and i+1.
        """
        expanded = []
        
        for chunk in selected_chunks:
            source_url = chunk.get('source_url', '')
            chunk_idx = chunk.get('chunk_idx', 0)
            
            url_chunks = url_to_chunks.get(source_url, [])
            context_texts = []
            
            # Previous chunk
            if chunk_idx > 0 and (chunk_idx - 1) in url_chunks:
                for c in all_chunks:
                    if c.get('source_url') == source_url and c.get('chunk_idx') == chunk_idx - 1:
                        context_texts.append(c['text'])
                        break
            
            # Current chunk
            context_texts.append(chunk['text'])
            
            # Next chunk
            if (chunk_idx + 1) in url_chunks:
                for c in all_chunks:
                    if c.get('source_url') == source_url and c.get('chunk_idx') == chunk_idx + 1:
                        context_texts.append(c['text'])
                        break
            
            expanded_text = "\n\n".join(context_texts)
            
            expanded.append({
                'text': expanded_text,
                'source_url': source_url,
                'bm25_score': chunk.get('bm25_score', 0),
                'original_chunk_idx': chunk_idx,
            })
        
        return expanded
    
    def retrieve_for_claim(
        self,
        claim: str,
        pairs: List[List[str]],
        search_condition: Optional[SearchCondition] = None,
        top_k: int = 5,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Retrieve evidence for a claim.
        
        Search strategy:
        1. Search with original claim
        2. Search with top-4 frequent entities from pairs
        3. Merge results and apply greedy coverage selection
        
        Args:
            claim: The claim text
            pairs: List of entity pairs [["entity1", "entity2"], ...]
            search_condition: Optional search condition
            top_k: Number of top evidences to return
            verbose: Whether to print debug info
            
        Returns:
            Dict with claim, evidences, and metadata
        """
        # Step 1: Extract top-4 frequent entities
        top_entities = self._extract_top_entities_from_pairs(pairs, top_k=4)
        
        # Step 2: Build queries and search
        queries = [claim]
        if top_entities:
            entity_query = " ".join(top_entities)
            queries.append(entity_query)
        
        # Merge search results from both queries
        all_search_results = []
        seen_urls = set()
        
        for query in queries:
            results = self.serper.search(query, condition=search_condition)
            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    all_search_results.append(r)
        
        if verbose:
            print(f"  Serper: found {len(all_search_results)} unique URLs")
        
        if not all_search_results:
            return {
                'claim': claim,
                'pairs': pairs,
                'queries': queries,
                'top_entities': top_entities,
                'evidences': [],
                'evidence_text': "No evidence found.",
                'total_found': 0,
            }
        
        # Step 3: Greedy coverage selection
        keywords = self._extract_keywords_from_entities(top_entities)
        selected_results = self._greedy_coverage_selection(
            all_search_results, keywords, top_k=self.top_urls
        )
        
        if verbose:
            print(f"  Coverage selection: {len(selected_results)} URLs selected")
            for r in selected_results:
                print(f"    - {r.url[:60]}...")
        
        if not selected_results:
            return {
                'claim': claim,
                'pairs': pairs,
                'queries': queries,
                'top_entities': top_entities,
                'evidences': [],
                'evidence_text': "No evidence found.",
                'total_found': 0,
            }
        
        # Step 4: Concurrent Jina crawling
        urls = [r.url for r in selected_results]
        fetched_docs = self._fetch_urls_concurrent(urls, verbose=verbose)
        
        if not fetched_docs:
            if verbose:
                print("  Warning: All Jina fetches failed!")
            return {
                'claim': claim,
                'pairs': pairs,
                'queries': queries,
                'top_entities': top_entities,
                'evidences': [],
                'evidence_text': "No evidence found.",
                'total_found': 0,
            }
        
        # Step 5: Chunk documents
        all_chunks = []
        url_to_chunks = {}
        
        for doc in fetched_docs:
            url = doc['url']
            content = doc['content']
            
            if verbose:
                print(f"  Doc {url[:40]}...: {len(content)} chars")
            
            text_chunks = self._chunk_text_by_sentences(
                content,
                target_chunk_size=self.chunk_size,
                overlap=self.chunk_overlap
            )
            
            chunk_indices = []
            for idx, chunk_text in enumerate(text_chunks):
                all_chunks.append({
                    'text': chunk_text,
                    'source_url': url,
                    'chunk_idx': idx,
                })
                chunk_indices.append(idx)
            
            url_to_chunks[url] = chunk_indices
        
        if verbose:
            print(f"  Chunking: {len(all_chunks)} total chunks from {len(fetched_docs)} docs")
        
        if not all_chunks:
            if verbose:
                print("  Warning: No chunks generated from fetched documents!")
            return {
                'claim': claim,
                'pairs': pairs,
                'queries': queries,
                'top_entities': top_entities,
                'evidences': [],
                'evidence_text': "No evidence found.",
                'total_found': 0,
            }
        
        # Step 6: BM25 ranking with claim as query
        ranked_chunks = self._rank_chunks_bm25(claim, all_chunks, top_k=self.top_chunks)
        
        if verbose:
            print(f"  BM25: ranked {len(ranked_chunks)} chunks")
        
        # Step 7: Context expansion
        expanded_chunks = self._expand_context(ranked_chunks, all_chunks, url_to_chunks)
        
        # Step 8: Deduplicate and build results
        evidences = []
        seen_texts = set()
        
        for chunk in expanded_chunks:
            text_hash = hashlib.md5(chunk['text'].encode()).hexdigest()[:16]
            if text_hash not in seen_texts:
                seen_texts.add(text_hash)
                evidences.append({
                    'evidence_text': chunk['text'],
                    'source_url': chunk['source_url'],
                    'relevance_score': chunk.get('bm25_score', 0.0),
                })
        
        # Sort by relevance and take top_k
        evidences.sort(key=lambda x: -x['relevance_score'])
        top_evidences = evidences[:top_k]
        
        # Format evidence text
        evidence_text = "\n\n".join([
            f"[Evidence {i+1}]\n{ev['evidence_text']}"
            for i, ev in enumerate(top_evidences)
        ])
        
        return {
            'claim': claim,
            'pairs': pairs,
            'queries': queries,
            'top_entities': top_entities,
            'evidences': top_evidences,
            'evidence_text': evidence_text,
            'total_found': len(evidences),
        }
    



    def retrieve_for_claim_serper_only(
        self,
        claim: str,
        pairs: List[List[str]],
        search_condition: Optional[SearchCondition] = None,
        top_k: int = 20,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """
        Retrieve evidence using only Serper search (no Jina fetching).
        Returns Serper snippets directly as evidence.
        
        Args:
            claim: The claim text
            pairs: List of entity pairs [["entity1", "entity2"], ...]
            search_condition: Optional search condition
            top_k: Number of top evidences to return (default: 20)
            verbose: Whether to print debug info
            
        Returns:
            Dict with claim, evidences (from Serper snippets), and metadata
        """
        # Step 1: Extract top-4 frequent entities
        top_entities = self._extract_top_entities_from_pairs(pairs, top_k=4)
        
        # Step 2: Build queries and search
        queries = [claim]
        if top_entities:
            entity_query = " ".join(top_entities)
            queries.append(entity_query)
        
        # Merge search results from both queries
        all_search_results = []
        seen_urls = set()
        
        for query in queries:
            results = self.serper.search(query, condition=search_condition)
            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    all_search_results.append(r)
        
        if verbose:
            print(f"  Serper: found {len(all_search_results)} unique URLs")
        
        if not all_search_results:
            return {
                'claim': claim,
                'pairs': pairs,
                'queries': queries,
                'top_entities': top_entities,
                'evidences': [],
                'evidence_text': "No evidence found.",
                'total_found': 0,
            }
        
        # Step 3: Convert Serper results to evidence format (use snippet as evidence_text)
        evidences = []
        for idx, result in enumerate(all_search_results[:top_k]):
            # Combine title and snippet for more context
            snippet = result.snippet or ""
            title = result.title or ""
            evidence_text = f"{title}\n{snippet}".strip() if title else snippet
            
            if evidence_text:
                evidences.append({
                    'evidence_text': evidence_text,
                    'source_url': result.url,
                    'relevance_score': 1.0 - (idx / max(len(all_search_results), 1)),  # Rank-based score
                })
        
        # Format evidence text for LLM
        evidence_text = "\n\n".join([
            f"[Evidence {i+1}]\n{ev['evidence_text']}"
            for i, ev in enumerate(evidences)
        ])
        
        return {
            'claim': claim,
            'pairs': pairs,
            'queries': queries,
            'top_entities': top_entities,
            'evidences': evidences,
            'evidence_text': evidence_text,
            'total_found': len(evidences),
        }
    
    def retrieve_for_claims_batch_serper_only(
        self,
        claims_data: List[Dict[str, Any]],
        search_condition: Optional[SearchCondition] = None,
        top_k: int = 20,
        verbose: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Batch retrieve evidence for multiple claims using only Serper (no Jina).
        
        Args:
            claims_data: List of dicts with 'claim' and 'pairs' keys
            search_condition: Optional search condition
            top_k: Number of top evidences per claim (default: 20)
            verbose: Whether to print debug info
            
        Returns:
            List of evidence results, one per claim
        """
        import time
        
        if not claims_data:
            return []
        
        total_start = time.time()
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Batch Serper-Only Retrieval: {len(claims_data)} claims")
            print(f"{'='*60}")
        
        # Step 1: Build queries for all claims
        all_queries = []  # (claim_idx, query)
        claim_metadata = []
        
        for idx, item in enumerate(claims_data):
            claim = item.get('claim', '')
            pairs = item.get('pairs', [])
            top_entities = self._extract_top_entities_from_pairs(pairs, top_k=4)
            
            queries = [claim]
            if top_entities:
                entity_query = " ".join(top_entities)
                queries.append(entity_query)
            
            for q in queries:
                all_queries.append((idx, q))
            
            claim_metadata.append({
                'claim': claim,
                'pairs': pairs,
                'top_entities': top_entities,
                'queries': queries,
            })
        
        # Step 2: Concurrent Serper search
        step2_start = time.time()
        claim_to_results = {i: [] for i in range(len(claims_data))}
        seen_urls_per_claim = {i: set() for i in range(len(claims_data))}
        
        def search_single(query_data):
            claim_idx, query = query_data
            try:
                results = self.serper.search(query, condition=search_condition)
                return (claim_idx, results)
            except Exception as e:
                if verbose:
                    print(f"    Search error for claim {claim_idx}: {e}")
                return (claim_idx, [])
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(search_single, q) for q in all_queries]
            for future in as_completed(futures):
                claim_idx, results = future.result()
                for r in results:
                    if r.url not in seen_urls_per_claim[claim_idx]:
                        seen_urls_per_claim[claim_idx].add(r.url)
                        claim_to_results[claim_idx].append(r)
        
        if verbose:
            total_urls = sum(len(v) for v in claim_to_results.values())
            print(f"  Serper found {total_urls} total URLs ({time.time() - step2_start:.1f}s)")
        
        # Step 3: Convert to evidence format
        results = []
        for idx in range(len(claims_data)):
            claim = claim_metadata[idx]['claim']
            pairs = claim_metadata[idx]['pairs']
            top_entities = claim_metadata[idx]['top_entities']
            queries = claim_metadata[idx]['queries']
            search_results = claim_to_results[idx]
            
            if not search_results:
                results.append({
                    'claim': claim,
                    'pairs': pairs,
                    'queries': queries,
                    'top_entities': top_entities,
                    'evidences': [],
                    'evidence_text': "No evidence found.",
                    'total_found': 0,
                })
                continue
            
            # Convert to evidence format
            evidences = []
            for i, result in enumerate(search_results[:top_k]):
                snippet = result.snippet or ""
                title = result.title or ""
                evidence_text = f"{title}\n{snippet}".strip() if title else snippet
                
                if evidence_text:
                    evidences.append({
                        'evidence_text': evidence_text,
                        'source_url': result.url,
                        'relevance_score': 1.0 - (i / max(len(search_results), 1)),
                    })
            
            evidence_text = "\n\n".join([
                f"[Evidence {i+1}]\n{ev['evidence_text']}"
                for i, ev in enumerate(evidences)
            ])
            
            results.append({
                'claim': claim,
                'pairs': pairs,
                'queries': queries,
                'top_entities': top_entities,
                'evidences': evidences,
                'evidence_text': evidence_text,
                'total_found': len(evidences),
            })
        
        if verbose:
            print(f"  Total time: {time.time() - total_start:.1f}s")
            print(f"{'='*60}\n")
        
        return results
    
    def retrieve_for_claims_batch_serper_claim_only(
        self,
        claims_data: List[Dict[str, Any]],
        search_condition: Optional[SearchCondition] = None,
        top_k: int = 10,
        verbose: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Batch retrieve evidence using only the claim text (no keyword expansion).
        
        Simplified version that only uses the original claim as query,
        without entity extraction or keyword expansion.
        
        Args:
            claims_data: List of dicts with 'claim' key (pairs optional)
            search_condition: Optional search condition
            top_k: Number of top evidences per claim (default: 20)
            verbose: Whether to print debug info
            
        Returns:
            List of evidence results, one per claim
        """
        import time
        
        if not claims_data:
            return []
        
        total_start = time.time()
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Batch Serper Claim-Only Retrieval: {len(claims_data)} claims")
            print(f"{'='*60}")
        
        # Step 1: Build queries (only claim, no expansion)
        all_queries = []  # (claim_idx, query)
        claim_metadata = []
        
        for idx, item in enumerate(claims_data):
            claim = item.get('claim', '')
            pairs = item.get('pairs', [])
            
            if claim.strip():
                all_queries.append((idx, claim))
            
            claim_metadata.append({
                'claim': claim,
                'pairs': pairs,
                'queries': [claim] if claim.strip() else [],
            })
        
        # Step 2: Concurrent Serper search
        step2_start = time.time()
        claim_to_results = {i: [] for i in range(len(claims_data))}
        seen_urls_per_claim = {i: set() for i in range(len(claims_data))}
        
        def search_single(query_data):
            claim_idx, query = query_data
            try:
                results = self.serper.search(query, condition=search_condition)
                return (claim_idx, results)
            except Exception as e:
                if verbose:
                    print(f"    Search error for claim {claim_idx}: {e}")
                return (claim_idx, [])
        
        from tqdm import tqdm as _tqdm
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(search_single, q) for q in all_queries]
            for future in _tqdm(as_completed(futures), total=len(futures), desc="  Evidence retrieval"):
                claim_idx, results = future.result()
                for r in results:
                    if r.url not in seen_urls_per_claim[claim_idx]:
                        seen_urls_per_claim[claim_idx].add(r.url)
                        claim_to_results[claim_idx].append(r)
        
        if verbose:
            total_urls = sum(len(v) for v in claim_to_results.values())
            print(f"  Serper found {total_urls} total URLs ({time.time() - step2_start:.1f}s)")
        
        # Step 3: Convert to evidence format
        results = []
        for idx in range(len(claims_data)):
            claim = claim_metadata[idx]['claim']
            pairs = claim_metadata[idx]['pairs']
            queries = claim_metadata[idx]['queries']
            search_results = claim_to_results[idx]
            
            if not search_results:
                results.append({
                    'claim': claim,
                    'pairs': pairs,
                    'queries': queries,
                    'evidences': [],
                    'evidence_text': "No evidence found.",
                    'total_found': 0,
                })
                continue
            
            # Convert to evidence format
            evidences = []
            for i, result in enumerate(search_results[:top_k]):
                snippet = result.snippet or ""
                title = result.title or ""
                evidence_text = f"{title}\n{snippet}".strip() if title else snippet
                
                if evidence_text:
                    evidences.append({
                        'evidence_text': evidence_text,
                        'source_url': result.url,
                        'relevance_score': 1.0 - (i / max(len(search_results), 1)),
                    })
            
            evidence_text = "\n\n".join([
                f"[Evidence {i+1}]\n{ev['evidence_text']}"
                for i, ev in enumerate(evidences)
            ])
            
            results.append({
                'claim': claim,
                'pairs': pairs,
                'queries': queries,
                'evidences': evidences,
                'evidence_text': evidence_text,
                'total_found': len(evidences),
            })
        
        if verbose:
            print(f"  Total time: {time.time() - total_start:.1f}s")
            print(f"{'='*60}\n")
        
        return results
    
    def retrieve_for_claims_batch(
        self,
        claims_data: List[Dict[str, Any]],
        search_condition: Optional[SearchCondition] = None,
        top_k: int = 5,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Batch retrieve evidence for multiple claims with concurrent processing.
        
        Args:
            claims_data: List of dicts with 'claim' and 'pairs' keys
            search_condition: Optional search condition
            top_k: Number of top evidences per claim
            verbose: Whether to print debug info
            
        Returns:
            List of evidence results, one per claim
        """
        import time
        
        if not claims_data:
            return []
        
        total_start = time.time()
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Batch Evidence Retrieval: {len(claims_data)} claims (max_workers={self.max_workers})")
            print(f"{'='*60}")
        
        # Step 1: Extract entities and build queries for all claims
        all_queries = []  # (claim_idx, query)
        claim_metadata = []  # Store metadata for each claim
        
        for idx, item in enumerate(claims_data):
            claim = item.get('claim', '')
            pairs = item.get('pairs', [])
            top_entities = self._extract_top_entities_from_pairs(pairs, top_k=4)
            
            queries = [claim]
            if top_entities:
                entity_query = " ".join(top_entities)
                queries.append(entity_query)
            
            for q in queries:
                all_queries.append((idx, q))
            
            claim_metadata.append({
                'claim': claim,
                'pairs': pairs,
                'top_entities': top_entities,
                'queries': queries,
            })
        
        if verbose:
            print(f"  Step 1: Built {len(all_queries)} queries for {len(claims_data)} claims")
        
        # Step 2: Concurrent Serper search for all queries
        step2_start = time.time()
        claim_to_results = {i: [] for i in range(len(claims_data))}
        seen_urls_per_claim = {i: set() for i in range(len(claims_data))}
        
        def search_single(query_data):
            claim_idx, query = query_data
            try:
                results = self.serper.search(query, condition=search_condition)
                return (claim_idx, results)
            except Exception as e:
                if verbose:
                    print(f"    Search error for claim {claim_idx}: {e}")
                return (claim_idx, [])
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(search_single, q) for q in all_queries]
            for future in as_completed(futures):
                claim_idx, results = future.result()
                for r in results:
                    if r.url not in seen_urls_per_claim[claim_idx]:
                        seen_urls_per_claim[claim_idx].add(r.url)
                        claim_to_results[claim_idx].append(r)
        
        if verbose:
            total_urls = sum(len(v) for v in claim_to_results.values())
            print(f"  Step 2: Serper found {total_urls} total URLs ({time.time() - step2_start:.1f}s)")
        
        # Step 3: Greedy coverage selection for each claim
        step3_start = time.time()
        claim_to_selected = {}
        all_urls_to_fetch = set()
        
        for idx in range(len(claims_data)):
            keywords = self._extract_keywords_from_entities(claim_metadata[idx]['top_entities'])
            selected = self._greedy_coverage_selection(
                claim_to_results[idx], keywords, top_k=self.top_urls
            )
            claim_to_selected[idx] = selected
            for r in selected:
                all_urls_to_fetch.add(r.url)
        
        if verbose:
            print(f"  Step 3: Selected {len(all_urls_to_fetch)} unique URLs ({time.time() - step3_start:.1f}s)")
        
        # Step 4: Concurrent Jina fetch for all unique URLs
        step4_start = time.time()
        url_to_content = {}
        fetched_docs = self._fetch_urls_concurrent(list(all_urls_to_fetch), verbose=verbose)
        for doc in fetched_docs:
            if doc['content']:
                url_to_content[doc['url']] = doc['content']
        
        if verbose:
            print(f"  Step 4: Jina fetched {len(url_to_content)} documents ({time.time() - step4_start:.1f}s)")
        
        # Step 5: Process each claim individually (chunking + BM25)
        step5_start = time.time()
        results = []
        
        for idx in range(len(claims_data)):
            claim = claim_metadata[idx]['claim']
            pairs = claim_metadata[idx]['pairs']
            top_entities = claim_metadata[idx]['top_entities']
            queries = claim_metadata[idx]['queries']
            selected_results = claim_to_selected[idx]
            
            # Get content for this claim's selected URLs
            claim_docs = []
            for r in selected_results:
                if r.url in url_to_content:
                    claim_docs.append({'url': r.url, 'content': url_to_content[r.url]})
            
            if not claim_docs:
                results.append({
                    'claim': claim,
                    'pairs': pairs,
                    'queries': queries,
                    'top_entities': top_entities,
                    'evidences': [],
                    'evidence_text': "No evidence found.",
                    'total_found': 0,
                })
                continue
            
            # Chunk documents
            all_chunks = []
            url_to_chunks = {}
            
            for doc in claim_docs:
                url = doc['url']
                content = doc['content']
                
                text_chunks = self._chunk_text_by_sentences(
                    content,
                    target_chunk_size=self.chunk_size,
                    overlap=self.chunk_overlap
                )
                
                chunk_indices = []
                for chunk_idx, chunk_text in enumerate(text_chunks):
                    all_chunks.append({
                        'text': chunk_text,
                        'source_url': url,
                        'chunk_idx': chunk_idx,
                    })
                    chunk_indices.append(chunk_idx)
                
                url_to_chunks[url] = chunk_indices
            
            if not all_chunks:
                results.append({
                    'claim': claim,
                    'pairs': pairs,
                    'queries': queries,
                    'top_entities': top_entities,
                    'evidences': [],
                    'evidence_text': "No evidence found.",
                    'total_found': 0,
                })
                continue
            
            # BM25 ranking
            ranked_chunks = self._rank_chunks_bm25(claim, all_chunks, top_k=self.top_chunks)
            
            # Context expansion
            expanded_chunks = self._expand_context(ranked_chunks, all_chunks, url_to_chunks)
            
            # Deduplicate and build results
            evidences = []
            seen_texts = set()
            
            for chunk in expanded_chunks:
                text_hash = hashlib.md5(chunk['text'].encode()).hexdigest()[:16]
                if text_hash not in seen_texts:
                    seen_texts.add(text_hash)
                    evidences.append({
                        'evidence_text': chunk['text'],
                        'source_url': chunk['source_url'],
                        'relevance_score': chunk.get('bm25_score', 0.0),
                    })
            
            evidences.sort(key=lambda x: -x['relevance_score'])
            top_evidences = evidences[:top_k]
            
            evidence_text = "\n\n".join([
                f"[Evidence {i+1}]\n{ev['evidence_text']}"
                for i, ev in enumerate(top_evidences)
            ])
            
            results.append({
                'claim': claim,
                'pairs': pairs,
                'queries': queries,
                'top_entities': top_entities,
                'evidences': top_evidences,
                'evidence_text': evidence_text,
                'total_found': len(evidences),
            })
        
        if verbose:
            print(f"  Step 5: Processed {len(results)} claims ({time.time() - step5_start:.1f}s)")
            print(f"  Total time: {time.time() - total_start:.1f}s")
            print(f"{'='*60}\n")
        
        return results


# ==================== 便捷函数 ====================

def run_jina_evidence_pipeline(
    claim: str,
    pairs: List[List[str]],
    serper_api_key: Optional[str] = None,
    jina_api_key: Optional[str] = None,
    top_urls: int = 3,
    top_chunks: int = 5,
) -> Dict[str, Any]:
    """
    Convenience function to run the JinaEvidenceRetriever pipeline.
    
    Args:
        claim: The claim text
        pairs: List of entity pairs [["entity1", "entity2"], ...]
        serper_api_key: Serper API key
        jina_api_key: Jina API key
        top_urls: Number of top URLs to crawl
        top_chunks: Number of top chunks to return
        
    Returns:
        Evidence result dict
    """
    retriever = JinaEvidenceRetriever(
        serper_api_key=serper_api_key,
        jina_api_key=jina_api_key,
        top_urls=top_urls,
        top_chunks=top_chunks,
    )
    
    return retriever.retrieve_for_claim(claim, pairs)


def format_evidences_for_llm(evidences: List[Dict[str, Any]], max_length: int = 8000) -> str:
    """
    Format evidences for LLM consumption.
    
    Args:
        evidences: List of evidence dicts with 'evidence_text' field
        max_length: Maximum total character length
        
    Returns:
        Formatted evidence string
    """
    if not evidences:
        return "No evidence found."
    
    parts = []
    current_length = 0
    
    for i, ev in enumerate(evidences):
        text = ev.get('evidence_text', ev.get('text', ''))
        part = f"[Evidence {i+1}]\n{text}\n"
        
        if current_length + len(part) > max_length:
            break
        
        parts.append(part)
        current_length += len(part)
    
    return "\n".join(parts)


# ==================== Demo ====================

if __name__ == "__main__":
    print("=" * 80)
    print("JinaEvidenceRetriever Demo")
    print("=" * 80)
    
    test_claim = "Vincenzo Tusa was born in Palermo and dedicated his career to uncovering and safeguarding the island's rich archaeological legacy."
    test_pairs = [
        ["Vincenzo Tusa", "Palermo"],
        ["Vincenzo Tusa", "archaeological legacy"],
        ["archaeological legacy", "Greek civilizations"],
        ["archaeological legacy", "Phoenician civilizations"],
    ]
    
    print(f"\nClaim: {test_claim}")
    print(f"Pairs: {test_pairs}")
    
    serper_api_key = os.getenv("SERPER_API_KEY")
    jina_api_key = os.getenv("JINA_KEY")
    
    try:
        retriever = JinaEvidenceRetriever(
            serper_api_key=serper_api_key,
            jina_api_key=jina_api_key,
            top_urls=3,
            top_chunks=5,
        )
        
        result = retriever.retrieve_for_claim(
            claim=test_claim,
            pairs=test_pairs,
            top_k=5,
        )
        
        print(f"\n--- Results ---")
        print(f"Queries used: {result['queries']}")
        print(f"Top entities: {result['top_entities']}")
        print(f"Found {result['total_found']} evidences, returning top {len(result['evidences'])}")
        # print(f"\nEvidence preview:\n{result['evidence_text']}...")
        for i, evi in enumerate(result['evidences']):
            print(f"Evidence {i+1}: {evi}")
        
        # Save result
        output_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'evidence_demo_v2.json')
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"\n>>> Result saved to: {output_file}")
        
    except Exception as e:
        import traceback
        print(f"\n[Error] {e}")
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("Demo Complete!")
    print("=" * 80)
