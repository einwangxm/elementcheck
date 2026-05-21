#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
搜索引擎模块

使用 Serper API 进行证据检索，支持 Google 搜索。
用于获取可核查性验证所需的网络证据。
"""

import os
import re
import json
import http.client
import sqlite3
import threading
import queue
import atexit
import logging
from typing import List, Optional, Dict, Any, ClassVar, Union
from dataclasses import dataclass, field
from submodular import select_evidences_for_claims

logger = logging.getLogger(__name__)

DEFAULT_SEREPR_CACHE_URL = os.environ.get("RETRIEVAL_CACHE_URL", "http://localhost:8765").rstrip("/")
SEREPR_CACHE_GET_TIMEOUT = float(os.environ.get("SEREPR_CACHE_GET_TIMEOUT", "5"))
SEREPR_CACHE_STORE_TIMEOUT = (1.0, 3.0)



def _quote_if_needed(s: str) -> str:
    """
    如果需要，为字符串添加引号
    
    如果字符串包含空格且未加引号，则添加引号
    
    Args:
        s: 输入的字符串
        
    Returns:
        处理后的字符串
    """
    s = s.strip()
    if not s:
        return s
    if (s.startswith('"') and s.endswith('"')) or (" " not in s):
        return s
    return f'"{s}"'


def _or_group(prefix: str, items: List[str]) -> str:
    """
    将列表项组合为 OR 组格式
    
    Args:
        prefix: 前缀，例如 "site"
        items: 项目列表
        
    Returns:
        OR 组字符串，例如 "(site:example.com OR site:example.org)"
    """
    parts = [f"{prefix}:{i.strip()}" for i in items if i.strip()]
    return f"({' OR '.join(parts)})" if parts else ""


def _or_words(items: List[str]) -> str:
    """
    将单词列表组合为 OR 组格式
    
    Args:
        items: 单词列表
        
    Returns:
        OR 组字符串，例如 "(\"word1\" OR \"word2\")"
    """
    parts = [_quote_if_needed(i) for i in items if i.strip()]
    return f"({' OR '.join(parts)})" if parts else ""


@dataclass
class SearchCondition:
    """
    搜索条件数据类
    
    支持多种搜索条件组合，用于构建精确的搜索查询。
    
    支持字段（都可选）：
      - sites: List[str]            只在这些站点检索（site:）
      - exclude_sites: List[str]    排除站点（-site:）
      - sites_preset: List[str]     预设站点组名，见 PRESETS
      - include_all: List[str]      全部包含（AND，以空格连接）
      - include_any: List[str]      任一包含（OR 组）
      - exact_phrases: List[str]    精确短语（自动加引号）
      - exclude: List[str]          排除词（-term）
      - filetypes: List[str]        (filetype:pdf OR filetype:html …)
      - intitle: List[str]          标题包含（intitle:）
      - inurl: List[str]            URL 包含（inurl:）
      - after: str                  起始日期 YYYY-MM-DD
      - before: str                 截止日期 YYYY-MM-DD
    """
    sites: List[str] = field(default_factory=list)
    exclude_sites: List[str] = field(default_factory=list)
    sites_preset: List[str] = field(default_factory=list)
    
    include_all: List[str] = field(default_factory=list)
    include_any: List[str] = field(default_factory=list)
    exact_phrases: List[str] = field(default_factory=list)
    exclude: List[str] = field(default_factory=list)
    
    filetypes: List[str] = field(default_factory=list)
    intitle: List[str] = field(default_factory=list)
    inurl: List[str] = field(default_factory=list)
    
    after: Optional[str] = None
    before: Optional[str] = None
    
    # 预设权威域名组（可按需扩展）
    PRESETS: ClassVar[Dict[str, List[str]]] = {
        "biomed_authorities": [
            "who.int", "cdc.gov", "nih.gov", "ncbi.nlm.nih.gov",
            "uspreventiveservicestaskforce.org", "cochranelibrary.com",
            "nice.org.uk", "nccn.org", "esmo.org", "bmj.com"
        ],
        "china_authorities": [
            "nhc.gov.cn", "cma.org.cn", "chinacdc.cn"
        ],
        "guidelines_focus": [
            "who.int", "nice.org.uk", "uspreventiveservicestaskforce.org",
            "cochranelibrary.com", "nccn.org", "esmo.org"
        ],
    }
    
    @classmethod
    def from_dict(cls, d: Dict) -> "SearchCondition":
        """
        从字典构造搜索条件
        
        Args:
            d: 包含搜索条件字段的字典
            
        Returns:
            SearchCondition 实例
        """
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
    
    def _merged_sites(self) -> List[str]:
        """
        合并预设站点和自定义站点
        
        Returns:
            合并后的站点列表（已去重）
        """
        preset_sites = []
        for name in self.sites_preset:
            preset_sites += self.PRESETS.get(name, [])
        # 去重并合并
        merged = list(dict.fromkeys([s.strip() for s in (self.sites + preset_sites) if s.strip()]))
        return merged
    
    def compile(self, base_query: str) -> str:
        """
        编译搜索查询字符串
        
        将基础查询和所有条件组合为完整的搜索查询。
        
        Args:
            base_query: 基础查询字符串
            
        Returns:
            编译后的完整搜索查询字符串
        """
        parts: List[str] = []
        
        if base_query and base_query.strip():
            parts.append(base_query.strip())
        
        # 站点包含/排除
        sites = self._merged_sites()
        if sites:
            parts.append(_or_group("site", sites))
        if self.exclude_sites:
            parts += [f"-site:{s.strip()}" for s in self.exclude_sites if s.strip()]
        
        # 关键词 AND/OR/精确
        if self.include_all:
            parts.append(" ".join([_quote_if_needed(w) for w in self.include_all if w.strip()]))
        if self.include_any:
            parts.append(_or_words(self.include_any))
        if self.exact_phrases:
            parts += [_quote_if_needed(p) for p in self.exact_phrases if p.strip()]
        
        # 排除词
        if self.exclude:
            parts += [f"-{_quote_if_needed(w)}" for w in self.exclude if w.strip()]
        
        # 文件类型
        if self.filetypes:
            parts.append(_or_group("filetype", self.filetypes))
        
        # 标题/URL
        if self.intitle:
            parts += [f"intitle:{_quote_if_needed(w)}" for w in self.intitle if w.strip()]
        if self.inurl:
            parts += [f"inurl:{_quote_if_needed(w)}" for w in self.inurl if w.strip()]
        
        # 时间范围
        if self.after:
            parts.append(f"after:{self.after.strip()}")
        if self.before:
            parts.append(f"before:{self.before.strip()}")
        
        final_q = " ".join([p for p in parts if p]).strip()
        # 规范化空白
        return " ".join(final_q.split())
    
    __call__ = compile
    
    def with_updates(self, **kwargs) -> "SearchCondition":
        """
        基于当前条件创建新的条件实例（带更新）
        
        Args:
            **kwargs: 要更新的字段
            
        Returns:
            新的 SearchCondition 实例
        """
        data = {f: getattr(self, f) for f in self.__dataclass_fields__.keys() if f != "PRESETS"}
        data.update(kwargs)
        return SearchCondition(**data)


@dataclass
class SearchResult:
    """
    搜索结果数据类
    
    表示单个搜索结果项。
    """
    title: str
    """搜索结果标题"""
    
    url: str
    """结果链接"""
    
    snippet: str
    """结果摘要"""
    
    date: Optional[str] = None
    """发布日期（如果有）"""
    
    source: Optional[str] = None
    """来源（如果有）"""
    
    index: int = 0
    """结果序号"""


class SerperSearch:
    """
    Serper API 搜索引擎类
    
    使用 Serper API 进行 Google 搜索，获取网络证据。
    
    支持中英文搜索，默认返回 20 条证据。
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        num_results: int = 20,
        retry: int = 5,
        request_delay: float = 0.2,
        cache_enabled: bool = True,
        cache_dir: Optional[str] = None,
        cache_min_query_words: int = 1,
        serepr_cache_url: Optional[str] = DEFAULT_SEREPR_CACHE_URL,
    ) -> None:
        """
        初始化搜索引擎
        
        Args:
            api_key: Serper API 密钥，如果为 None 则从环境变量 SERPER_API_KEY 获取
            num_results: 返回结果数量
            retry: 重试次数，默认 5
            request_delay: 请求延迟（秒），默认 0.2
            cache_enabled: 是否启用查询结果缓存
            cache_dir: 缓存文件目录，为 None 时默认使用 "data/cache"
            cache_min_query_words: 触发缓存的最小分词数，用于控制单词检索是否缓存
            serepr_cache_url: retrieval_cache HTTP service URL (e.g. http://localhost:8765);
                              set to None or empty string to disable
        """
        self.api_key = api_key or os.getenv("SERPER_API_KEY", "").strip()
        self.num_results = num_results
        self.retry = retry
        self.request_delay = request_delay
        self.cache_enabled = cache_enabled
        self.cache_min_query_words = max(1, int(cache_min_query_words)) if cache_min_query_words is not None else 1

        # 初始化 SQLite 缓存，仅在启用缓存时生效
        self.cache_file: str = ""
        self._cache_conn: Optional[sqlite3.Connection] = None
        self._cache_lock = threading.Lock()
        self._write_queue: queue.Queue = queue.Queue()
        self._writer_thread: Optional[threading.Thread] = None
        self._stop_writer = threading.Event()
        
        if self.cache_enabled:
            if cache_dir is None:
                cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
                
            os.makedirs(cache_dir, exist_ok=True)

            # SQLite backend for caching
            self.cache_file = os.path.join(cache_dir, "serper_search_cache.sqlite")
            self._cache_conn = self._init_cache_db(self.cache_file)
            
            # Start background writer thread for async batch writes
            self._writer_thread = threading.Thread(target=self._batch_writer_loop, daemon=True)
            self._writer_thread.start()
            atexit.register(self._flush_cache)

        # External retrieval_cache HTTP service
        self._serepr_cache_url = (serepr_cache_url or "").rstrip("/")
        self._serepr_session = None
        if self._serepr_cache_url:
            try:
                import requests
                self._serepr_session = requests.Session()
                adapter = requests.adapters.HTTPAdapter(
                    pool_connections=8, pool_maxsize=64, max_retries=1,
                )
                self._serepr_session.mount("http://", adapter)
                self._serepr_session.mount("https://", adapter)
                logger.info("[SerperSearch] serepr_cache enabled: %s", self._serepr_cache_url)
            except ImportError:
                logger.warning("[SerperSearch] requests not installed, serepr_cache disabled")
                self._serepr_session = None
        
        if not self.api_key:
            raise RuntimeError(
                "SERPER_API_KEY is required. "
                "Set env SERPER_API_KEY or pass api_key parameter."
            )

    def _init_cache_db(self, db_path: str) -> sqlite3.Connection:
        """
        Initialize SQLite cache database for high-concurrency read/write.

        Args:
            db_path: SQLite database file path

        Returns:
            SQLite connection instance.
        """
        import time
        # Retry logic for network filesystem issues
        max_retries = 3
        for attempt in range(max_retries):
            try:
                conn = sqlite3.connect(db_path, check_same_thread=False, timeout=90.0, isolation_level=None)
                break
            except sqlite3.OperationalError as e:
                if attempt < max_retries - 1:
                    print(f"[SerperSearch] SQLite连接失败 (尝试 {attempt + 1}/{max_retries}): {e}，2秒后重试...")
                    time.sleep(2)
                else:
                    raise
        # WAL mode for better concurrent read/write performance
        conn.execute("PRAGMA journal_mode=WAL;")
        # Increase busy timeout to 30 seconds for high-concurrency
        conn.execute("PRAGMA busy_timeout=30000;")
        # Synchronous mode: NORMAL is a good balance between safety and speed
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        return conn
    
    def _batch_writer_loop(self) -> None:
        """Background thread that batches cache writes for efficiency."""
        import time
        batch: List[tuple] = []
        last_flush = time.time()
        
        while not self._stop_writer.is_set():
            try:
                # Non-blocking get with short timeout
                item = self._write_queue.get(timeout=0.1)
                batch.append(item)
                self._write_queue.task_done()
            except queue.Empty:
                pass
            
            # Flush when batch is large enough or timeout reached
            now = time.time()
            if batch and (len(batch) >= 50 or now - last_flush >= 0.5):
                self._flush_batch(batch)
                batch = []
                last_flush = now
        
        # Final flush on shutdown
        while not self._write_queue.empty():
            try:
                batch.append(self._write_queue.get_nowait())
                self._write_queue.task_done()
            except queue.Empty:
                break
        if batch:
            self._flush_batch(batch)
    
    def _flush_batch(self, batch: List[tuple]) -> None:
        """Write a batch of items to database."""
        if not batch or self._cache_conn is None:
            return
        
        import time
        try:
            with self._cache_lock:
                cursor = self._cache_conn.cursor()
                cursor.executemany(
                    "INSERT OR REPLACE INTO cache (key, value, updated_at) VALUES (?, ?, ?)",
                    [(k, json.dumps(v, ensure_ascii=False), time.time()) for k, v in batch]
                )
        except Exception:
            pass  # Silently ignore errors
    
    def _flush_cache(self) -> None:
        """Flush remaining cache writes on shutdown."""
        self._stop_writer.set()
        if self._writer_thread and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=2.0)
    
    def _contains_chinese(self, text: str) -> bool:
        """
        检查文本是否包含中文字符
        
        Args:
            text: 输入文本
            
        Returns:
            如果包含中文返回 True，否则返回 False
        """
        return any('\u4E00' <= char <= '\u9FFF' for char in text)
    
    def search(self, query: str, condition: Optional[SearchCondition] = None) -> List[SearchResult]:
        """
        执行搜索并返回结构化结果列表
        
        Args:
            query: 搜索查询字符串
            condition: 可选的搜索条件，用于细化搜索
            
        Returns:
            搜索结果列表，每个元素是一个 SearchResult 对象
            如果搜索失败则返回空列表
        """
        # 如果有条件，编译查询
        if condition is not None:
            query = condition.compile(query)
        
        # 根据语言选择参数
        if self._contains_chinese(query):
            num = self.num_results  
            location = "China"
            gl = "cn"
            hl = "zh-cn"
        else:
            num = self.num_results
            location = "United States"
            gl = "us"
            hl = "en"

        # 规范化查询并计算词数（用于决定是否缓存单词检索）
        normalized_query = query.strip() if query else ""
        word_count = len(normalized_query.split()) if normalized_query else 0
        cache_key = normalized_query

        # 默认
        use_cache = self.cache_enabled and word_count >= self.cache_min_query_words

        results: Optional[Dict[str, Any]] = None

        # Layer 1: local SQLite cache
        if use_cache:
            cached = self._get_from_cache(cache_key)
            if cached is not None:
                results = cached

        # Layer 2: external retrieval_cache service (serepr_cache)
        if results is None:
            serepr_hit = self._get_from_serepr_cache(normalized_query)
            if serepr_hit:
                return serepr_hit

        # Layer 3: Serper API
        if results is None:
            results = self._perform_serper_request(
                query=normalized_query,
                num=num,
                location=location,
                gl=gl,
                hl=hl,
            )
            if results is None:
                return []

            if use_cache:
                self._update_cache(cache_key, results)
            # Also store to serepr_cache for future reuse
            self._store_to_serepr_cache(normalized_query, results)

        # Parse Serper JSON response
        try:
            if "organic" not in results:
                return []
            
            search_results: List[SearchResult] = []
            for idx, page in enumerate(results.get("organic", [])[:num], start=1):
                search_results.append(SearchResult(
                    title=page.get("title", ""),
                    url=page.get("link", ""),
                    snippet=page.get("snippet", ""),
                    date=page.get("date"),
                    source=page.get("source"),
                    index=idx
                ))
            
            return search_results
        except Exception as e:
            print(f"Parse results error: {e}")
            return []
    
    def submodular(self, query: List[str], results: List[SearchResult], subcount: int = 5) -> (List[int], List[Dict[str, Any]]):
        """
        get submodular evidences for the results

        Args:
            results: List[SearchResult]
            subcount: int

        Returns:
            List[SearchResult]
        """ 
        if not isinstance(query, list) and isinstance(query, str):
            query =[query]

        evidences = []
        for result in results:
            evidences.append(f"Title: {result.title} \n Snippet: {result.snippet}")

        # 使用子模选择，获得重要证据的 idx
        selected_idx, selected_evi = select_evidences_for_claims(
            claims=query,
            evidences=evidences,
            k=subcount,
            vllm_base_url="http://localhost:8016/v1",
        )

        # 构造返回：完整版的 dict 列表，每个元素标记是否为筛选（submodular）evidence
        evidence_list = []
        selected_idx_set = set(selected_idx)
        for idx, result in enumerate(results):
            evidence_list.append({
                "index": result.index,
                "title": result.title,
                "url": result.url,
                "snippet": result.snippet,
                "date": result.date or "",
                "source": result.source or "",
                "is_selected": idx in selected_idx_set
            })

        return selected_evi, evidence_list



    def search_for_evidence_submodular(self, query: str, condition: Optional[SearchCondition] = None, subcount: int = 5):
        """
        search for evidence using submodular optimization

        Args:
            query: List[str]
            condition: Optional[SearchCondition]
            subcount: int
        """

        results = self.search(query, condition)
        
        selected_evi, evidence_list = self.submodular(query, results, subcount)

        return selected_evi, evidence_list




    def search_for_evidence(self, claim: str, condition: Optional[SearchCondition] = None, return_fromat: str = "str"):
        """
        为声明搜索证据（返回字典格式）

        Args:
            claim: 要验证的声明
            condition: 可选的搜索条件
            return_fromat: 必须为 "str" 或 "list"
            submodular: 子模块数量，默认0，表示不使用子模块
        Returns:
            证据列表，每个元素是包含证据信息的字典：
            {
                "index": int,      # 序号
                "title": str,      # 标题
                "url": str,        # 链接
                "snippet": str,    # 摘要
                "date": str,       # 日期（可选）
                "source": str      # 来源（可选）
            }
        """
        if return_fromat not in ("str", "list"):
            raise ValueError("return_fromat must be either 'str' or 'list'")

        results = self.search(claim, condition)

        evidence_list = []
        for result in results:
            evidence_list.append({
                "index": result.index,
                "title": result.title,
                "url": result.url,
                "snippet": result.snippet,
                "date": result.date or "",
                "source": result.source or ""
            })
        evidence_strs = []
        for result in results:
            s = (
                f"Title: {result.title}\n"
                f"Date published: {result.date or 'No record'}\n"
                f"Snippet:\n{result.snippet}\n"
            )
            evidence_strs.append(s)

        if return_fromat == "list":
            return evidence_list
        elif return_fromat == "str":
            return "\n".join(evidence_strs), evidence_list

    def _perform_serper_request(
        self,
        query: str,
        num: int,
        location: str,
        gl: str,
        hl: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Perform a single Serper API request and return parsed JSON data.

        Args:
            query: 查询字符串
            num: 返回条数
            location: 搜索地域
            gl: 地理位置代码
            hl: 语言代码

        Returns:
            返回解析后的 JSON 字典，失败时返回 None。
        """
        payload = json.dumps({
            "q": query,
            "num": num,
            "location": location,
            "gl": gl,
            "hl": hl,
            "page": 1
        })
        headers = {
            'X-API-KEY': self.api_key,
            'Content-Type': 'application/json'
        }

        for attempt in range(self.retry):
            conn = None
            try:
                # Create new connection for each attempt to avoid stale connection issues
                conn = http.client.HTTPSConnection("google.serper.dev", timeout=15.0)
                conn.request("POST", "/search", payload, headers)
                res = conn.getresponse()

                if res.status == 200:
                    data = res.read()
                    try:
                        return json.loads(data.decode("utf-8"))
                    except Exception as e:
                        print(f"Parse response JSON error: {e}")
                        return None
                elif attempt < self.retry - 1:
                    import time
                    time.sleep(self.request_delay * (attempt + 1))
                    continue
                else:
                    return None
            except Exception as e:
                if attempt < self.retry - 1:
                    import time
                    time.sleep(self.request_delay * (attempt + 1))
                    continue
                else:
                    print(f"Search error: {e}")
                    return None
            finally:
                # Always close connection to prevent resource leaks
                if conn:
                    try:
                        conn.close()
                    except Exception:
                        pass
        return None

    # ---- serepr_cache (external retrieval_cache) read-through ----

    _ENTRY_RE = re.compile(
        r"(\d+)\.\s*\[([^\]]*)\]\(([^)]*)\)"   # idx, title, url
    )

    @staticmethod
    def _parse_serepr_content(content: str, max_results: int = 20) -> List["SearchResult"]:
        """Parse the formatted content string from retrieval_cache back to SearchResult list.

        Expected per-entry format (Date/Source lines are optional):
            N. [Title](URL)
            Date published: ...
            Source: ...

            snippet text
        """
        if not content or "found 0 results" in content:
            return []

        blocks = re.split(r"\n(?=\d+\.\s*\[)", content)
        results: List["SearchResult"] = []
        for block in blocks:
            m = SerperSearch._ENTRY_RE.search(block)
            if not m:
                continue
            idx = int(m.group(1))
            title = m.group(2).strip()
            url = m.group(3).strip()
            rest = block[m.end():]

            date_val: Optional[str] = None
            source_val: Optional[str] = None
            dm = re.search(r"Date published:\s*(.+)", rest)
            if dm:
                date_val = dm.group(1).strip()
            sm = re.search(r"Source:\s*(.+)", rest)
            if sm:
                source_val = sm.group(1).strip()

            # Snippet: everything after the metadata lines, stripped
            snippet_lines = []
            past_meta = False
            for line in rest.split("\n"):
                stripped = line.strip()
                if not past_meta:
                    if stripped.startswith("Date published:") or stripped.startswith("Source:") or not stripped:
                        continue
                    past_meta = True
                snippet_lines.append(stripped)
            snippet = "\n".join(snippet_lines).strip()

            results.append(SearchResult(
                title=title, url=url, snippet=snippet,
                date=date_val, source=source_val, index=idx,
            ))
            if len(results) >= max_results:
                break
        return results

    def _get_from_serepr_cache(self, query: str) -> Optional[List["SearchResult"]]:
        """HTTP GET from the retrieval_cache service (/serper/get)."""
        if not self._serepr_session or not self._serepr_cache_url:
            return None
        try:
            resp = self._serepr_session.post(
                f"{self._serepr_cache_url}/serper/get",
                json={"query": query},
                timeout=SEREPR_CACHE_GET_TIMEOUT,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            content = data.get("content") if isinstance(data, dict) else None
            if not content or "found 0 results" in content:
                return None
            parsed = self._parse_serepr_content(content, max_results=self.num_results)
            if parsed:
                logger.info("[SerperSearch] serepr_cache hit for query: %s", query[:80])
            return parsed if parsed else None
        except Exception as exc:
            logger.debug("[SerperSearch] serepr_cache GET error: %s", exc)
            return None

    @staticmethod
    def _serper_results_to_content(query: str, results: Dict[str, Any]) -> str:
        """Convert raw Serper JSON to the formatted content string used in serper.db."""
        if "organic" not in results or not results["organic"]:
            return f"A Google search for '{query}' found 0 results:\n\n## Web Results\n"
        snippets = []
        for idx, page in enumerate(results["organic"], 1):
            date_part = "\nDate published: " + page["date"] if page.get("date") else ""
            source_part = "\nSource: " + page["source"] if page.get("source") else ""
            snippet_part = "\n" + page.get("snippet", "")
            line = (
                f"{idx}. [{page.get('title', '')}]({page.get('link', '')})"
                f"{date_part}{source_part}\n{snippet_part}"
            ).strip()
            line = line.replace("Your browser can't play this video.", "")
            snippets.append(line)
        return (
            f"A Google search for '{query}' found {len(snippets)} results:\n\n"
            "## Web Results\n" + "\n\n".join(snippets)
        )

    def _store_to_serepr_cache(self, query: str, result: Dict[str, Any]) -> None:
        """Fire-and-forget store to retrieval_cache service (/serper/store),
        using the {"content": "..."} format consistent with existing serper.db entries."""
        if not self._serepr_session or not self._serepr_cache_url:
            return
        content = self._serper_results_to_content(query.strip(), result)
        if "found 0 results" in content:
            return
        payload = {"query": query.strip(), "result": {"content": content}}
        def _do_store():
            try:
                self._serepr_session.post(
                    f"{self._serepr_cache_url}/serper/store",
                    json=payload,
                    timeout=SEREPR_CACHE_STORE_TIMEOUT,
                )
            except Exception as exc:
                logger.debug("[SerperSearch] serepr_cache STORE error: %s", exc)
        threading.Thread(target=_do_store, daemon=True).start()

    def _get_from_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """
        Get cached search results JSON by cache key.

        Args:
            cache_key: 归一化后的查询字符串，用作缓存键

        Returns:
            命中时返回 JSON 字典，否则返回 None。
        """
        if not self.cache_enabled or self._cache_conn is None:
            return None

        try:
            cursor = self._cache_conn.cursor()
            cursor.execute("SELECT value FROM cache WHERE key = ?", (cache_key,))
            row = cursor.fetchone()
            if not row:
                return None
            # print('Get results from cache')
            return json.loads(row[0])
        except Exception as e:
            print(f"Cache read error: {e}")
            return None

    def _update_cache(self, cache_key: str, value: Dict[str, Any]) -> None:
        """
        Queue cache update for async batch write. Non-blocking.

        Args:
            cache_key: 归一化后的查询字符串
            value: 对应的 JSON 响应
        """
        if not self.cache_enabled or self._cache_conn is None:
            return
        
        try:
            # Non-blocking queue put - main thread never waits
            self._write_queue.put_nowait((cache_key, value))
        except queue.Full:
            pass  # Drop if queue full (unlikely with unbounded queue)

       


if __name__ == "__main__":
    searcher = SerperSearch(api_key=os.environ.get("SERPER_API_KEY", ""), num_results=10)
    
    search_condition = SearchCondition(
        # sites=["*ncbi.nlm.nih.gov*"],
        # sites = [
        #     "who.int", "cdc.gov", "nih.gov", "ncbi.nlm.nih.gov",
        #     "uspreventiveservicestaskforce.org", "cochranelibrary.com",
        #     "nice.org.uk", "nccn.org", "esmo.org", "bmj.com"
        # ],
        # before="2023-05-24"
    )
    # query = 'Studies suggest that the analgesic function of Meningeal regulatory T cells depends on estrogen and progesterone; blocking estrogen receptors or a simultaneous deficiency of both hormones is associated with the loss of analgesic effects of Meningeal regulatory T cells, which may explain the increased pain in postmenopausal women.'
    # query = 'Enhancing or utilizing CD8+ T cells is associated with inhibiting excessive microglial activation and may help delay the progression of tau protein-related diseases.'
    # query = '"mTreg cells" AND (estrogen OR progesterone) AND (analgesic OR pain relief)'
    # query = 'CD74 AND stromal cells AND objective response rate AND progression-free survival'
    # query = 'The stromal cell fraction of CD74, SPS=18%, can distinguish between objective response rate and progression-free survival (PFS).'

    query = 'Pirates of the Caribbean: On Stranger Tides was filmed in Hawaii, Puerto Rico, and London.'
    query = 'Reshoots and rewrites were conducted during the production of Pirates of the Caribbean: On Stranger Tides, contributing to its high budget.'
    # query = 'The reasons for Pirates of the Caribbean: On Stranger Tides high budget include the salaries of the cast and crew, the extensive use of visual effects, the filming locations in Hawaii, Puerto Rico, and London, and the reshoots and rewrites that were done during production.'
    # query = 'Meningeal regulatory T cells inhibit nociception in female mice'
    # query = "According to National Geographic[^2^], some of the top 20 scientific discoveries of the decade include:\n\n- Detecting the first gravitational waves in 2015, which confirmed Einstein's theory of general relativity and opened a new window into the universe."
    # evidence = searcher.search_for_evidence(query, 
    #                                         return_fromat="str",
    #                                         condition=search_condition)
    # print(evidence)


    test_pairs = [
                    {"sentence":"Classical computing benefits from decades of advancements in hardware (silicon chips) and software (TensorFlow, PyTorch).","element_pairs":[["hardware","silicon chips"],["Classical computing","decades of advancements"],["software","TensorFlow"],["software","PyTorch"]],"entities_by_freq":["software","hardware","silicon chips","Classical computing","decades of advancements","TensorFlow","PyTorch"]},
                    {"sentence":"Ming Zhou is affiliated with Microsoft Research Asia (MSRA) in Beijing and served as the Sponsorship Chair for EMNLP 2019 (Conference on Empirical Methods in Natural Language Processing).","element_pairs":[["Ming Zhou","Microsoft Research Asia (MSRA)"],["Ming Zhou","Sponsorship Chair"],["Sponsorship Chair","EMNLP 2019"],["Ming Zhou","Beijing"],["EMNLP 2019","Conference on Empirical Methods in Natural Language Processing"]],"entities_by_freq":["Ming Zhou","Sponsorship Chair","EMNLP 2019","Microsoft Research Asia (MSRA)","Beijing","Conference on Empirical Methods in Natural Language Processing"]},
                    {"sentence":"Blockchain networks like Bitcoin process fewer transactions per second than traditional systems.","element_pairs":[["Blockchain networks","traditional systems"],["Blockchain networks","Bitcoin"],["transactions","traditional systems"]],"entities_by_freq":["Blockchain networks","traditional systems","Bitcoin","transactions"]},
                    {"sentence":"Their breakthrough came in the form of two foundational protocols: TCP (Transmission Control Protocol) and IP (Internet Protocol), collectively known as TCP/IP.","element_pairs":[["breakthrough","two foundational protocols"],["two foundational protocols","TCP (Transmission Control Protocol)"],["two foundational protocols","IP (Internet Protocol)"],["TCP (Transmission Control Protocol)","TCP/IP"],["IP (Internet Protocol)","TCP/IP"]],"entities_by_freq":["two foundational protocols","TCP (Transmission Control Protocol)","IP (Internet Protocol)","TCP/IP","breakthrough"]},
                    {"sentence":"Hate crimes in the U.S. rose 1,600% in 2001.","element_pairs":[["Hate crimes","1,600%"],["Hate crimes","U.S."],["Hate crimes","2001"]],"entities_by_freq":["Hate crimes","1,600%","U.S.","2001"]},
                    {"sentence":"Matter of A-B- (2018): Under Attorney General Jeff Sessions, the U.S. restricted asylum for victims of gang violence or domestic violence.","element_pairs":[["U.S.","asylum"],["Attorney General Jeff Sessions","U.S."],["victims","gang violence"],["victims","domestic violence"]],"entities_by_freq":["U.S.","victims","asylum","Attorney General Jeff Sessions","gang violence","domestic violence"]},
                    {"sentence":"The chassis should enable rapid directional changes, using reinforced but lightweight composites to withstand impacts.","element_pairs":[["chassis","rapid directional changes"],["chassis","reinforced but lightweight composites"],["reinforced but lightweight composites","impacts"]],"entities_by_freq":["chassis","reinforced but lightweight composites","rapid directional changes","impacts"]},
                    {"sentence":"Computational fluid dynamics (CFD) simulations optimize airflow around the robot.","element_pairs":[["Computational fluid dynamics (CFD) simulations","airflow"],["CFD simulations","robot"]],"entities_by_freq":["Computational fluid dynamics (CFD) simulations","airflow","CFD simulations","robot"]},
                    {"sentence":"Dominic King was born in Liverpool, and Dominic King deep-rooted connection to the region has shaped Dominic King career, focusing on clubs such as Everton FC and Liverpool FC.","element_pairs":[["Dominic King","Liverpool"],["connection","career"],["career","clubs"],["clubs","Everton FC"],["clubs","Liverpool FC"]],"entities_by_freq":["clubs","career","Dominic King","Liverpool","connection","Everton FC","Liverpool FC"]},
                    {"sentence":"Vincenzo Tusa was born in Palermo and dedicated Vincenzo Tusa's career to uncovering and safeguarding the island's rich archaeological legacy, particularly focusing on Greek and Phoenician civilizations.","element_pairs":[["Vincenzo Tusa","Palermo"],["Vincenzo Tusa","island's archaeological legacy"],["island's archaeological legacy","Greek civilizations"],["island's archaeological legacy","Phoenician civilizations"]],"entities_by_freq":["island's archaeological legacy","Vincenzo Tusa","Palermo","Greek civilizations","Phoenician civilizations"]}
]


    for pair in test_pairs:
        sentence = pair["sentence"]
        element_pairs = pair["element_pairs"]
        
        from collections import Counter
        entities = [e for pair in element_pairs for e in pair]
        ent_counter = Counter(entities)
        # 过滤出现次数大于1的关键词，最多取3个
        filtered_entities = [ent for ent, cnt in ent_counter.most_common() if cnt > 1]
        if len(filtered_entities) > 1:
            top_entities = filtered_entities[:3]
            query = ' AND '.join(top_entities)
        else:
            query = ''
        query = query + ' ' + sentence



        # print(f"Sentence: {sentence}")
        # print(f"Element pairs: {element_pairs}")
        # print(f"Query: {query}")


        
        evidence_2, _ = searcher.search_for_evidence(query, 
                                                return_fromat="str",
                                                condition=search_condition)
        
        print(f"Sentence: {sentence}")
        print(f"Query: {query}")
        print(f"Evidence: {evidence_2}")
        print('=' * 100)


    # test_query_item = []
    # for query in test_queries:
    #     evidence_2, _ = searcher.search_for_evidence(query, 
    #                                             return_fromat="str",
    #                                    )
        
    #     print(f"Query: {query}")
    #     print(f"Evidence: {evidence_2}")
    #     print('=' * 100)