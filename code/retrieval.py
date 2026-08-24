# retrieval.py
# 하이브리드 검색: BGE-M3(벡터) + BM25(키워드) → RRF 융합 → Cross-encoder 리랭킹
# RAGSeeker SubAgent가 호출하는 핵심 검색 함수를 제공한다.

from pathlib import Path
from typing import List

from FlagEmbedding import BGEM3FlagModel, FlagReranker
from kiwipiepy import Kiwi
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle
from rank_bm25 import BM25Okapi

from config import CANDIDATE_TOP_K, DEVICE, EMBEDDING_MODEL, OUTPUT_DIR, RERANK_MODEL, RERANK_TOP_K

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ── 싱글톤 모델 ────────────────────────────────────────────────────────────────
_flag_model         = None
_reranker_tokenizer = None
_reranker_model     = None
_kiwi               = None


def _get_flag_model() -> BGEM3FlagModel:
    global _flag_model
    if _flag_model is None:
        _flag_model = BGEM3FlagModel(EMBEDDING_MODEL, use_fp16=True, device=DEVICE)
    return _flag_model


def _compute_rerank_scores(pairs: List[List[str]]) -> List[float]:
    global _reranker_tokenizer, _reranker_model
    if _reranker_model is None:
        _reranker_tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
        _reranker_model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL)
        _reranker_model.to(DEVICE)
        _reranker_model.eval()
    
    with torch.no_grad():
        inputs = _reranker_tokenizer(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        logits = _reranker_model(**inputs, return_dict=True).logits.view(-1,).float()
        scores = torch.sigmoid(logits).cpu().tolist()
    return scores if isinstance(scores, list) else [scores]


def _get_kiwi() -> Kiwi:
    global _kiwi
    if _kiwi is None:
        _kiwi = Kiwi()
    return _kiwi


# ── LlamaIndex 임베딩 어댑터 ───────────────────────────────────────────────────
class _BGEM3Embedding(BaseEmbedding):
    def _embed(self, texts):
        m = _get_flag_model()
        out = m.encode(texts, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        return out["dense_vecs"].tolist()

    def _get_query_embedding(self, query):       return self._embed([query])[0]
    def _get_text_embedding(self, text):         return self._embed([text])[0]
    def _get_text_embeddings(self, texts):       return self._embed(texts)
    async def _aget_query_embedding(self, query): return self._get_query_embedding(query)
    async def _aget_text_embedding(self, text):   return self._get_text_embedding(text)


from llama_index.core.llms import MockLLM

Settings.embed_model = _BGEM3Embedding()
Settings.llm = MockLLM()


# ── 한국어 BM25 리트리버 ────────────────────────────────────────────────────────
class _KiwiBM25Retriever(BaseRetriever):
    def __init__(self, nodes: List[BaseNode], similarity_top_k: int = CANDIDATE_TOP_K):
        self._nodes = nodes
        self._similarity_top_k = similarity_top_k
        kiwi = _get_kiwi()
        corpus = [[t.form for t in kiwi.tokenize(n.get_content())] for n in nodes]
        self._bm25 = BM25Okapi(corpus)
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        q_tokens = [t.form for t in _get_kiwi().tokenize(query_bundle.query_str)]
        scores   = self._bm25.get_scores(q_tokens)
        ranked   = sorted(zip(scores, self._nodes), key=lambda x: x[0], reverse=True)
        return [
            NodeWithScore(node=n, score=float(s))
            for s, n in ranked[: self._similarity_top_k]
        ]


# ── 인덱스 싱글톤 ──────────────────────────────────────────────────────────────
_index     = None
_retriever = None


def _ensure_index() -> None:
    if not (Path(OUTPUT_DIR) / "docstore.json").exists():
        raise RuntimeError(
            f"'{OUTPUT_DIR}'에 임베딩 인덱스가 없습니다.\n"
            "먼저 `python ingest.py`를 실행해 PDF 임베딩 인덱스를 생성하세요."
        )


def _get_retriever() -> QueryFusionRetriever:
    global _index, _retriever
    if _retriever is not None:
        return _retriever
    _ensure_index()
    sc     = StorageContext.from_defaults(persist_dir=str(OUTPUT_DIR))
    _index = load_index_from_storage(sc)
    nodes  = list(_index.docstore.docs.values())
    vec_ret  = _index.as_retriever(similarity_top_k=CANDIDATE_TOP_K)
    bm25_ret = _KiwiBM25Retriever(nodes=nodes, similarity_top_k=CANDIDATE_TOP_K)
    _retriever = QueryFusionRetriever(
        retrievers=[vec_ret, bm25_ret],
        similarity_top_k=CANDIDATE_TOP_K,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )
    return _retriever


def hybrid_search(query: str, top_k: int = RERANK_TOP_K) -> List[dict]:
    """하이브리드 검색 + cross-encoder 리랭킹 결과를 dict 리스트로 반환한다.

    Returns:
        [{"text": str, "source": str, "page": int|str, "score": float}, ...]
    """
    retriever  = _get_retriever()
    candidates = retriever.retrieve(query)
    if not candidates:
        return []

    pairs  = [[query, c.node.get_content()] for c in candidates]
    scores = _compute_rerank_scores(pairs)

    for c, s in zip(candidates, scores):
        c.score = float(s)
    candidates.sort(key=lambda c: c.score, reverse=True)

    return [
        {
            "text":   c.node.get_content(),
            "source": c.node.metadata.get("source", "unknown"),
            "page":   c.node.metadata.get("page", "?"),
            "score":  c.score,
        }
        for c in candidates[:top_k]
    ]
