# ingest.py
# RAG용 PDF 문서를 읽어 BGE-M3 임베딩 인덱스를 생성·저장하는 스크립트
#
# 사용법:
#   python ingest.py               # data/pdf/*.pdf 전체 처리
#   python ingest.py --limit 1     # 시험 삼아 1개만

import argparse
import base64
import io
import time
from pathlib import Path
from typing import List

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from FlagEmbedding import BGEM3FlagModel
from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document
from openai import OpenAI

from config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DEVICE, EMBEDDING_MODEL,
    MIN_EXTRACTABLE_TEXT_LENGTH, MIN_IMAGE_AREA_RATIO,
    OPENAI_API_KEY, OPENAI_BASE_URL, OUTPUT_DIR, PDF_DIR,
    PDF_IMAGE_DPI, PERSIST_EVERY_N_PAGES, VISION_MODEL,
)

# ── BGE-M3 임베딩 ────────────────────────────────────────────────────────────
_flag_model = BGEM3FlagModel(EMBEDDING_MODEL, use_fp16=True, device=DEVICE)
_tokenizer  = _flag_model.tokenizer


class BGEM3Embedding(BaseEmbedding):
    def _embed(self, texts: List[str]) -> List[List[float]]:
        out = _flag_model.encode(texts, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        return out["dense_vecs"].tolist()

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed([query])[0]

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)


def encode_tokens(text: str) -> List[int]:
    return _tokenizer.encode(text, add_special_tokens=False)


Settings.embed_model = BGEM3Embedding()

# ── OpenAI 비전 클라이언트 ─────────────────────────────────────────────────────
_ocr_client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, timeout=120.0, max_retries=5)

PAGE_PROMPT = """다음은 SSD 제조사 기술 문서 페이지 이미지입니다.
내용을 읽는 순서대로 전사하되, 표는 마크다운 표 형식으로, 그림/차트는 [그림: 핵심 내용 요약] 형태로 기술하세요.
페이지 번호·머리글·바닥글 등 장식 요소는 생략하세요. 다른 설명 없이 변환된 텍스트만 출력하세요."""


def _render_page(page) -> bytes:
    scale = PDF_IMAGE_DPI / 72
    bitmap = page.render(scale=scale)
    pil_image = bitmap.to_pil()
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()


def _call_vision(prompt: str, image_bytes: bytes) -> str:
    b64 = base64.b64encode(image_bytes).decode()
    resp = _ocr_client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
    )
    return resp.choices[0].message.content.strip()


def _page_to_text(doc: pdfium.PdfDocument, page_idx: int) -> str:
    page = doc[page_idx]
    textpage = page.get_textpage()
    text = textpage.get_text_range().strip()
    textpage.close()

    if len(text) >= MIN_EXTRACTABLE_TEXT_LENGTH:
        page_w, page_h = page.get_size()
        page_area = page_w * page_h
        has_img = False
        if page_area > 0:
            for obj in page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_IMAGE,)):
                x0, y0, x1, y1 = obj.get_bounds()
                if max(x1 - x0, 0) * max(y1 - y0, 0) / page_area >= MIN_IMAGE_AREA_RATIO:
                    has_img = True
                    break
        if has_img:
            img_bytes = _render_page(page)
            desc = _call_vision(
                "이 페이지의 차트/그림/도표만 [그림: 핵심 내용 요약] 형태로 설명하세요. 본문은 무시하세요.",
                img_bytes,
            )
            text = text + "\n" + desc
        page.close()
        return text

    img_bytes = _render_page(page)
    page.close()
    return _call_vision(PAGE_PROMPT, img_bytes)


def _load_or_create_index(out_dir: Path) -> VectorStoreIndex:
    if (out_dir / "docstore.json").exists():
        sc = StorageContext.from_defaults(persist_dir=str(out_dir))
        return load_index_from_storage(sc)
    sc = StorageContext.from_defaults()
    return VectorStoreIndex([], storage_context=sc)


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF → BGE-M3 임베딩 인덱스 생성")
    parser.add_argument("--limit", type=int, default=None, help="처리할 PDF 개수 제한")
    args = parser.parse_args()

    pdf_dir = Path(PDF_DIR)
    pdf_files = sorted(pdf_dir.rglob("*.pdf"))
    if args.limit:
        pdf_files = pdf_files[: args.limit]
    if not pdf_files:
        print(f"'{pdf_dir}'에서 PDF를 찾지 못했습니다.")
        return

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, tokenizer=encode_tokens)
    index = _load_or_create_index(out_dir)

    total = 0
    for pdf_path in pdf_files:
        print(f"\n[처리 중] {pdf_path.name}")
        doc_pdfium = pdfium.PdfDocument(pdf_path)
        n_pages = len(doc_pdfium)
        for page_idx in range(n_pages):
            t0 = time.time()
            text = _page_to_text(doc_pdfium, page_idx)
            if not text.strip():
                continue
            document = Document(
                text=text,
                metadata={"source": pdf_path.name, "page": page_idx + 1},
            )
            nodes = splitter.get_nodes_from_documents([document])
            index.insert_nodes(nodes)
            if (page_idx + 1) % PERSIST_EVERY_N_PAGES == 0:
                index.storage_context.persist(persist_dir=str(out_dir))
            total += 1
            print(f"  p.{page_idx+1}/{n_pages} — {time.time()-t0:.1f}s, {len(nodes)}노드")
        doc_pdfium.close()
        index.storage_context.persist(persist_dir=str(out_dir))

    print(f"\n[완료] 총 {total}페이지 처리 → {out_dir}")


if __name__ == "__main__":
    main()
