#!/usr/bin/env python3
"""
OCR + RAG document Q&A demo (new personal project, Dec 2026).

Pipeline:
  1. OCR / text extraction  -- image -> text with Tesseract (pytesseract) when
     available; plain-text files are read directly so the demo runs anywhere
     with zero installs and no API key.
  2. Chunking               -- split text into overlapping chunks.
  3. Embeddings             -- TF-IDF vectors built in pure Python
     (a small, explainable stand-in for neural embeddings; see WALKTHROUGH.md
     for how this swaps to sentence-transformers / Hugging Face).
  4. Retrieval              -- cosine similarity, top-k chunks.
  5. Answer generation      -- extractive answer built ONLY from the retrieved
     chunks, with citations like [1], [2]. No retrieved evidence = the demo
     says it does not know instead of inventing an answer. This is the
     "grounded or not" check: an LLM can be plugged in at this step, but it
     must answer from the same retrieved passages.

No secrets, no API keys, no private documents. Sample data is fictional.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "when", "where",
    "who", "how", "why", "of", "to", "in", "on", "for", "and", "or", "at",
    "by", "with", "from", "does", "do", "did", "can", "i", "you", "it",
    "this", "that", "be", "as", "if", "so", "than", "then", "there",
}


# ---------------------------------------------------------------- OCR step
def extract_text(path: Path) -> str:
    """Image -> OCR text; .txt/.md -> read directly."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}:
        try:
            import pytesseract  # optional dependency
            from PIL import Image
        except ImportError as exc:
            raise SystemExit(
                "OCR of images needs pytesseract + Pillow and the Tesseract "
                "binary:  pip install pytesseract Pillow  (and install "
                "tesseract-ocr for your OS). The bundled .txt sample runs "
                "without them."
            ) from exc
        return pytesseract.image_to_string(Image.open(path))
    raise SystemExit(f"Unsupported file type: {suffix} (use .txt, .md, or an image)")


# --------------------------------------------------------------- chunking
def chunk_text(text: str, chunk_words: int = 60, overlap_words: int = 15) -> list[str]:
    """Split on paragraph boundaries first, then window long paragraphs."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        words = para.split()
        if len(words) <= chunk_words:
            chunks.append(para)
            continue
        step = max(1, chunk_words - overlap_words)
        for start in range(0, len(words), step):
            chunks.append(" ".join(words[start:start + chunk_words]))
            if start + chunk_words >= len(words):
                break
    return chunks


# ------------------------------------------------- TF-IDF "embeddings"
def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS and len(t) > 1]


class TfidfIndex:
    """Tiny pure-Python TF-IDF index: embed chunks once, query by cosine."""

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.doc_tokens = [tokenize(c) for c in chunks]
        n = len(chunks)
        df = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vectors = [self._embed(tokens) for tokens in self.doc_tokens]

    def _embed(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {t: (c / len(tokens)) * self.idf.get(t, 1.0)
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[int, float]]:
        qvec = self._embed(tokenize(query))
        if not qvec:
            return []
        scored = []
        for i, dvec in enumerate(self.vectors):
            score = sum(qvec[t] * dvec.get(t, 0.0) for t in qvec)
            if score > 0:
                scored.append((i, round(score, 4)))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]


# ------------------------------------------------------- answer generation
def answer_question(index: TfidfIndex, question: str, top_k: int = 3) -> dict:
    hits = index.search(question, top_k=top_k)
    if not hits:
        return {
            "question": question,
            "answer": "I don't know — no passage in the document matches "
                      "this question, so I won't guess.",
            "sources": [],
        }
    sources = [
        {"citation": f"[{rank}]", "chunk_index": i, "score": score,
         "text": index.chunks[i]}
        for rank, (i, score) in enumerate(hits, start=1)
    ]
    # Extractive answer: the single most relevant sentence(s), cited.
    # (Swap this step for an LLM prompt that must cite [1]/[2]/[3] — the
    # retrieval and grounding contract stays exactly the same.)
    best = sources[0]
    sentences = re.split(r"(?<=[.!?])\s+", best["text"].replace("\n", " "))
    q_terms = set(tokenize(question))
    ranked = sorted(
        sentences,
        key=lambda s: len(q_terms & set(tokenize(s))),
        reverse=True,
    )
    picked = [s.strip() for s in ranked if len(s.split()) >= 4][:2]
    answer = " ".join(picked) + f" {best['citation']}"
    return {"question": question, "answer": answer, "sources": sources}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OCR + RAG document Q&A demo")
    parser.add_argument("--doc", default="sample/sample_document.txt",
                        help="Document: .txt/.md, or an image for OCR")
    parser.add_argument("--question", required=True, help="Question to ask")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)

    text = extract_text(Path(args.doc))
    chunks = chunk_text(text)
    if not chunks:
        print("No text could be extracted from the document.", file=sys.stderr)
        return 1
    result = answer_question(TfidfIndex(chunks), args.question, args.top_k)

    print(f"Q: {result['question']}")
    print(f"A: {result['answer']}")
    if result["sources"]:
        print("\nRetrieved passages:")
        for src in result["sources"]:
            print(f"  {src['citation']} (chunk {src['chunk_index']}, "
                  f"score {src['score']}): {src['text'][:220]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
