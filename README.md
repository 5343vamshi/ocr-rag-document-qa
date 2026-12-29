# OCR + RAG Document Q&A Demo

A small, honest, runnable demo of document question-answering:
**OCR → chunking → embeddings → retrieval → grounded answer with citations.**

> Built as a new personal project (December 2026) to demonstrate the RAG
> pipeline end to end. It is not past employment or client work. The sample
> document is fictional and contains no private data. No API keys or secrets
> are needed — or included.

## Run it (zero installs)

```bash
python3 ocr_rag.py --doc sample/sample_document.txt \
  --question "Within how many days can I request a refund?"
```

Output:

```
Q: Within how many days can I request a refund?
A: Customers may request a full refund within 30 days of purchase. [1]

Retrieved passages:
  [1] (chunk 1, score ...): Refund policy. Customers may request ...
```

Try more:

```bash
python3 ocr_rag.py --question "How long is the warranty on electronic products?"
python3 ocr_rag.py --question "What are the support hours?"
python3 ocr_rag.py --question "What is the CEO's home address?"   # -> "I don't know"
```

That last one matters: when nothing relevant is retrieved, the demo says it
doesn't know instead of inventing an answer.

## Run the tests

```bash
python3 -m unittest test_demo -v
```

## OCR an image instead of text

`sample/sample_document.png` is the same policy as an image. OCR uses
Tesseract via `pytesseract`:

```bash
pip install pytesseract Pillow   # plus the tesseract-ocr binary for your OS
python3 ocr_rag.py --doc sample/sample_document.png \
  --question "Within how many days can I request a refund?"
```

## How it works

| Step | This demo | Production swap |
|---|---|---|
| OCR | Tesseract (`pytesseract`) for images; direct read for text | PaddleOCR / cloud OCR for scanned PDFs, tables, handwriting |
| Chunking | Paragraphs, then 60-word windows with 15-word overlap | Token-based chunking tuned to the model context |
| Embeddings | TF-IDF vectors, pure Python, no downloads | Sentence-transformers / Hugging Face neural embeddings |
| Retrieval | Cosine similarity, top-k | Vector database (FAISS/Chroma/pgvector) + reranking |
| Answer | Extractive, only from retrieved chunks, cited `[1]` | LLM (e.g. via LangChain) prompted to answer only from retrieved passages and cite them |

The grounding contract does not change when you swap the parts: **the answer
must come from retrieved passages, with citations, or say "I don't know."**

See [WALKTHROUGH.md](WALKTHROUGH.md) for a plain-language explanation of each
step and the known limits.

## Files

- `ocr_rag.py` — the whole pipeline, one readable file, stdlib only
- `sample/sample_document.txt` / `.png` — fictional sample policy
- `test_demo.py` — grounded-answer, warranty, and no-hallucination tests
- `requirements.txt` — optional, only for image OCR
- `WALKTHROUGH.md` — interview-friendly explanation
