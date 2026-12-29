# Walkthrough — explaining this project in an interview

Say it plainly, in this order. Everything below is true of the code in this
repo; nothing is overstated.

## The one-line version

"I built a small document Q&A demo: OCR turns a document image into text,
the text is split into chunks, each chunk is embedded and indexed, a question
retrieves the most relevant chunks, and the answer is generated only from
those chunks with citations — or it says it doesn't know."

## Step by step

**1. OCR (image → text).** If the input is an image, Tesseract (through
pytesseract) extracts the text. I also accept plain text directly so the demo
runs anywhere. In my internship work I used Tesseract/PaddleOCR for document
intelligence; PaddleOCR is usually stronger on scanned documents and layout.
OCR quality is the first failure point: a bad scan gives bad text, and every
later step inherits that error. That is why the demo shows the retrieved
passages — you can see exactly what the system read.

**2. Chunking.** A whole document does not fit an LLM prompt and retrieval
needs small, focused units, so I split on paragraphs first, then use
60-word windows with 15 words of overlap for long paragraphs. Overlap stops
an answer that sits on a chunk boundary from being cut in half. Chunk size
is a trade-off: too small loses context, too large dilutes relevance.

**3. Embeddings.** Each chunk becomes a vector so "similar meaning" becomes
"close vectors". In this demo I used TF-IDF in pure Python — no downloads,
fully explainable, and it works because the sample questions share words with
the document. Its limit is honest: TF-IDF matches words, not meaning, so
"money back" would not match "refund". The production swap is neural
embeddings (sentence-transformers / Hugging Face), which capture meaning;
the index and retrieval code stay the same shape.

**4. Retrieval.** The question is embedded the same way, cosine similarity
ranks every chunk, and the top-k (default 3) are kept. At scale this moves
to a vector database like FAISS or Chroma, often with a reranker. I print
the retrieved chunks and their scores so retrieval mistakes are visible
instead of hidden inside the answer.

**5. Answer generation, grounded.** The answer is built only from the
retrieved passages and carries a citation like [1]. If nothing relevant is
retrieved, the demo answers "I don't know" rather than guessing. In this
repo the generation step is extractive (it picks the most relevant
sentences) so it runs with no API key. With an LLM — for example through
LangChain — the prompt would be: "Answer using only these passages, cite
them, and say you don't know if they don't contain the answer." The model
changes; the grounding rule does not.

## Known limits (say these before they ask)

- TF-IDF is keyword matching, not semantic search — synonyms can miss.
- Extractive answers quote the document; they don't summarise across chunks
  the way an LLM would.
- No PDF parsing, tables, or layout handling yet; OCR is Tesseract-level.
- One document, in-memory index — no persistence or multi-user serving.
- No evaluation set yet. Next step would be 20–30 question/answer pairs and
  measuring retrieval hit-rate and answer correctness before tuning chunk
  size or top-k.

## What I would do next

1. Neural embeddings + FAISS, then compare retrieval on the same questions.
2. LLM generation with strict citation prompting, and a check that every
   claim in the answer appears in a cited passage.
3. PDF + PaddleOCR input, keeping page numbers in citations.
4. A small evaluation set so changes are measured, not guessed.
