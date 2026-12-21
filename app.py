import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

PDF_PATH = os.getenv("PDF_PATH", "Book_Food_Composition_Table_for_Pakistan_.pdf")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K = int(os.getenv("TOP_K", "6"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Page-delimited (\f) fallback text used only if pypdf extracts no text from the PDF.
EMBEDDED_TABLE_TEXT = """\
FOOD COMPOSITION TABLE FOR PAKISTAN (REVISED 2001)
Department of Agricultural Chemistry, NWFP Agricultural University, Peshawar / UNICEF / Government of Pakistan.
All composition values are per 100 g edible portion unless stated otherwise.
\f
Table 2: Pakistani Food Basket Based on 2100 calories:
Wheat (atta) 300 g, Rice 60 g, Other Cereals 15 g, Pulses 30 g, Meat products 40 g,
Dairy products 150 g, Fats 30 g, Sugar 50 g, Fruits and Vegetables 100 g.
\f
Selected Composition Examples (per 100 g edible portion):
- Barley Whole grain flour (Jou): Energy 339 K.cal, Protein 9.6 g, Lipid 2.5 g, Carbohydrate 72.6 g, Fibre 5.3 g, Iron 2.0 mg
- Wheat Whole grain flour (Atta): Energy 357 K.cal, Protein 10.0 g, Lipid 1.2 g, Carbohydrate 75.1 g, Fibre 1.0 g, Iron 4.5 mg
- Rice Polished (Chaval): Energy 360 K.cal, Protein 6.7 g, Lipid 0.9 g, Carbohydrate 79.5 g, Fibre 0.4 g, Iron 1.5 mg
- Chickpea Raw (Channa): Energy 360 K.cal, Protein 20.5 g, Lipid 3.8 g, Carbohydrate 60.7 g, Fibre 3.9 g, Iron 5.8 mg
- Lentil raw (Masur): Energy 348 K.cal, Protein 24.8 g, Lipid 1.1 g, Carbohydrate 59.7 g, Fibre 3.6 g, Iron 10.9 mg
- Spinach (Palak): Energy 27 K.cal, Protein 2.1 g, Lipid 0.4 g, Carbohydrate 4.2 g, Fibre 0.6 g, Iron 4.3 mg, B-Carotene 4991 mcg
- Milk Buffalo Fluid whole: Energy 105 K.cal, Protein 4.5 g, Lipid 7.8 g, Carbohydrate 4.4 g, Calcium 173 mg, Cholesterol 19 mg
- Milk Cow fluid whole: Energy 66 K.cal, Protein 3.3 g, Lipid 3.9 g, Carbohydrate 4.6 g, Calcium 120 mg, Cholesterol 14 mg
- Chicken meat (Murghi Ghost): Energy 187 K.cal, Protein 18.8 g, Lipid 17.6 g, Iron 1.9 mg, Cholesterol 70 mg
- Beef (Gai Ka Ghost): Energy 244 K.cal, Protein 17.6 g, Lipid 18.6 g, Iron 2.4 mg, Cholesterol 99 mg
"""


class ChatRequest(BaseModel):
    question: str


class RAGEngine:
    def __init__(self) -> None:
        self.ready = False
        self.error: str | None = None
        self.chunks: List[Dict[str, Any]] = []
        self.index: faiss.Index | None = None
        self.backend: str = "uninitialized"
        self.source_mode: str = "uninitialized"
        self._embedder = None
        self._tfidf: TfidfVectorizer | None = None
        self._lock = threading.Lock()

    def _extract_pages(self, pdf_path: Path) -> List[Dict[str, Any]]:
        pages: List[Dict[str, Any]] = []

        # 1. Try pypdf on PDF_PATH first
        if pdf_path.exists():
            reader = PdfReader(str(pdf_path))
            for idx, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                text = re.sub(r"[ \t]+", " ", text)
                text = re.sub(r"\n{3,}", "\n\n", text).strip()
                if text:
                    pages.append({"page": idx, "text": text})
            if pages:
                self.source_mode = "pdf_text"
                return pages

        # 2. Optional OCR fallback if explicitly enabled via ENABLE_OCR=1
        if os.getenv("ENABLE_OCR", "0") == "1" and pdf_path.exists():
            try:
                import pypdfium2 as pdfium
                from rapidocr_onnxruntime import RapidOCR

                ocr = RapidOCR()
                doc = pdfium.PdfDocument(str(pdf_path))
                max_pages = int(os.getenv("OCR_MAX_PAGES", "75"))
                for idx in range(min(len(doc), max_pages)):
                    img = doc[idx].render(scale=1.5).to_numpy()
                    result, _ = ocr(img)
                    if result:
                        lines = [item[1] for item in result if len(item) > 1]
                        joined = re.sub(r"\s+", " ", " ".join(lines)).strip()
                        if joined:
                            pages.append({"page": idx + 1, "text": joined})
                if pages:
                    self.source_mode = "ocr"
                    return pages
            except Exception as exc:
                print(f"[RAG] OCR fallback failed: {exc}")

        # 3. Built-in EMBEDDED_TABLE_TEXT fallback (no extra repo files)
        fallback_pages = [
            block.strip()
            for block in EMBEDDED_TABLE_TEXT.split("\f")
            if block.strip()
        ]
        if fallback_pages:
            self.source_mode = "embedded_fallback"
            return [
                {"page": idx, "text": block}
                for idx, block in enumerate(fallback_pages, start=1)
            ]

        raise ValueError("No extractable text found in the PDF and no fallback text available.")

    def _chunk_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        chunk_id = 0
        for p in pages:
            text = p["text"]
            start = 0
            length = len(text)
            while start < length:
                end = min(start + CHUNK_SIZE, length)
                segment = text[start:end].strip()
                if len(segment) >= 20:
                    chunks.append({"id": chunk_id, "page": p["page"], "text": segment})
                    chunk_id += 1
                if end >= length:
                    break
                start = max(end - CHUNK_OVERLAP, start + 1)
        return chunks

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if self.backend == "fastembed" and self._embedder is not None:
            arr = np.asarray(list(self._embedder.embed(texts)), dtype=np.float32)
        elif self.backend == "tfidf" and self._tfidf is not None:
            arr = self._tfidf.transform(texts).toarray().astype(np.float32)
        else:
            raise RuntimeError("Embedding backend not initialized.")

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def build_on_startup(self) -> None:
        with self._lock:
            t0 = time.time()
            try:
                pages = self._extract_pages(Path(PDF_PATH))
                self.chunks = self._chunk_pages(pages)
                texts = [c["text"] for c in self.chunks]

                try:
                    from fastembed import TextEmbedding

                    self._embedder = TextEmbedding(model_name=EMBED_MODEL)
                    self.backend = "fastembed"
                    embeddings = self._embed_texts(texts)
                except Exception:
                    self._tfidf = TfidfVectorizer(
                        stop_words="english", ngram_range=(1, 2), max_features=12000
                    )
                    self._tfidf.fit(texts)
                    self.backend = "tfidf"
                    embeddings = self._embed_texts(texts)

                index = faiss.IndexFlatIP(embeddings.shape[1])
                index.add(embeddings)
                self.index = index
                self.ready = True
                self.error = None
                print(
                    f"[RAG] Indexed {len(self.chunks)} chunks ({self.source_mode}) "
                    f"using {self.backend} in {time.time() - t0:.2f}s."
                )
            except Exception as exc:
                self.ready = False
                self.error = str(exc)
                print(f"[RAG] Startup indexing failed: {exc}")

    def retrieve(self, query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
        if not self.ready or self.index is None:
            raise RuntimeError(self.error or "RAG index is still building.")
        q_vec = self._embed_texts([query])
        scores, indices = self.index.search(q_vec, min(k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = dict(self.chunks[idx])
            item["score"] = float(score)
            results.append(item)
        return results


engine = RAGEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=engine.build_on_startup, daemon=True).start()
    yield


app = FastAPI(title="Pakistan Food Composition Table RAG", lifespan=lifespan)

SYSTEM_PROMPT = """You are a nutrition and food-science assistant grounded strictly in the
Food Composition Table for Pakistan (Revised 2001).
Rules:
1. Answer using ONLY the retrieved context chunks.
2. Cite page/section markers like [Page X] when reporting values.
3. If the answer is not in the retrieved context, clearly state that.
"""


@app.head("/")
def head_home() -> Response:
    return Response(status_code=200)


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "ready": engine.ready,
        "chunks": len(engine.chunks),
        "source_mode": engine.source_mode,
        "backend": engine.backend,
        "model": GROQ_MODEL,
        "error": engine.error,
    }


@app.post("/api/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not engine.ready:
        raise HTTPException(status_code=503, detail=engine.error or "Index still building.")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is missing.")

    retrieved = engine.retrieve(question, k=TOP_K)
    context_block = "\n\n---\n\n".join(
        f"[Page {r['page']} | score={r['score']:.3f}]\n{r['text']}" for r in retrieved
    )

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
        ],
    )
    return {
        "answer": completion.choices[0].message.content or "",
        "sources": [{"page": r["page"], "score": round(r["score"], 4)} for r in retrieved],
        "source_mode": engine.source_mode,
        "backend": engine.backend,
        "model": GROQ_MODEL,
    }


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pakistan Food Composition RAG</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; background: #f7f8fa; color: #1b1f24; }
    .card { background: #fff; border: 1px solid #d8dee4; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; }
    #log { display: flex; flex-direction: column; gap: 0.75rem; max-height: 60vh; overflow-y: auto; }
    .msg { padding: 0.85rem 1rem; border-radius: 8px; white-space: pre-wrap; line-height: 1.5; }
    .user { background: #ddf4ff; align-self: flex-end; max-width: 85%; }
    .bot { background: #f0f2f5; align-self: flex-start; max-width: 95%; }
    .meta { font-size: 0.8rem; color: #57606a; margin-top: 0.35rem; }
    form { display: flex; gap: 0.5rem; }
    input { flex: 1; padding: 0.75rem; border: 1px solid #c6cdd5; border-radius: 8px; font-size: 1rem; }
    button { padding: 0.75rem 1.2rem; border: 0; border-radius: 8px; background: #1f6feb; color: #fff; font-weight: 600; cursor: pointer; }
  </style>
</head>
<body>
  <div class="card">
    <h2 style="margin:0 0 0.35rem;">Pakistan Food Composition Table RAG</h2>
    <div id="status" class="meta">Checking startup index status...</div>
  </div>
  <div class="card"><div id="log"></div></div>
  <form id="form">
    <input id="q" type="text" placeholder="Ask about foods, calories, protein, iron, or RDA..." required />
    <button type="submit">Ask</button>
  </form>
  <script>
    const log = document.getElementById("log");
    const statusEl = document.getElementById("status");
    const form = document.getElementById("form");
    const input = document.getElementById("q");

    async function pollStatus() {
      try {
        const d = await (await fetch("/health")).json();
        statusEl.textContent = d.ready
          ? `Ready • ${d.chunks} chunks • mode: ${d.source_mode} • ${d.backend}`
          : `Building FAISS embeddings... (${d.error || "please wait"})`;
      } catch {
        statusEl.textContent = "Waiting for server...";
      }
    }
    pollStatus();
    setInterval(pollStatus, 4000);

    function addMsg(text, cls, meta="") {
      const div = document.createElement("div");
      div.className = `msg ${cls}`;
      div.textContent = text;
      if (meta) {
        const m = document.createElement("div");
        m.className = "meta";
        m.textContent = meta;
        div.appendChild(m);
      }
      log.appendChild(div);
      log.scrollTop = log.scrollHeight;
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const question = input.value.trim();
      if (!question) return;
      addMsg(question, "user");
      input.value = "";
      try {
        const r = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question })
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || "Request failed");
        const pages = (d.sources || []).map(s => `p.${s.page}`).join(", ");
        addMsg(d.answer, "bot", `Sources: ${pages} • mode: ${d.source_mode}`);
      } catch (err) {
        addMsg(`Error: ${err.message}`, "bot");
      }
    });
  </script>
</body>
</html>
"""


def run_colab(port: int = 8000) -> None:
    import uvicorn

    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    print(f"FastAPI RAG running on http://127.0.0.1:{port}")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)



streamlit>=1.40.0
pypdf>=5.1.0
faiss-cpu>=1.12.0
numpy>=1.26.4
scikit-learn>=1.6.0
groq>=0.13.0

