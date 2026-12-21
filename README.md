# Pakistan Food Composition Table RAG (Groq + FAISS + Render)

A free-tier Retrieval-Augmented Generation (RAG) web app that answers questions grounded in the **Food Composition Table for Pakistan (Revised 2001)**. Embeddings and the FAISS index are built **on startup** in memory.

## Repository Files
- `app.py` — FastAPI server, PDF/fallback loader, startup FAISS indexer, Groq RAG endpoint, and web UI.
- `requirements.txt` — Python dependencies (compatible with Python 3.14 on Render).
- `README.md` — Setup and deployment guide.
- `Book_Food_Composition_Table_for_Pakistan_.pdf` — Upload to the repo root alongside the 3 files (or set `PDF_PATH`).

## Deployment Steps (GitHub UI → Render)
1. **GitHub:** Upload `app.py`, `requirements.txt`, `README.md`, and `Book_Food_Composition_Table_for_Pakistan_.pdf` to the repo root on `main`.
2. **Render Web Service (Free Plan):**
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
3. **Environment Variables:**
   - `GROQ_API_KEY`: Your Groq API key (`gsk_...`)
   - Optional: `GROQ_MODEL` (default: `openai/gpt-oss-20b`), `PDF_PATH`, `TOP_K`, `ENABLE_OCR` (`0` or `1`)
4. **Verify:** Open `/health` and wait for `"ready": true`, then ask questions on `/`.

## Run in Google Colab (Free)
```python
import os
os.environ["GROQ_API_KEY"] = "gsk_your_key_here"
!pip install -q -r requirements.txt
import app
app.run_colab(port=8000)
