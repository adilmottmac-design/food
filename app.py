import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

PDF_PATH = os.getenv("PDF_PATH", "Book_Food_Composition_Table_for_Pakistan_.pdf")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
USE_FASTEMBED = os.getenv("USE_FASTEMBED", "0") == "1"
TOP_K = int(os.getenv("TOP_K", "6"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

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

SYSTEM_PROMPT = """You are a nutrition and food-science assistant grounded strictly in the
Food Composition Table for Pakistan (Revised 2001).
Rules:
1. Answer using ONLY the retrieved context chunks.
2. Cite page/section markers like [Page X] when reporting values.
3. If the answer is not in the retrieved context, clearly state that.
"""


def get_groq_api_key() -> str:
    try:
        if "GROQ_API_KEY" in st.secrets and str(st.secrets["GROQ_API_KEY"]).strip():
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


def extract_pages(pdf_path: Path) -> tuple[List[Dict[str, Any]], str]:
    pages: List[Dict[str, Any]] = []
    if pdf_path.exists():
        reader = PdfReader(str(pdf_path))
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                pages.append({"page": idx, "text": text})
        if pages:
            return pages, "pdf_text"

    fallback_pages = [b.strip() for b in EMBEDDED_TABLE_TEXT.split("\f") if b.strip()]
    return [{"page": i, "text": b} for i, b in enumerate(fallback_pages, start=1)], "embedded_fallback"


def chunk_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
