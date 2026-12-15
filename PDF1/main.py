"""
AI PDF Question & Answer System (RAG)
Stack: FastAPI + pypdf + ChromaDB + Claude API
Run:   uvicorn main:app --reload     then open http://localhost:8000
"""
import json
import os
import random
import re
import uuid
from io import BytesIO
from pathlib import Path

import chromadb
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import OpenAI
from pypdf import PdfReader

# ---------- FREE LLM SETUP ----------
# Pick ONE provider by setting LLM_PROVIDER (default: ollama = fully free, runs on your laptop)
#   ollama : install from ollama.com, then run  ollama pull llama3.2
#   groq   : free key from console.groq.com      (set GROQ_API_KEY)
#   gemini : free key from aistudio.google.com   (set GEMINI_API_KEY)
# Model names change over time. Override with LLM_MODEL if one stops working.
PROVIDERS = {
    "ollama": ("http://localhost:11434/v1", "ollama", "llama3.2"),
    "groq": ("https://api.groq.com/openai/v1", os.getenv("GROQ_API_KEY", ""), "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", os.getenv("GEMINI_API_KEY", ""), "gemini-2.0-flash"),
}
PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
BASE_URL, API_KEY, DEFAULT_MODEL = PROVIDERS[PROVIDER]
MODEL = os.getenv("LLM_MODEL", DEFAULT_MODEL)
MAX_DISTANCE = 0.75      # cosine distance; above this a chunk is "not relevant"
TOP_K = 4

app = FastAPI(title="PDF Q&A (RAG)")
llm = OpenAI(base_url=BASE_URL, api_key=API_KEY or "none")


def chat(user, system="", max_tokens=800, temperature=0.2):
    """One helper for every LLM call, so the provider can be swapped in one place."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    r = llm.chat.completions.create(model=MODEL, messages=msgs,
                                    max_tokens=max_tokens, temperature=temperature)
    return r.choices[0].message.content

# Chroma embeds text automatically (built-in all-MiniLM-L6-v2 model, runs locally).
# In-memory: everything resets when the server restarts.
# For persistence use: chromadb.PersistentClient(path="chroma_db")
db = chromadb.Client()
col = db.get_or_create_collection("pdfs", metadata={"hnsw:space": "cosine"})
docs = {}                                      # doc_id -> {"name", "pages", "summary", "questions"}


# ---------- helpers ----------
def chunk_text(text: str, size: int = 800, overlap: int = 150):
    text = re.sub(r"\s+", " ", text).strip()
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + size])
        i += size - overlap
    return chunks


def summarize(text: str):
    """One Claude call -> short summary + 3 suggested questions."""
    prompt = (
        "Read this document excerpt. Reply with ONLY JSON, no markdown, in the form "
        '{"summary": "2-3 sentence summary", "questions": ["q1", "q2", "q3"]}. '
        "The questions must be answerable from the document.\n\n" + text[:8000]
    )
    try:
        raw = chat(prompt, max_tokens=500)
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        return data.get("summary", ""), data.get("questions", [])[:3]
    except Exception:
        return "Summary not available.", []


class Ask(BaseModel):
    question: str
    doc_ids: list[str] = []


# ---------- routes ----------
@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    reader = PdfReader(BytesIO(await file.read()))
    doc_id = uuid.uuid4().hex[:8]
    texts, metas, ids, full = [], [], [], []

    for page_no, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        full.append(page_text)
        for n, c in enumerate(chunk_text(page_text)):
            texts.append(c)
            metas.append({"doc_id": doc_id, "page": page_no, "file": file.filename})
            ids.append(f"{doc_id}-{page_no}-{n}")

    if not texts:
        raise HTTPException(400, "No readable text found. This may be a scanned PDF (needs OCR).")

    col.add(documents=texts, metadatas=metas, ids=ids)
    summary, questions = summarize("\n".join(full))
    docs[doc_id] = {"name": file.filename, "pages": len(reader.pages),
                    "summary": summary, "questions": questions}
    return {"doc_id": doc_id, **docs[doc_id]}


@app.get("/docs-list")
def docs_list():
    return [{"doc_id": k, **v} for k, v in docs.items()]


@app.delete("/docs/{doc_id}")
def delete_doc(doc_id: str):
    if doc_id not in docs:
        raise HTTPException(404, "Document not found")
    col.delete(where={"doc_id": doc_id})
    del docs[doc_id]
    return {"deleted": doc_id}


@app.post("/ask")
def ask(req: Ask):
    ids = [d for d in req.doc_ids if d in docs] or list(docs)
    if not ids:
        return {"answer": "Please upload a PDF first.", "sources": []}

    res = col.query(query_texts=[req.question], n_results=TOP_K,
                    where={"doc_id": {"$in": ids}})
    hits = [(t, m, d) for t, m, d in zip(res["documents"][0], res["metadatas"][0],
                                         res["distances"][0]) if d <= MAX_DISTANCE]

    # Anti-hallucination: nothing relevant -> do not call the LLM at all
    if not hits:
        return {"answer": "I couldn't find this in the uploaded document(s).", "sources": []}

    context = "\n\n".join(f"[{m['file']}, page {m['page']}]\n{t}" for t, m, _ in hits)
    answer = chat(
        f"Context:\n{context}\n\nQuestion: {req.question}",
        system=("Answer ONLY using the provided context. If the answer is not in the "
                "context, say you don't know. Be concise and mention page numbers."),
        max_tokens=800, temperature=0,
    )
    return {
        "answer": answer,
        "sources": [{"file": m["file"], "page": m["page"], "snippet": t[:220],
                     "score": round(1 - d, 2)} for t, m, d in hits],
    }


# ---------- quiz game ----------
class Quiz(BaseModel):
    doc_ids: list[str] = []
    count: int = 5
    level: str = "medium"


@app.post("/quiz")
def quiz(req: Quiz):
    ids = [d for d in req.doc_ids if d in docs] or list(docs)
    if not ids:
        raise HTTPException(400, "Upload a PDF first.")

    # take chunks spread evenly across the document(s) so questions cover everything
    data = col.get(where={"doc_id": {"$in": ids}}, include=["documents", "metadatas"])
    items = sorted(zip(data["documents"], data["metadatas"]),
                   key=lambda x: (x[1]["file"], x[1]["page"]))
    n = min(len(items), 12)
    step = max(len(items) / n, 1)
    picked = [items[int(i * step)] for i in range(n)]
    context = "\n\n".join(f"[{m['file']}, page {m['page']}]\n{t}" for t, m in picked)

    count = max(3, min(req.count, 10))
    prompt = (
        f"Write {count} multiple-choice questions ({req.level} difficulty) using ONLY the context below. "
        "Each question needs exactly 4 options with one correct answer. Reply with ONLY a JSON array, "
        'no markdown: [{"q": "...", "options": ["a","b","c","d"], "answer": 0, '
        '"explanation": "one sentence why", "file": "file name", "page": 1}]. '
        '"answer" is the index (0-3) of the correct option; "file" and "page" come from the context headers.\n\n'
        f"Context:\n{context}"
    )
    qs = None
    for _ in range(2):                 # small models sometimes break the JSON, so retry once
        try:
            raw = chat(prompt, max_tokens=3000, temperature=0.4)
            qs = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
            break
        except Exception:
            continue
    if qs is None:
        raise HTTPException(502, "Could not generate the quiz. Please try again.")

    out = []
    for q in qs[:count]:
        try:
            opts = q["options"][:4]
            correct = opts[int(q["answer"])]
            random.shuffle(opts)               # so the right answer is not always in the same place
            out.append({"q": q["q"], "options": opts, "answer": opts.index(correct),
                        "explanation": q.get("explanation", ""), "page": q.get("page"),
                        "file": q.get("file", "")})
        except Exception:
            continue
    if not out:
        raise HTTPException(502, "Could not generate the quiz. Please try again.")
    return out