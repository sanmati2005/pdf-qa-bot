"""
api/main.py — FastAPI backend for the RAG pipeline.
"""

import logging
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from retrieval.retriever import HybridRetriever
from generation.generator import Generator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PDF QA Bot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = HybridRetriever()
generator = Generator()


class AskRequest(BaseModel):
    query: str
    top_k: int = 5


class AskResponse(BaseModel):
    query: str
    answer: str
    model: str
    chunks_used: int
    t_retrieve: float
    t_generate: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    retrieval = retriever.retrieve(request.query, top_k=request.top_k)
    if not retrieval.chunks:
        raise HTTPException(status_code=404, detail="No relevant chunks found.")
    result = generator.generate(retrieval)
    return AskResponse(
        query=result.query,
        answer=result.answer,
        model=result.model,
        chunks_used=len(result.chunks_used),
        t_retrieve=retrieval.total_time,
        t_generate=result.t_generate,
    )


@app.post("/ingest")
def ingest(file: UploadFile = File(...)):
    import subprocess, sys
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        result = subprocess.run(
            [sys.executable, "ingest.py", tmp_path],
            capture_output=True, text=True, cwd=str(Path(__file__).parent.parent)
        )
        if result.returncode != 0:
            raise HTTPException(status_code=500, detail=result.stderr)
        return {"status": "ok", "message": f"{file.filename} ingested successfully."}
    finally:
        Path(tmp_path).unlink(missing_ok=True)