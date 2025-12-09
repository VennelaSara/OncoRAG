"""
app.py
FastAPI backend for OncoRAG.
Endpoints:
- GET /health
- POST /ask
- POST /upload_record
"""

import os
import uuid
import traceback
import shutil

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_engine import answer_query


# -------------------------------------------------------
# Allowed Origins (Lovable + local dev)
# -------------------------------------------------------

ALLOWED_ORIGINS = [
    "https://onco-insight-suite.lovable.app",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app = FastAPI(title="OncoRAG API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------
# Request Models
# -------------------------------------------------------

class AskRequest(BaseModel):
    query: str


# -------------------------------------------------------
# Health Check
# -------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "backend": "OncoRAG", "version": "2.0"}


# -------------------------------------------------------
# Chat Endpoint (RAG Query)
# -------------------------------------------------------

@app.post("/ask")
def ask(req: AskRequest):
    try:
        response = answer_query(req.query)

        return {
            "success": True,
            "query": req.query,
            "answer": response["answer"],
            "context_used": response.get("context_used", [])
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to process query: {e}")


# -------------------------------------------------------
# File Extraction Helper
# -------------------------------------------------------

def extract_text_from_file(upload_file: UploadFile) -> str:
    """
    Extract text from uploaded file types:
    - txt, csv, tsv
    - pdf
    - docx/doc
    - fallback: decode raw bytes
    """

    filename = upload_file.filename or f"file_{uuid.uuid4()}"
    ext = filename.lower().split(".")[-1]

    tmp_dir = "tmp_uploads"
    os.makedirs(tmp_dir, exist_ok=True)

    tmp_path = os.path.join(tmp_dir, f"{uuid.uuid4()}_{filename}")

    with open(tmp_path, "wb") as f:
        f.write(upload_file.file.read())

    try:
        # Text / CSV
        if ext in ["txt", "csv", "tsv"]:
            with open(tmp_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()

        # PDF
        if ext == "pdf":
            try:
                import PyPDF2
                reader = PyPDF2.PdfReader(tmp_path)
                text = "\n".join([p.extract_text() or "" for p in reader.pages])
                return text
            except Exception:
                # fallback decode
                with open(tmp_path, "rb") as f:
                    return f.read().decode("utf-8", errors="ignore")

        # DOCX/DOC
        if ext in ["docx", "doc"]:
            try:
                import docx2txt
                return docx2txt.process(tmp_path)
            except Exception:
                with open(tmp_path, "rb") as f:
                    return f.read().decode("utf-8", errors="ignore")

        # Unknown type → naive decode
        with open(tmp_path, "rb") as f:
            return f.read().decode("utf-8", errors="ignore")

    finally:
        try:
            os.remove(tmp_path)
        except:
            pass


# -------------------------------------------------------
# Upload Endpoint (patient reports)
# -------------------------------------------------------

@app.post("/upload_record")
async def upload_record(file: UploadFile = File(...)):
    """
    Upload a medical record and analyze extracted content using RAG.
    """

    if file is None:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    try:
        # Extract text from file
        extracted = extract_text_from_file(file)

        # Limit to prevent DeepSeek overload
        preview = extracted[:5000]

        # Run RAG on extracted content
        rag_response = answer_query(preview)

        return {
            "success": True,
            "filename": file.filename,
            "extracted_preview": preview,
            "rag_result": rag_response
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing upload: {e}")
