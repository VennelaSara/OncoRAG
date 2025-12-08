"""
ingest.py

Recursive, robust ingestion script for OncoRAG.

- Recursively walks the `data/` directory and ingests supported files:
  .json, .csv, .tsv, .tsv.bz2, .txt, .pdf, .docx
- Treats large "matrix" files specially (samples CHUNK_LIMIT rows)
- Cleans all text (prevents "object of type 'int' has no len()" errors)
- Batches embeddings and writes into a Chromadb persistent store at `vectorstore/`
- Safely recreates the collection each run to avoid corrupted metadata
- Uses a compact embedding model by default (`all-MiniLM-L6-v2`) for faster downloads

If you want to ingest a single uploaded file (useful for quick tests), pass its path
to run_ingestion(single_file="/mnt/data/..."). The uploaded test file path (from the
current session) is included as UPLOADED_FILE_PATH below.

Developer note: the tooling layer can transform local paths into URLs for some workflows.
The example uploaded file path is set to the path seen in your session history.
"""

import os
import json
import bz2
import uuid
import logging
from typing import List, Tuple, Dict, Any, Iterator

import pandas as pd
import PyPDF2
import docx
import chromadb
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm

# ----------------------------
# CONFIG
# ----------------------------
DATA_DIR = "data"
VECTORSTORE_PATH = "vectorstore"   # directory where chroma will persist
COLLECTION_NAME = "oncorag"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # smaller & faster; switch if you prefer mpnet
BATCH_SIZE = 2000                # number of chunks to embed per batch
CHUNK_SIZE = 500                 # words per textual chunk
CHUNK_OVERLAP = 50               # overlapping words between chunks
CHUNK_LIMIT = 300                # max rows from very large matrices to sample

# Example uploaded file path from this session (tooling can transform to URL if needed)
UPLOADED_FILE_PATH = "/mnt/data/88d666a2-2f33-4131-ae3d-c0c8a06f5316.png"

# ----------------------------
# LOGGER
# ----------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest")

# ----------------------------
# DEVICE + MODEL + CHROMA
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

os.makedirs(VECTORSTORE_PATH, exist_ok=True)

# Use PersistentClient (serverless local)
client = chromadb.PersistentClient(path=VECTORSTORE_PATH)

# If a previous collection exists and you want a clean start, delete it to avoid corrupted metadata.
# We delete and recreate every run to ensure consistency (you can change this behavior).
try:
    client.delete_collection(COLLECTION_NAME)
    logger.info(f"Deleted existing collection '{COLLECTION_NAME}' (if existed).")
except Exception:
    # ignore if not existing
    pass

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
    embedding_function=None  # we compute embeddings ourselves
)

logger.info(f"Loading embedding model: {EMBEDDING_MODEL} (this may download weights first run)...")
model = SentenceTransformer(EMBEDDING_MODEL, device=device)


# ----------------------------
# UTILITIES: file loaders
# ----------------------------
def load_pdf(path: str) -> str:
    text_parts = []
    try:
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    except Exception as e:
        logger.debug(f"PDF load failed for {path}: {e}")
    return "\n".join(text_parts).strip()


def load_docx(path: str) -> str:
    try:
        doc = docx.Document(path)
        paragraphs = [p.text for p in doc.paragraphs if p.text]
        return "\n".join(paragraphs).strip()
    except Exception as e:
        logger.debug(f"DOCX load failed for {path}: {e}")
        return ""


def load_txt(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception:
        return ""


def load_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as e:
        logger.debug(f"CSV load failed for {path}: {e}")
        return pd.DataFrame()


def load_tsv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep="\t", low_memory=False)
    except Exception as e:
        logger.debug(f"TSV load failed for {path}: {e}")
        return pd.DataFrame()


def load_tsv_bz2(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep="\t", compression="bz2", low_memory=False)
    except Exception as e:
        logger.debug(f"TSV.BZ2 load failed for {path}: {e}")
        return pd.DataFrame()


def load_json_items(path: str) -> List[Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            # prefer top-level list values if present
            for v in data.values():
                if isinstance(v, list):
                    return v
            return [data]
    except Exception as e:
        logger.debug(f"JSON load failed for {path}: {e}")
    return []


# ----------------------------
# UTIL: safe conversions and cleaning
# ----------------------------
def to_str_safe(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        if isinstance(x, (dict, list)):
            return json.dumps(x, ensure_ascii=False)
        return str(x)
    except Exception:
        return repr(x)


def clean_and_filter_texts(texts: List[Any]) -> List[str]:
    out = []
    for t in texts:
        s = to_str_safe(t).strip()
        if s:
            out.append(s)
    return out


# ----------------------------
# CHUNKERS
# ----------------------------
def chunk_text_content(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = max(end - overlap, end)  # ensure progress even if overlap >= chunk_size
    return chunks


def table_to_chunks(path: str, df: pd.DataFrame) -> List[Tuple[str, Dict[str, Any]]]:
    chunks = []
    if df is None or df.empty:
        return chunks

    # Drop pandas auto index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    for idx, row in df.iterrows():
        # Convert each non-NaN value to safe string
        row_dict = {str(col): to_str_safe(row[col]) for col in df.columns if pd.notna(row[col])}
        if not row_dict:
            continue
        text = "\n".join([f"{k}: {v}" for k, v in row_dict.items()])
        meta = {"file": path, "type": "table", "row_index": to_str_safe(idx)}
        chunks.append((text, meta))
    return chunks


def matrix_to_chunks(path: str, df: pd.DataFrame, limit: int = CHUNK_LIMIT) -> List[Tuple[str, Dict[str, Any]]]:
    chunks = []
    if df is None or df.empty:
        return chunks

    # If first column looks like an ID column, set it as index
    try:
        if df.index.name is None and df.shape[1] > 1:
            df = df.set_index(df.columns[0], drop=True)
    except Exception:
        pass

    # Iterate safely over up to `limit` rows
    for i, idx in enumerate(df.index[:limit]):
        try:
            row = df.loc[idx]
            if hasattr(row, "to_dict"):
                row_vals = row.to_dict()
            else:
                row_vals = {str(col): to_str_safe(row[col]) for col in df.columns}
            row_vals_safe = {str(k): to_str_safe(v) for k, v in row_vals.items()}
            text = f"Identifier: {to_str_safe(idx)}\nValues: {json.dumps(row_vals_safe, ensure_ascii=False)}"
            meta = {"file": path, "type": "matrix", "row_index": to_str_safe(idx)}
            chunks.append((text, meta))
        except Exception as e:
            logger.debug(f"Skipping matrix row {i} in {path} due to error: {e}")
            continue
    return chunks


def json_to_chunks(path: str) -> List[Tuple[str, Dict[str, Any]]]:
    items = load_json_items(path)
    out = []
    for i, item in enumerate(items):
        try:
            text = json.dumps(item, indent=2, ensure_ascii=False)
        except Exception:
            text = to_str_safe(item)
        out.append((text, {"file": path, "type": "json", "index": i}))
    return out


# ----------------------------
# FILE DISPATCHER (recursive)
# ----------------------------
def files_recursive(root: str) -> Iterator[str]:
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            yield os.path.join(dirpath, fn)


def ingest_file_to_chunks(path: str) -> List[Tuple[str, Dict[str, Any]]]:
    path_lower = path.lower()

    # handle compressed matrix tsv.bz2 first
    if path_lower.endswith(".tsv.bz2") or path_lower.endswith(".bz2"):
        df = load_tsv_bz2(path)
        # treat large matrices as matrices
        return matrix_to_chunks(path, df)

    if path_lower.endswith(".tsv"):
        df = load_tsv(path)
        # heuristic: if many columns, treat as matrix
        if df is not None and df.shape[1] > 50:
            return matrix_to_chunks(path, df)
        return table_to_chunks(path, df)

    if path_lower.endswith(".csv"):
        df = load_csv(path)
        if df is not None and df.shape[1] > 50:
            return matrix_to_chunks(path, df)
        return table_to_chunks(path, df)

    if path_lower.endswith(".json"):
        return json_to_chunks(path)

    if path_lower.endswith(".pdf"):
        text = load_pdf(path)
        if text:
            return [(chunk, {"file": path, "type": "pdf"}) for chunk in chunk_text_content(text)]
        return []

    if path_lower.endswith(".docx"):
        text = load_docx(path)
        if text:
            return [(chunk, {"file": path, "type": "docx"}) for chunk in chunk_text_content(text)]
        return []

    if path_lower.endswith(".txt"):
        text = load_txt(path)
        if text:
            return [(chunk, {"file": path, "type": "txt"}) for chunk in chunk_text_content(text)]
        return []

    logger.debug(f"Unsupported file type, skipping: {path}")
    return []


# ----------------------------
# BATCHED INGESTION
# ----------------------------
def run_ingestion(single_file: str = None):
    """
    Collect chunks (recursively) and ingest into chroma in batches.
    If single_file is provided, only that file is converted to chunks (useful for testing).
    """
    chunks: List[Tuple[str, Dict[str, Any]]] = []

    if single_file:
        if os.path.exists(single_file):
            logger.info(f"Ingesting single file: {single_file}")
            chunks.extend(ingest_file_to_chunks(single_file))
        else:
            logger.error(f"Single file not found: {single_file}")
            return
    else:
        logger.info(f"Scanning data directory recursively: {DATA_DIR}")
        for path in files_recursive(DATA_DIR):
            try:
                file_chunks = ingest_file_to_chunks(path)
                if file_chunks:
                    chunks.extend(file_chunks)
                    logger.info(f"Collected {len(file_chunks)} chunks from {path}")
                else:
                    logger.debug(f"No chunks produced from {path}")
            except Exception as e:
                logger.warning(f"Failed to process {path}: {e}")
                continue

    total_chunks = len(chunks)
    logger.info("===================================")
    logger.info(f"Total Chunks Collected: {total_chunks}")
    logger.info(f"Batch Size (Ingestion): {BATCH_SIZE}")
    logger.info("===================================\n")

    if total_chunks == 0:
        logger.warning("No chunks to ingest. Exiting.")
        return

    # start id counter from existing collection count to avoid collisions
    try:
        existing_count = int(collection.count())
    except Exception:
        existing_count = 0
    id_counter = existing_count

    # process in batches
    for batch_start in range(0, total_chunks, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total_chunks)
        batch = chunks[batch_start:batch_end]
        logger.info(f"📦 Processing Batch {batch_start // BATCH_SIZE + 1} | {len(batch)} chunks")

        raw_texts = [t for t, _ in batch]
        metadatas = [m for _, m in batch]

        # Clean and ensure all texts are strings
        texts = clean_and_filter_texts(raw_texts)
        if not texts:
            logger.warning("All texts filtered out in this batch; skipping.")
            continue

        # Align metadatas with cleaned texts:
        # We map cleaned text -> first matching metadata in original order (stable).
        remaining = [(to_str_safe(rt), md) for rt, md in zip(raw_texts, metadatas)]
        cleaned_metadatas: List[Dict[str, Any]] = []
        for t in texts:
            found = None
            for i, (raws, md) in enumerate(remaining):
                if raws == t:
                    found = md
                    remaining.pop(i)
                    break
            if found is None:
                found = {"file": "unknown", "type": "unknown"}
            cleaned_metadatas.append(found)

        # Create stable unique string ids
        ids = []
        for _ in texts:
            id_counter += 1
            ids.append(f"id_{id_counter}")

        # Compute embeddings in try/except
        try:
            logger.info(f"   -> Encoding {len(texts)} documents on {device}...")
            embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
            # Convert embeddings to lists for chroma
            try:
                embeddings_list = embeddings.tolist()
            except Exception:
                embeddings_list = [list(map(float, e)) for e in embeddings]

            logger.info("   -> Adding to Chroma DB...")
            collection.add(
                ids=ids,
                documents=texts,
                metadatas=cleaned_metadatas,
                embeddings=embeddings_list
            )
            logger.info("   -> Batch added successfully!")
        except Exception as e:
            logger.exception(f"❌ Error during encoding/ingestion of batch starting at {batch_start}: {e}")
            # continue to next batch
            continue

    # persist client (if supported)
    try:
        client.persist()
    except Exception:
        pass

    try:
        total_after = int(collection.count())
    except Exception:
        total_after = "unknown"

    logger.info("\n===================================")
    logger.info("✅ Ingestion completed successfully!")
    logger.info(f"Total Chunks Ingested: {total_after}")
    logger.info("===================================\n")


# ----------------------------
# ENTRY
# ----------------------------
if __name__ == "__main__":
    # To ingest the uploaded test file from this session, you can call:
    # run_ingestion(single_file=UPLOADED_FILE_PATH)
    # Otherwise, run recursively over DATA_DIR:
    run_ingestion()
