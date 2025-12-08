from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_engine import answer_query
import uvicorn

# -----------------------------------------------------------
# FastAPI App
# -----------------------------------------------------------
app = FastAPI(
    title="OncoRAG API",
    description="RAG-based biomedical question answering using Chroma + Ollama",
    version="1.0.0"
)

# -----------------------------------------------------------
# Enable CORS (very important for frontend)
# -----------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Change this in production!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------
# Request Model
# -----------------------------------------------------------
class AskRequest(BaseModel):
    query: str


# -----------------------------------------------------------
# Health Endpoint
# -----------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "OK", "message": "OncoRAG backend running successfully"}


# -----------------------------------------------------------
# MAIN RAG Endpoint
# -----------------------------------------------------------
@app.post("/ask")
def ask(req: AskRequest):
    try:
        result = answer_query(req.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------------------------
# Run the server
# -----------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
