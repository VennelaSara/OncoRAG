# import torch
# import os

# # Base paths
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# DATA_DIR = os.path.join(BASE_DIR, "data")
# VECTOR_DB_DIR = os.path.join(BASE_DIR, "vectorstore")

# # Chroma settings
# CHROMA_COLLECTION_NAME = "oncorag"

# # Embedding model
# EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# # Device
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# OLLAMA_MODEL = "llama3"  

import torch
import os

# -------------------------------------------------------------------
# Base paths
# -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vectorstore")

# -------------------------------------------------------------------
# Chroma settings
# -------------------------------------------------------------------
CHROMA_COLLECTION_NAME = "oncorag"

# -------------------------------------------------------------------
# Embedding model (SentenceTransformer)
# -------------------------------------------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# -------------------------------------------------------------------
# Device
# -------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------------------------
# Ollama LLM (local model)
# Make sure to run:  ollama pull llama3
# -------------------------------------------------------------------
OLLAMA_MODEL = "llama3.2:latest"

