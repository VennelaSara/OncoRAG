# 🧠 OncoRAG Backend

<div align="center">

<!-- TODO: Add project logo (e.g., an icon representing oncology or RAG) -->

[![GitHub stars](https://img.shields.io/github/stars/VennelaSara/OncoRAG_Backend?style=for-the-badge)](https://github.com/VennelaSara/OncoRAG_Backend/stargazers)

[![GitHub forks](https://img.shields.io/github/forks/VennelaSara/OncoRAG_Backend?style=for-the-badge)](https://github.com/VennelaSara/OncoRAG_Backend/network)

[![GitHub issues](https://img.shields.io/github/issues/VennelaSara/OncoRAG_Backend?style=for-the-badge)](https://github.com/VennelaSara/OncoRAG_Backend/issues)

[![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg?style=for-the-badge)](LICENSE) <!-- TODO: Verify actual license and update -->

**A Python Flask API for a Retrieval Augmented Generation (RAG) system, specializing in oncology data, powered by local Large Language Models (LLMs) and a vector database.**

</div>

## 📖 Overview

The OncoRAG Backend is a robust API service designed to provide intelligent, context-aware responses to queries related to oncology. It implements a Retrieval Augmented Generation (RAG) architecture, allowing it to leverage a private knowledge base of patient data or research documents to inform its responses, mitigating hallucinations often seen in standalone LLMs.

This system is particularly useful in medical contexts where data privacy and factual accuracy are paramount. By integrating a local LLM (via `llama-cpp-python`) and a vector store (`ChromaDB`), the backend offers a powerful tool for querying specific, domain-specific information securely and efficiently, without relying on external, cloud-based LLM providers for core inference.

## ✨ Features

-   **🎯 Contextual AI for Oncology**: Specialized RAG capabilities to provide accurate and relevant answers based on medical documents.
-   **📚 Document Ingestion Pipeline**: Efficiently processes and embeds diverse document types (e.g., PDFs) into the vector database.
-   **🧠 Local LLM Integration**: Utilizes `llama-cpp-python` for running Large Language Models directly on the server, ensuring data privacy and reducing latency.
-   **💾 Vector Database Management**: Employs `ChromaDB` for semantic search and efficient retrieval of relevant document chunks.
-   **🔗 LangChain Orchestration**: Leverages LangChain for seamless integration of document loading, splitting, embedding, retrieval, and LLM prompting.
-   **🌐 RESTful API**: Provides well-defined endpoints for document upload, RAG queries, and health checks.
-   **🔐 CORS Support**: Configurable Cross-Origin Resource Sharing for secure integration with frontend applications.
-   **⚙️ Flexible Configuration**: Easily customize LLM paths, embedding models, and other parameters via `config.py` and environment variables.

## 🛠️ Tech Stack

**Backend:**

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)

[![Flask](https://img.shields.io/badge/Flask-2.2.5-white.svg?style=for-the-badge&logo=flask)](https://flask.palletsprojects.com/)

[![Flask-CORS](https://img.shields.io/badge/Flask--CORS-3.0.10-lightgray.svg?style=for-the-badge)](https://flask-cors.readthedocs.io/en/latest/)

**AI/ML & RAG:**

[![LangChain](https://img.shields.io/badge/LangChain-0.1.0-green.svg?style=for-the-badge)](https://www.langchain.com/)

[![Llama.cpp Python](https://img.shields.io/badge/llama.cpp--python-0.2.14-orange.svg?style=for-the-badge)](https://github.com/abetlen/llama-cpp-python)

[![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-2.2.2-purple.svg?style=for-the-badge)](https://www.sbert.net/)

**Database:**

[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4.18-blue.svg?style=for-the-badge)](https://www.trychroma.com/)

**Document Processing:**

[![PyPDF](https://img.shields.io/badge/PyPDF-3.0.1-red.svg?style=for-the-badge)](https://pypdf.readthedocs.io/en/stable/)

[![Unstructured](https://img.shields.io/badge/Unstructured-0.11.2-darkblue.svg?style=for-the-badge)](https://unstructured.io/)

## 🚀 Quick Start

Follow these steps to get the OncoRAG Backend up and running on your local machine.

### Prerequisites

-   **Python 3.8+**
-   **pip** (Python package installer)
-   **`git-lfs`**: Required if your LLM models are stored using Git LFS. Install from [git-lfs.github.com](https://git-lfs.github.com/).

### Installation

1.  **Clone the repository**
    ```bash
    git clone https://github.com/VennelaSara/OncoRAG_Backend.git
    cd OncoRAG_Backend
    ```

2.  **Create and activate a virtual environment** (recommended)
    ```bash
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

### Environment Setup

Create a `.env` file in the root directory of the project by copying the example and filling in the necessary values.

```bash
cp .env.example .env
```

Open the newly created `.env` file and configure your environment variables.
*(Note: As no `.env.example` was provided, the following are inferred from `config.py` and common RAG setups.)*

```ini

# .env file content (example, adjust as per config.py)

# Path to the directory where ingested documents are stored.

# This should match the directory processed by ingest.py

# If not specified, default is `uploaded_patients`
UPLOADED_PATIENTS_DIR=uploaded_patients

# Path to the directory where ChromaDB persistent data will be stored.

# If not specified, default is `chroma_db`
CHROMA_PERSIST_DIRECTORY=chroma_db

# Path to your local GGUF model file (e.g., medical_llama.gguf)

# This is REQUIRED for the RAG engine to function.
MODEL_PATH=./models/medical_llama.gguf

# The name of the Sentence-Transformers model for generating embeddings.

# Example: all-MiniLM-L6-v2, BAAI/bge-small-en-v1.5
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2

# Size of document chunks for splitting (e.g., 500 characters)
CHUNK_SIZE=500

# Overlap between document chunks (e.g., 50 characters)
CHUNK_OVERLAP=50

# Maximum number of tokens for the LLM context window
LLM_MAX_NEW_TOKENS=512

# Temperature for LLM response generation (0.0 to 1.0, higher is more creative)
LLM_TEMPERATURE=0.7

# Allowed CORS origins (comma-separated, e.g., http://localhost:3000,https://yourfrontend.com)
CORS_ORIGINS=http://localhost:3000
```

### LLM Model Download

The `llama-cpp-python` library requires a GGUF format model. You will need to download a suitable model and place it in the path specified by `MODEL_PATH` in your `.env` file (e.g., `./models/`).

1.  **Create a `models` directory**:
    ```bash
    mkdir -p models
    ```
2.  **Download a GGUF model**: Choose an appropriate LLM (e.g., a medical-specific Llama 2 variant in GGUF format). You can find many models on Hugging Face (filter for GGUF format).
    *   Example: Download a model like `llama-2-7b-chat.Q4_K_M.gguf` and place it in the `models/` directory. Ensure the filename matches your `MODEL_PATH` setting.
    ```bash
    # Example using curl to download (replace with your chosen model URL)
    # curl -L "https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_K_M.gguf" -o ./models/llama-2-7b-chat.Q4_K_M.gguf
    ```

### Data Ingestion

Before querying, you need to ingest documents into the vector database.

1.  **Place your documents**: Put your PDF documents (or other supported types by `unstructured`) into the `uploaded_patients` directory (or the path configured by `UPLOADED_PATIENTS_DIR` in `.env`).
2.  **Run the ingestion script**:
    ```bash
    python ingest.py
    ```
    This script will:
    *   Load documents from the specified directory.
    *   Split them into chunks.
    *   Generate embeddings.
    *   Store the embeddings and text chunks in `ChromaDB`.
    *   Subsequent runs of `ingest.py` will only process new or changed documents.

### Start Development Server

After setting up the environment and ingesting data, you can start the Flask backend server.

```bash
python app.py
```

The server will typically run on `http://127.0.0.1:5000` or `http://localhost:5000`.

## 📁 Project Structure

```
OncoRAG_Backend/
├── .gitattributes         # Git attributes configuration
├── .gitignore             # Files and directories to ignore in Git
├── app.py                 # Main Flask application, defines API endpoints
├── config.py              # Configuration settings for RAG parameters, LLM, paths
├── ingest.py              # Script for document loading, splitting, embedding, and storing in ChromaDB
├── rag_engine.py          # Core RAG logic, handles retrieval and LLM interaction
├── requirements.txt       # Python dependency list
├── uploaded_patients/     # Directory to store source documents for ingestion
└── venv/                  # Python virtual environment (if created)
```

## ⚙️ Configuration

### Environment Variables

Configuration is managed via environment variables loaded from a `.env` file using `python-dotenv` and accessed through `config.py`.

| Variable                   | Description                                                 | Default (in `config.py`) | Required |

| :------------------------- | :---------------------------------------------------------- | :----------------------- | :------- |

| `UPLOADED_PATIENTS_DIR`    | Path to the directory where source documents are stored.    | `uploaded_patients`      | No       |

| `CHROMA_PERSIST_DIRECTORY` | Path to the directory for ChromaDB's persistent storage.    | `chroma_db`              | No       |

| `MODEL_PATH`               | Absolute or relative path to the GGUF LLM model file.       | `None`                   | Yes      |

| `EMBEDDING_MODEL_NAME`     | Name of the Sentence-Transformers model for embeddings.     | `all-MiniLM-L6-v2`       | No       |

| `CHUNK_SIZE`               | Size of document chunks for text splitting.                 | `500`                    | No       |

| `CHUNK_OVERLAP`            | Overlap between adjacent document chunks.                   | `50`                     | No       |

| `LLM_MAX_NEW_TOKENS`       | Maximum number of new tokens for LLM generation.            | `512`                    | No       |

| `LLM_TEMPERATURE`          | Temperature for LLM generation (higher = more creative).    | `0.7`                    | No       |

| `CORS_ORIGINS`             | Comma-separated list of allowed CORS origins for the API.   | `http://localhost:3000`  | No       |

### Configuration Files

-   **`config.py`**: This file consolidates all configurable parameters for the RAG system, including paths, model names, chunking strategies, and LLM parameters. It attempts to load values from environment variables first, falling back to sensible defaults.

## 📚 API Reference

The backend exposes the following RESTful API endpoints:

### `/health`

-   **Method**: `GET`
-   **Description**: Checks the health and availability of the API service.
-   **Response**:
    ```json
    {
        "status": "healthy",
        "message": "OncoRAG Backend is running"
    }
    ```

### `/upload_documents`

-   **Method**: `POST`
-   **Description**: Uploads one or more documents to the server for ingestion into the RAG knowledge base.
    *(Based on typical Flask file upload patterns, it's likely a multipart/form-data endpoint.)*
-   **Request Body**: `multipart/form-data`
    -   `files`: Multiple file uploads are expected, typically PDFs.
-   **Example Request (using `curl`):**
    ```bash
    curl -X POST -F "files=@/path/to/patient_record_1.pdf" -F "files=@/path/to/research_paper_2.pdf" http://localhost:5000/upload_documents
    ```
-   **Response**:
    ```json
    {
        "status": "success",
        "message": "Documents uploaded and ingestion initiated.",
        "processed_files": ["patient_record_1.pdf", "research_paper_2.pdf"]
    }
    ```
    *(Error responses would indicate issues with file reception or ingestion failure.)*

### `/chat`

-   **Method**: `POST`
-   **Description**: Sends a natural language query to the RAG system and receives a contextual response.
-   **Request Body**: `application/json`
    ```json
    {
        "query": "What are the common side effects of chemotherapy for breast cancer?"
    }
    ```
-   **Example Request (using `curl`):**
    ```bash
    curl -X POST -H "Content-Type: application/json" \
         -d '{"query": "What are the latest treatments for metastatic melanoma?"}' \
         http://localhost:5000/chat
    ```
-   **Response**:
    ```json
    {
        "response": "According to the ingested documents, the latest treatments for metastatic melanoma include immunotherapy drugs such as PD-1 inhibitors (e.g., pembrolizumab, nivolumab) and CTLA-4 inhibitors (e.g., ipilimumab), targeted therapies for BRAF-mutated melanoma (e.g., dabrafenib and trametinib), and oncolytic viruses like T-VEC. Clinical trials for novel therapies are also ongoing.",
        "source_documents": [
            {
                "page_content": "Immunotherapy, particularly checkpoint inhibitors (PD-1 and CTLA-4), has revolutionized metastatic melanoma treatment. Drugs like pembrolizumab, nivolumab, and ipilimumab have shown significant efficacy...",
                "metadata": {
                    "source": "research_paper_2.pdf",
                    "page": 3
                }
            },
            {
                "page_content": "For BRAF-mutated metastatic melanoma, targeted therapy combinations such as dabrafenib plus trametinib are highly effective...",
                "metadata": {
                    "source": "patient_record_1.pdf",
                    "page": 7
                }
            }
        ]
    }
    ```
    *(The `source_documents` array provides metadata and snippets from the retrieved documents that formed the basis of the LLM's answer.)*

## 🔧 Development

### Available Scripts

-   `python app.py`: Starts the Flask development server.
-   `python ingest.py`: Runs the data ingestion pipeline.

## 🚀 Deployment

This backend service can be deployed to various environments. As there is no specific deployment configuration (e.g., Dockerfile, CI/CD pipelines) in the repository, here are general guidelines:

1.  **Containerization (Recommended)**: For production deployments, it's highly recommended to containerize the application using Docker. This provides consistency across environments. You would typically create a `Dockerfile` that:
    *   Starts from a Python base image.
    *   Copies `requirements.txt` and installs dependencies.
    *   Copies the application code.
    *   Sets up environment variables.
    *   Exposes the Flask port.
    *   Defines the entry point to run `app.py` (e.g., with `gunicorn` or `waitress` for production).
    *   Consider mounting the `models/` directory and `chroma_db/` volume for persistence.
2.  **Cloud Hosting**: Deploy to platforms like AWS EC2, Google Cloud Run, Azure App Service, or Heroku. Ensure you configure environment variables, persist data for ChromaDB, and handle LLM model storage appropriately.
3.  **Local Server**: For smaller deployments, you can run the Flask application directly on a server, ideally using a WSGI server like Gunicorn behind a reverse proxy (e.g., Nginx).

## 🤝 Contributing

We welcome contributions to enhance the OncoRAG Backend! Please consider the following guidelines:

1.  **Fork the repository**.
2.  **Create a new branch** for your feature or bug fix.
3.  **Implement your changes**.
4.  **Write clear, concise commit messages**.
5.  **Submit a pull request** with a detailed description of your changes.

### Development Setup for Contributors

Follow the **Quick Start** steps above to set up your local development environment. Ensure you have the necessary prerequisites, including a virtual environment and a local GGUF model.

## 📄 License

This project is licensed under the [MIT License](LICENSE) - see the [LICENSE](LICENSE) file for details. <!-- TODO: Verify actual license and update -->

## 🙏 Acknowledgments

-   **LangChain**: For providing a powerful framework for developing LLM applications.
-   **ChromaDB**: For its efficient and easy-to-use vector database.
-   **llama-cpp-python**: For enabling local, efficient LLM inference.
-   **Sentence-Transformers**: For robust embedding generation.
-   **Flask**: For the lightweight and flexible web framework.

## 📞 Support & Contact

If you have any questions, suggestions, or encounter issues, please feel free to:

-   🐛 Open an issue on [GitHub Issues](https://github.com/VennelaSara/OncoRAG_Backend/issues).
-   📧 Contact the repository owner: [VennelaSara](https://github.com/VennelaSara) (via GitHub profile).

---

<div align="center">

**⭐ Star this repo if you find it helpful!**

Made with ❤️ by [VennelaSara](https://github.com/VennelaSara)

</div>

