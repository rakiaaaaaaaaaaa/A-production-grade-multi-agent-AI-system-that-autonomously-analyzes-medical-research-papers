# 🧬 MedGenAI — An Intelligent Multi-Agent Framework for Automated Medical Literature Analysis and Evidence-Based Clinical Research Synthesis

<p align="center">
  <strong>An agentic AI system for medical literature analysis, evidence synthesis, and clinical research question answering.</strong>
  <br/>
  Powered by LangGraph, Mistral AI, ChromaDB, and Retrieval-Augmented Generation (RAG).
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python" />
  <img src="https://img.shields.io/badge/Agent_Framework-LangGraph-green" />
  <img src="https://img.shields.io/badge/LLM-Mistral_AI-orange" />
  <img src="https://img.shields.io/badge/Vector_DB-ChromaDB-purple" />
  <img src="https://img.shields.io/badge/API-FastAPI-teal?logo=fastapi" />
  <img src="https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit" />
</p>

---

## 📌 Overview

**MedGenAI** is a multi-agent Generative AI system designed to automate medical literature analysis and evidence synthesis.

It retrieves scientific publications from PubMed, processes research documents, extracts structured clinical information, identifies relationships and contradictions between studies, and generates evidence-grounded answers to complex medical research questions.

Instead of relying on a single LLM call, MedGenAI orchestrates four specialized agents through a **LangGraph workflow**, where each agent performs a specific analytical task and contributes to a shared research context.

### 🎯 Main Objectives

- Automate the analysis of medical research publications.
- Extract structured clinical evidence using the PICO framework.
- Identify key findings, research methodologies, and reported outcomes.
- Compare findings across multiple scientific publications.
- Detect conflicting evidence and identify consensus.
- Generate traceable answers supported by scientific references.

---

# 🏗️ System Architecture

MedGenAI follows a modular architecture composed of five main layers:

1. **Data Acquisition:** Retrieves scientific publications from PubMed.
2. **Document Processing:** Extracts text, metadata, and semantic chunks from research papers.
3. **Knowledge Retrieval:** Converts document chunks into embeddings and stores them in ChromaDB.
4. **Agentic Reasoning:** Coordinates four specialized agents using LangGraph.
5. **Application Layer:** Exposes the system through FastAPI and Streamlit.

## 1. High-Level Architecture

```mermaid
flowchart TB
    U["👤 Researcher"] --> Q["Research Question"]

    subgraph DATA["Data Acquisition & Processing"]
        P["PubMed API"]
        PDF["PDF Processor"]
        CH["Text Extraction & Chunking"]
        P --> PDF --> CH
    end

    subgraph KB["Knowledge Base"]
        E["Sentence Transformers"]
        V["ChromaDB Vector Store"]
        CH --> E --> V
    end

    Q --> G["LangGraph Orchestrator"]
    V <--> G

    subgraph AGENTS["Multi-Agent Reasoning Pipeline"]
        A1["Agent 1: Document Intelligence"]
        A2["Agent 2: Research Analyst"]
        A3["Agent 3: Evidence Synthesis"]
        A4["Agent 4: Question Answering"]

        A1 --> A2 --> A3 --> A4
    end

    G --> A1
    A4 --> R["Structured Research Report"]
    R --> API["FastAPI"]
    R --> UI["Streamlit Dashboard"]
    API --> OUT["📄 Research Results"]
    UI --> OUT
```

## 2. Multi-Agent Workflow

Each agent has a dedicated responsibility and operates on a shared state managed by LangGraph.

```mermaid
flowchart TD
    START([Start]) --> INPUT["Research Question"]
    INPUT --> A1["🤖 Agent 1: Document Intelligence"]

    A1 --> RET["Semantic Retrieval"]
    RET --> A2["🤖 Agent 2: Research Analyst"]

    A2 --> PICO["PICO Extraction"]
    PICO --> FIND["Key Findings & Methodology"]

    FIND --> A3["🤖 Agent 3: Synthesis Agent"]
    A3 --> COMP["Cross-Paper Comparison"]
    COMP --> CON["Contradiction & Consensus Analysis"]

    CON --> A4["🤖 Agent 4: QA Agent"]
    A4 --> ANSWER["Evidence-Grounded Answer"]
    ANSWER --> CITE["Source Citations"]
    CITE --> END([Final Clinical Research Report])
```

### Agent Responsibilities

| Agent | Responsibility | Main Output |
|---|---|---|
| Agent 1 — Document Intelligence | Retrieves relevant papers and summarizes the document landscape. | Retrieved evidence and document summaries |
| Agent 2 — Research Analyst | Extracts PICO elements, methodologies, and findings. | Structured research analysis |
| Agent 3 — Synthesis Agent | Compares studies and identifies contradictions and consensus. | Cross-paper synthesis |
| Agent 4 — QA Agent | Generates answers grounded in retrieved evidence. | Final answer, citations, and confidence assessment |

---

# 🔄 Data Pipeline

The system transforms raw scientific publications into structured, searchable research knowledge.

```mermaid
flowchart LR
    A["PubMed Publications"] --> B["PDF Retrieval"]
    B --> C["Text Extraction"]
    C --> D["Document Chunking"]
    D --> E["Embedding Generation"]
    E --> F[("ChromaDB")]

    G["Research Question"] --> H["Semantic Search"]
    F --> H
    H --> I["Relevant Document Chunks"]
    I --> J["Multi-Agent Analysis"]
    J --> K["Evidence Synthesis"]
    K --> L["Cited Research Report"]
```

### Processing Stages

| Stage | Description | Technology |
|---|---|---|
| Acquisition | Retrieve publication records from PubMed. | Biopython Entrez |
| Extraction | Extract text from research PDFs. | PyMuPDF |
| Chunking | Divide documents into smaller text segments. | Custom processing |
| Embedding | Convert text segments into numerical vectors. | Sentence Transformers |
| Indexing | Store vectors and associated metadata. | ChromaDB |
| Retrieval | Find semantically relevant research evidence. | Vector similarity search |
| Reasoning | Analyze and synthesize retrieved evidence. | LangGraph + Mistral |

---

# 🧩 Data Schemas

A central component of MedGenAI is its structured data representation. The system needs to preserve relationships between research questions, publications, document chunks, extracted findings, and generated answers.

The following schemas describe the logical data model.

## 1. Shared Agent State

LangGraph uses a shared state to coordinate the agents. Each node reads the information it needs and contributes its results to the workflow.

### Logical Schema

```python
class ResearchState(TypedDict):
    query: str
    retrieved_documents: list
    document_summaries: list
    pico_analyses: list
    key_findings: list
    methodology_analyses: list
    synthesis: dict
    final_answer: str
    citations: list
    confidence: dict
    errors: list
```

### Field Explanation

| Field | Data Type | Purpose |
|---|---|---|
| `query` | String | Original research question. |
| `retrieved_documents` | List | Relevant document chunks retrieved from ChromaDB. |
| `document_summaries` | List | Summaries of retrieved publications. |
| `pico_analyses` | List | Structured PICO extractions. |
| `key_findings` | List | Important findings extracted from studies. |
| `methodology_analyses` | List | Study design, methods, and evaluation details. |
| `synthesis` | Dictionary | Cross-paper comparisons and evidence synthesis. |
| `final_answer` | String | Generated research response. |
| `citations` | List | References supporting the generated answer. |
| `confidence` | Dictionary | Confidence assessment and its rationale. |
| `errors` | List | Errors encountered during processing. |

**Why shared state matters:** It allows agents to build on previous results without repeatedly executing the entire pipeline. It also makes the workflow easier to inspect, debug, and extend.

## 2. Research Paper Schema

Each publication is represented as a structured document.

```json
{
  "paper_id": "PMID_12345678",
  "title": "Machine Learning Approaches for Endometriosis Diagnosis",
  "authors": ["Author A", "Author B"],
  "publication_year": 2024,
  "journal": "Example Medical Journal",
  "abstract": "Research abstract...",
  "doi": "10.xxxx/example",
  "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/12345678/",
  "source": "PubMed"
}
```

| Field | Description |
|---|---|
| `paper_id` | Unique publication identifier. |
| `title` | Publication title. |
| `authors` | List of authors. |
| `publication_year` | Year of publication. |
| `journal` | Journal name. |
| `abstract` | Abstract text. |
| `doi` | Digital Object Identifier, when available. |
| `pubmed_url` | Link to the PubMed record. |
| `source` | Publication source. |

## 3. Document Chunk Schema

Research papers are divided into smaller chunks before embedding and indexing.

```json
{
  "chunk_id": "chunk_001",
  "paper_id": "PMID_12345678",
  "content": "The study evaluated machine learning models...",
  "page_number": 4,
  "section": "Results",
  "embedding_model": "all-MiniLM-L6-v2"
}
```

Each chunk maintains a reference to its original publication.

This relationship supports source traceability and allows retrieved evidence to be associated with its originating paper.

## 4. PICO Extraction Schema

MedGenAI uses the PICO framework to structure clinical research questions and study characteristics.

```json
{
  "paper_id": "PMID_12345678",
  "population": "Women with suspected endometriosis",
  "intervention": "Machine learning-based diagnostic model",
  "comparison": "Conventional diagnostic approaches",
  "outcome": "Diagnostic accuracy",
  "study_design": "Observational study"
}
```

| Component | Meaning | Example |
|---|---|---|
| Population | Target population | Patients with suspected endometriosis |
| Intervention | Treatment, test, or method being evaluated | ML diagnostic model |
| Comparison | Alternative or control | Conventional diagnosis |
| Outcome | Measured result | AUC, sensitivity, specificity |

The extracted PICO information helps standardize study comparisons and organize clinical evidence.

## 5. Research Finding Schema

Key findings are represented as structured evidence.

```json
{
  "paper_id": "PMID_12345678",
  "finding": "The proposed model achieved strong diagnostic performance.",
  "method": "Random Forest",
  "metrics": {
    "auc": 0.91,
    "sensitivity": 0.87,
    "specificity": 0.89
  },
  "evidence_location": {
    "page": 5,
    "section": "Results"
  }
}
```

This schema makes it possible to compare reported findings across different publications.

**Important:** The numerical values above are illustrative, not results from an actual publication.

## 6. Final Research Report Schema

The QA agent transforms the previous analytical outputs into a structured response.

```json
{
  "research_question": "What are the most effective ML approaches for diagnosing endometriosis?",
  "executive_summary": "Summary of the available evidence...",
  "key_findings": [],
  "method_comparison": [],
  "contradictions": [],
  "consensus": [],
  "conclusion": "Evidence-based conclusion...",
  "citations": [
    {
      "paper_id": "PMID_12345678",
      "title": "Example publication",
      "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/12345678/",
      "evidence_location": "Page 5, Results"
    }
  ],
  "confidence": {
    "level": "High",
    "rationale": "Based on the quantity and consistency of retrieved evidence."
  }
}
```

---

# ✨ Key Features

- **Multi-agent orchestration:** Four specialized agents coordinated through LangGraph.
- **Semantic literature search:** Search medical research using ChromaDB and sentence-transformers.
- **PubMed integration:** Retrieve and ingest research publications automatically.
- **PICO extraction:** Structure clinical research questions and study characteristics.
- **Research methodology analysis:** Identify study designs, analytical approaches, and reported evaluation metrics.
- **Cross-paper synthesis:** Compare findings across multiple publications.
- **Contradiction detection:** Identify inconsistent results and conflicting evidence.
- **Evidence-grounded generation:** Generate answers based on retrieved research documents.
- **Source traceability:** Associate generated findings with their supporting publications.
- **Confidence assessment:** Provide a confidence level and rationale.
- **REST API:** FastAPI endpoints with synchronous and asynchronous processing.
- **Interactive dashboard:** Streamlit interface for exploring the research workflow.
- **Containerization:** Docker-based deployment.

---

# 📊 Example Use Case

**Research Question:**

> What are the most effective machine learning approaches for diagnosing endometriosis?

The system executes the following workflow:

1. Retrieves relevant research publications from PubMed.
2. Processes the available research documents.
3. Searches for relevant evidence using semantic similarity.
4. Extracts PICO information from the selected studies.
5. Identifies machine learning methods and reported evaluation metrics.
6. Compares approaches such as Random Forest, XGBoost, SVM, and neural networks.
7. Identifies agreements and contradictions between studies.
8. Generates a structured research report with source references.

### Expected Output Structure

| Section | Content |
|---|---|
| Executive Summary | Overview of the research evidence |
| Key Findings | Main findings from selected studies |
| Method Comparison | Comparison of ML algorithms |
| Contradictions | Conflicting findings across studies |
| Consensus | Consistent findings |
| Conclusion | Evidence-based synthesis |
| References | Supporting publications and links |
| Confidence | Assessment and rationale |

---

# 🚀 Getting Started

## Prerequisites

- Python 3.10+
- Conda or virtualenv
- Mistral AI API key
- Git

## 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/medgenai-clinical-assistant.git

cd medgenai-clinical-assistant
```

## 2. Create a Virtual Environment

```bash
conda create -n medgenai-env python=3.10

conda activate medgenai-env
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key_here
```

Get an API key from [Mistral AI Console](https://console.mistral.ai/).

## 5. Ingest Medical Publications

```bash
python ingest.py --source pubmed --query "endometriosis diagnosis machine learning" --max 10
```

This command retrieves publications and adds processed research documents to the knowledge base.

## 6. Start the FastAPI Server

```bash
uvicorn api:app --reload --port 8000
```

API documentation:

http://localhost:8000/docs

## 7. Start the Streamlit Dashboard

Open another terminal:

```bash
streamlit run app.py
```

Access the dashboard:

http://localhost:8501

---

# 🔌 REST API

MedGenAI exposes its functionality through a FastAPI interface.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | System status and knowledge base statistics |
| POST | `/analyze` | Execute the multi-agent research pipeline |
| GET | `/jobs/{id}` | Retrieve asynchronous job status |
| POST | `/ingest/pubmed` | Retrieve and ingest PubMed publications |
| GET | `/store/stats` | Get vector store statistics |
| DELETE | `/store/clear` | Clear the knowledge base |
| GET | `/docs` | Interactive API documentation |

### Example API Request

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What biomarkers are most predictive of endometriosis?"
  }'
```

---

# 🐳 Docker Deployment

Build the Docker image:

```bash
docker build -t medgenai .
```

Run the application:

```bash
docker run -p 8000:8000 --env-file .env medgenai
```

---

# 📁 Project Structure

```text
medgenai-clinical-assistant/
│
├── agents/
│   ├── __init__.py
│   ├── state.py
│   ├── document_agent.py
│   ├── research_analyst_agent.py
│   ├── synthesis_agent.py
│   └── qa_agent.py
│
├── utils/
│   ├── pdf_processor.py
│   ├── vector_store.py
│   └── pubmed_fetcher.py
│
├── data/
│   ├── papers/
│   └── chromadb/
│
├── graph.py
├── ingest.py
├── api.py
├── app.py
├── config.py
├── Dockerfile
├── requirements.txt
└── .env
```

### Core Modules

| Module | Responsibility |
|---|---|
| `agents/state.py` | Defines shared state for agent communication |
| `agents/document_agent.py` | Retrieves and analyzes relevant documents |
| `agents/research_analyst_agent.py` | Extracts PICO and research findings |
| `agents/synthesis_agent.py` | Performs cross-paper synthesis |
| `agents/qa_agent.py` | Generates evidence-grounded answers |
| `graph.py` | Defines the LangGraph workflow |
| `ingest.py` | Handles publication ingestion |
| `utils/pdf_processor.py` | PDF extraction and text chunking |
| `utils/vector_store.py` | Embedding and vector database operations |
| `utils/pubmed_fetcher.py` | PubMed API integration |
| `api.py` | FastAPI application |
| `app.py` | Streamlit dashboard |

---

# 🛠️ Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Agent Orchestration | LangGraph | Multi-agent workflow and state management |
| Generative AI | Mistral AI | Research analysis and text generation |
| Embeddings | Sentence Transformers | Semantic representation |
| Vector Database | ChromaDB | Research knowledge storage |
| Data Source | PubMed API | Scientific publications |
| PDF Processing | PyMuPDF | Document extraction |
| Backend | FastAPI | REST API |
| Frontend | Streamlit | Interactive dashboard |
| Deployment | Docker | Containerization |
| Configuration | python-dotenv | Environment management |

---

# 🧠 Engineering Decisions

### Why LangGraph?

LangGraph provides explicit graph-based orchestration and shared state management. It allows each specialized agent to perform a defined task while maintaining a common research context.

### Why ChromaDB?

ChromaDB supports persistent vector storage and metadata-based retrieval, making it suitable for maintaining a searchable research knowledge base.

### Why Sentence Transformers?

The `all-MiniLM-L6-v2` model generates local embeddings, reducing dependence on external embedding APIs and allowing document indexing without additional embedding API costs.

### Why PICO?

PICO is a widely used framework in evidence-based medicine. It structures clinical research questions into Population, Intervention, Comparison, and Outcome, facilitating consistent analysis across publications.

### Why Multi-Agent Architecture?

Medical literature analysis involves several distinct reasoning tasks. Separating document retrieval, research analysis, synthesis, and question answering makes the system modular and easier to evaluate.

---

# 🔮 Future Improvements

| Area | Proposed Enhancement |
|---|---|
| Retrieval | Cross-encoder reranking for better retrieval precision |
| Multimodal AI | Extract and analyze figures, tables, and medical images |
| Evidence Evaluation | Add RAGAS metrics for faithfulness and answer relevance |
| Agent Reliability | Add independent verification and evidence validation agents |
| Knowledge Graphs | Integrate Neo4j for medical entity and relationship reasoning |
| Data Sources | Integrate ClinicalTrials.gov, Europe PMC, and bioRxiv |
| Memory | Add persistent conversational memory |
| Evaluation | Build a benchmark for factual consistency and citation accuracy |
| Observability | Add agent tracing, latency monitoring, and execution logs |

---

# ⚠️ Medical Disclaimer

MedGenAI is an experimental research assistant designed for scientific literature analysis and educational purposes.

It is not a medical diagnostic system and does not provide medical advice. Generated content may contain inaccuracies, incomplete evidence, or unsupported interpretations.

All outputs must be independently verified against the original scientific publications and reviewed by qualified healthcare professionals before any clinical application.

---

<p align="center">
  <strong>MedGenAI — Connecting Medical Literature, Generative AI, and Evidence-Based Research.</strong>
</p>
