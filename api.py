"""
FastAPI REST API for MedGenAI.
Exposes the multi-agent pipeline via HTTP endpoints.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn
import uuid
import time
from datetime import datetime

from graph import run_pipeline
from utils.vector_store import VectorStore
from utils.pubmed_fetcher import PubMedFetcher
from ingest import ingest_pubmed
from config import API_HOST, API_PORT

# ── App setup ────────────────────────────────────────────────────────
app = FastAPI(
    title="MedGenAI Clinical Research Assistant",
    description="""
    A multi-agent AI system for autonomous medical research analysis.
    Powered by LangGraph, Mistral AI, ChromaDB and RAG.
    """,
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory job store ───────────────────────────────────────────────
jobs: Dict[str, Any] = {}

# ── Request schemas ───────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    async_mode: bool = False

class PubMedIngestRequest(BaseModel):
    query: str
    max_results: int = 10

# ── Background task ───────────────────────────────────────────────────
def run_pipeline_job(job_id: str, query: str):
    """Run pipeline in background and store result."""
    try:
        jobs[job_id]["status"] = "running"
        result = run_pipeline(query)
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = {
            "final_answer": result.get("final_answer", ""),
            "key_findings": result.get("key_findings", []),
            "synthesis": result.get("synthesis", ""),
            "contradictions": result.get("contradictions", []),
            "consensus_points": result.get("consensus_points", []),
            "citations": result.get("citations", []),
            "confidence": result.get("confidence", ""),
            "pico_framework": result.get("pico_framework", {}),
            "steps_completed": result.get("steps_completed", []),
            "document_summary": result.get("document_summary", "")
        }
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)

# ── Endpoints ─────────────────────────────────────────────────────────
@app.get("/", tags=["General"])
def root():
    return {
        "name": "MedGenAI Clinical Research Assistant",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "online"
    }

@app.get("/health", tags=["General"])
def health():
    store = VectorStore()
    stats = store.get_stats()
    return {
        "status": "healthy",
        "vector_store": stats,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/analyze", tags=["Analysis"])
def analyze(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Run the full multi-agent pipeline on a medical query.
    Use async_mode=true for long queries.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if request.async_mode:
        job_id = str(uuid.uuid4())
        jobs[job_id] = {
            "status": "queued",
            "query": request.query,
            "created_at": datetime.now().isoformat(),
            "result": None,
            "error": None
        }
        background_tasks.add_task(run_pipeline_job, job_id, request.query)
        return {
            "job_id": job_id,
            "status": "queued",
            "message": f"Job queued. Poll /jobs/{job_id} for results."
        }

    # Synchronous mode
    try:
        start = time.time()
        result = run_pipeline(request.query)
        elapsed = round(time.time() - start, 2)

        return {
            "query": request.query,
            "final_answer": result.get("final_answer", ""),
            "key_findings": result.get("key_findings", []),
            "synthesis": result.get("synthesis", ""),
            "contradictions": result.get("contradictions", []),
            "consensus_points": result.get("consensus_points", []),
            "citations": result.get("citations", []),
            "confidence": result.get("confidence", ""),
            "pico_framework": result.get("pico_framework", {}),
            "steps_completed": result.get("steps_completed", []),
            "document_summary": result.get("document_summary", ""),
            "processing_time_seconds": elapsed
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/jobs/{job_id}", tags=["Analysis"])
def get_job(job_id: str):
    """Poll the status of an async analysis job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]

@app.post("/ingest/pubmed", tags=["Ingestion"])
def ingest_pubmed_endpoint(request: PubMedIngestRequest):
    """Fetch and ingest papers from PubMed."""
    try:
        ingest_pubmed(request.query, request.max_results)
        store = VectorStore()
        stats = store.get_stats()
        return {
            "message": f"Successfully ingested papers for: {request.query}",
            "vector_store_stats": stats
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/store/stats", tags=["Knowledge Base"])
def store_stats():
    """Get vector store statistics."""
    store = VectorStore()
    return store.get_stats()

@app.delete("/store/clear", tags=["Knowledge Base"])
def clear_store():
    """Clear all documents from the vector store."""
    store = VectorStore()
    store.clear()
    return {"message": "Vector store cleared successfully"}

if __name__ == "__main__":
    uvicorn.run(app, host=API_HOST, port=API_PORT)