"""
Agent 1 — Document Intelligence Agent
Retrieves relevant chunks from ChromaDB and summarizes the document landscape.
"""
from utils.vector_store import VectorStore
from agents.state import AgentState
from mistralai import Mistral
from config import MISTRAL_API_KEY, LLM_MODEL
import os

client = Mistral(api_key=MISTRAL_API_KEY)
store = VectorStore()


def document_intelligence_agent(state: AgentState) -> AgentState:
    """
    Retrieves the most relevant chunks for the query
    and produces a high-level document landscape summary.
    """
    print("\n🤖 Agent 1: Document Intelligence Agent running...")
    query = state["query"]

    try:
        # Retrieve relevant chunks
        chunks = store.search(query, top_k=8)

        if not chunks:
            return {
                **state,
                "retrieved_chunks": [],
                "document_summary": "No relevant documents found in the knowledge base.",
                "error": "No documents found",
                "steps_completed": state.get("steps_completed", []) + ["document_agent"]
            }

        # Format context for LLM
        context = "\n\n".join([
            f"[Source: {c['metadata']['title']} | Page {c['metadata']['page']}]\n{c['text']}"
            for c in chunks
        ])

        # Generate document landscape summary
        response = client.chat.complete(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": """You are a medical research document analyst. 
                    Your role is to analyze retrieved medical literature chunks 
                    and provide a concise overview of what documents are available 
                    and what topics they cover. Be precise and scientific."""
                },
                {
                    "role": "user",
                    "content": f"""Query: {query}

Retrieved document chunks:
{context}

Provide a brief overview (3-4 sentences) of:
1. What documents/papers are available
2. What medical topics they cover
3. How relevant they are to the query"""
                }
            ]
        )

        summary = response.choices[0].message.content
        print(f"✅ Agent 1 complete — {len(chunks)} chunks retrieved")

        return {
            **state,
            "retrieved_chunks": chunks,
            "document_summary": summary,
            "steps_completed": state.get("steps_completed", []) + ["document_agent"]
        }

    except Exception as e:
        print(f"❌ Agent 1 error: {e}")
        return {
            **state,
            "retrieved_chunks": [],
            "document_summary": "",
            "error": str(e),
            "steps_completed": state.get("steps_completed", []) + ["document_agent"]
        }