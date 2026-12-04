"""
Streamlit dashboard for MedGenAI Clinical Research Assistant.
"""
import streamlit as st
import requests
import json
import time
from datetime import datetime

st.set_page_config(
    page_title="MedGenAI — Clinical Research Assistant",
    page_icon="🧬",
    layout="wide"
)

API_URL = "http://localhost:8000"

# ── Header ────────────────────────────────────────────────────────────
st.title("🧬 MedGenAI — Clinical Research Assistant")
st.markdown(
    "A **multi-agent AI system** that autonomously analyzes medical "
    "research papers and answers clinical questions with full "
    "source traceability. Powered by **LangGraph**, **Mistral AI** "
    "and **ChromaDB**."
)

# ── API health check ──────────────────────────────────────────────────
try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    col1, col2, col3 = st.columns(3)
    col1.metric("API Status", "🟢 Online")
    col2.metric("Documents in KB", health["vector_store"]["total_chunks"])
    col3.metric("Collection", health["vector_store"]["collection_name"])
except:
    st.error("❌ API offline. Run: `uvicorn api:app --reload --port 8000`")
    st.stop()

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🔬 Research Analysis",
    "📥 Knowledge Base",
    "🏗️ Architecture"
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 — Main analysis interface
# ════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Ask a Clinical Research Question")

    # Example queries
    st.markdown("**Example queries:**")
    examples = [
        "What are the most effective ML approaches for diagnosing endometriosis?",
        "What biomarkers are associated with endometriosis diagnosis?",
        "How accurate are machine learning models for genomic disease diagnosis?",
        "What are the main challenges in clinical AI model validation?"
    ]
    cols = st.columns(2)
    for i, example in enumerate(examples):
        if cols[i % 2].button(example, key=f"ex_{i}"):
            st.session_state["query_input"] = example

    # Query input
    query = st.text_area(
        "Your research question",
        value=st.session_state.get("query_input", ""),
        height=80,
        placeholder="e.g. What are the most effective approaches for diagnosing endometriosis using genomic data?"
    )

    if st.button("🚀 Run Analysis", type="primary", disabled=not query.strip()):
        with st.spinner("Running multi-agent pipeline... (this takes ~30 seconds)"):
            try:
                start = time.time()
                response = requests.post(
                    f"{API_URL}/analyze",
                    json={"query": query, "async_mode": False},
                    timeout=120
                )
                elapsed = round(time.time() - start, 2)
                result = response.json()

                if response.status_code != 200:
                    st.error(f"Error: {result.get('detail', 'Unknown error')}")
                else:
                    st.success(f"✅ Analysis complete in {elapsed} seconds")

                    # ── Agent pipeline visualization ──────────────────
                    st.subheader("🤖 Agent Pipeline")
                    steps = result.get("steps_completed", [])
                    agent_cols = st.columns(4)
                    agent_names = {
                        "document_agent": "📄 Document\nIntelligence",
                        "research_analyst": "🔍 Research\nAnalyst",
                        "synthesis_agent": "⚗️ Synthesis",
                        "qa_agent": "💬 QA Agent"
                    }
                    for i, (key, name) in enumerate(agent_names.items()):
                        status = "✅" if key in steps else "⏳"
                        agent_cols[i].metric(name, status)

                    st.divider()

                    # ── Document summary ──────────────────────────────
                    with st.expander("📚 Document Landscape", expanded=False):
                        st.markdown(result.get("document_summary", ""))

                    # ── PICO Framework ────────────────────────────────
                    pico = result.get("pico_framework", {})
                    if pico:
                        st.subheader("🎯 PICO Framework")
                        p1, p2, p3, p4 = st.columns(4)
                        p1.info(f"**Population**\n\n{pico.get('population', 'N/A')}")
                        p2.info(f"**Intervention**\n\n{pico.get('intervention', 'N/A')}")
                        p3.info(f"**Comparison**\n\n{pico.get('comparison', 'N/A')}")
                        p4.info(f"**Outcome**\n\n{pico.get('outcome', 'N/A')}")

                    # ── Key findings ──────────────────────────────────
                    findings = result.get("key_findings", [])
                    if findings:
                        st.subheader("🔑 Key Findings")
                        for i, finding in enumerate(findings, 1):
                            st.markdown(f"**{i}.** {finding}")

                    # ── Synthesis ─────────────────────────────────────
                    synthesis = result.get("synthesis", "")
                    if synthesis:
                        st.subheader("⚗️ Research Synthesis")
                        st.markdown(synthesis)

                    # ── Contradictions & Consensus ────────────────────
                    col_a, col_b = st.columns(2)
                    with col_a:
                        contradictions = result.get("contradictions", [])
                        if contradictions:
                            st.subheader("⚠️ Contradictions")
                            for c in contradictions:
                                st.warning(c)

                    with col_b:
                        consensus = result.get("consensus_points", [])
                        if consensus:
                            st.subheader("✅ Consensus Points")
                            for c in consensus:
                                st.success(c)

                    # ── Final answer ──────────────────────────────────
                    st.subheader("💬 Final Answer")
                    confidence = result.get("confidence", "")
                    conf_color = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(confidence, "⚪")
                    st.markdown(f"**Confidence:** {conf_color} {confidence}")
                    st.markdown(result.get("final_answer", ""))

                    # ── Citations ─────────────────────────────────────
                    citations = result.get("citations", [])
                    if citations:
                        st.subheader("📚 Sources")
                        for i, cite in enumerate(citations, 1):
                            url = cite.get("url", "")
                            title = cite.get("title", cite.get("source", "Unknown"))
                            author = cite.get("author", "Unknown")
                            if url.startswith("http"):
                                st.markdown(f"**[{i}]** [{title}]({url}) — {author}")
                            else:
                                st.markdown(f"**[{i}]** {title} — {author}")

            except requests.exceptions.Timeout:
                st.error("Request timed out. Try a simpler query.")
            except Exception as e:
                st.error(f"Error: {e}")

# ════════════════════════════════════════════════════════════════════
# TAB 2 — Knowledge base management
# ════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("📥 Knowledge Base Management")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔬 Add PubMed Papers")
        pubmed_query = st.text_input(
            "PubMed search query",
            value="endometriosis machine learning diagnosis"
        )
        max_results = st.slider("Number of papers", 5, 50, 10)

        if st.button("📥 Fetch & Ingest", type="primary"):
            with st.spinner("Fetching from PubMed..."):
                try:
                    response = requests.post(
                        f"{API_URL}/ingest/pubmed",
                        json={"query": pubmed_query, "max_results": max_results},
                        timeout=60
                    )
                    result = response.json()
                    st.success(result.get("message", "Done!"))
                    stats = result.get("vector_store_stats", {})
                    st.metric("Total chunks in KB", stats.get("total_chunks", 0))
                except Exception as e:
                    st.error(f"Error: {e}")

    with col2:
        st.markdown("### 📊 Current Stats")
        try:
            stats = requests.get(f"{API_URL}/store/stats", timeout=5).json()
            st.metric("Total chunks", stats.get("total_chunks", 0))
            st.metric("Collection", stats.get("collection_name", "N/A"))
            st.metric("Embedding model", stats.get("embedding_model", "N/A"))
        except:
            st.warning("Could not load stats")

        st.markdown("### 🗑️ Clear Knowledge Base")
        if st.button("Clear all documents", type="secondary"):
            if st.session_state.get("confirm_clear"):
                requests.delete(f"{API_URL}/store/clear")
                st.success("Knowledge base cleared")
                st.session_state["confirm_clear"] = False
            else:
                st.session_state["confirm_clear"] = True
                st.warning("Click again to confirm deletion")

# ════════════════════════════════════════════════════════════════════
# TAB 3 — Architecture
# ════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("🏗️ System Architecture")
    st.markdown("""User Query
                ↓
                ┌─────────────────────────────────────────────┐
                │         LangGraph Multi-Agent Pipeline      │
                │                                             │
                │  🤖 Agent 1: Document Intelligence          │
                │     ChromaDB semantic search                 │
                │     sentence-transformers embeddings         │
                │              ↓                               │
                │  🤖 Agent 2: Research Analyst               │
                │     PICO framework extraction                │
                │     Key findings identification              │
                │              ↓                               │
                │  🤖 Agent 3: Synthesis                      │
                │     Cross-paper comparison                   │
                │     Contradictions & consensus               │
                │              ↓                               │
                │  🤖 Agent 4: QA Agent                       │
                │     Evidence-grounded answer                 │
                │     Full source citations                    │
                │     Confidence assessment                    │
                └─────────────────────────────────────────────┘
                ↓
                Structured Report + Citations""")
    
    st.markdown("### 🛠️ Tech Stack")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **Orchestration**
        - LangGraph
        - LangChain

        **LLM**
        - Mistral AI
        """)
    with col2:
        st.markdown("""
        **Vector Store**
        - ChromaDB
        - sentence-transformers

        **Data**
        - PubMed API
        - PyMuPDF
        """)
    with col3:
        st.markdown("""
        **Serving**
        - FastAPI
        - Streamlit
        - Docker
        """)

st.divider()
st.markdown(
    "Built with LangGraph, Mistral AI, ChromaDB & Streamlit · "
    "[GitHub](https://github.com/HatimOMp/medgenai-clinical-assistant)"
)