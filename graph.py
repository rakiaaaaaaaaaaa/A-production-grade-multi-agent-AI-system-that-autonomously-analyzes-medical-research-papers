"""
LangGraph orchestration — connects all 4 agents into
a multi-agent pipeline with shared state.
"""
from langgraph.graph import StateGraph, END
from agents.state import AgentState
from agents.document_agent import document_intelligence_agent
from agents.research_analyst_agent import research_analyst_agent
from agents.synthesis_agent import synthesis_agent
from agents.qa_agent import qa_agent


def should_continue(state: AgentState) -> str:
    """Route to next agent or end based on state."""
    if state.get("error") and not state.get("retrieved_chunks"):
        return "end"
    return "continue"


def build_graph():
    """Build and compile the multi-agent LangGraph pipeline."""

    # Initialize graph with shared state
    graph = StateGraph(AgentState)

    # Add all 4 agent nodes
    graph.add_node("document_agent", document_intelligence_agent)
    graph.add_node("research_analyst", research_analyst_agent)
    graph.add_node("synthesis_agent", synthesis_agent)
    graph.add_node("qa_agent", qa_agent)

    # Define the flow
    graph.set_entry_point("document_agent")

    # Document agent → check if we have results
    graph.add_conditional_edges(
        "document_agent",
        should_continue,
        {
            "continue": "research_analyst",
            "end": END
        }
    )

    # Linear flow for remaining agents
    graph.add_edge("research_analyst", "synthesis_agent")
    graph.add_edge("synthesis_agent", "qa_agent")
    graph.add_edge("qa_agent", END)

    return graph.compile()


def run_pipeline(query: str) -> AgentState:
    """Run the full multi-agent pipeline for a query."""

    print(f"\n{'='*60}")
    print(f"🚀 MedGenAI Pipeline Starting")
    print(f"📋 Query: {query}")
    print(f"{'='*60}")

    # Initialize state
    initial_state: AgentState = {
        "query": query,
        "paper_sources": [],
        "retrieved_chunks": [],
        "document_summary": "",
        "key_findings": [],
        "methodology": "",
        "pico_framework": {},
        "synthesis": "",
        "contradictions": [],
        "consensus_points": [],
        "final_answer": "",
        "citations": [],
        "confidence": "",
        "error": None,
        "steps_completed": []
    }

    # Build and run graph
    app = build_graph()
    final_state = app.invoke(initial_state)

    print(f"\n{'='*60}")
    print(f"✅ Pipeline Complete")
    print(f"📊 Steps completed: {final_state.get('steps_completed', [])}")
    print(f"🎯 Confidence: {final_state.get('confidence', 'N/A')}")
    print(f"{'='*60}\n")

    return final_state


if __name__ == "__main__":
    result = run_pipeline(
        "What are the most effective machine learning approaches "
        "for diagnosing endometriosis from genomic data?"
    )

    print("\n📋 FINAL ANSWER:")
    print(result["final_answer"])

    print("\n📚 CITATIONS:")
    for i, citation in enumerate(result["citations"], 1):
        print(f"  [{i}] {citation['title']} — {citation['source']}")