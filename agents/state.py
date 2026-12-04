from typing import TypedDict, List, Optional, Dict, Any
from langgraph.graph import MessagesState


class AgentState(TypedDict):
    """
    Shared state passed between all agents in the graph.
    Every agent reads from and writes to this state.
    """
    # Input
    query: str
    paper_sources: List[str]

    # Document Intelligence Agent output
    retrieved_chunks: List[Dict[str, Any]]
    document_summary: str

    # Research Analyst Agent output
    key_findings: List[str]
    methodology: str
    pico_framework: Dict[str, str]

    # Synthesis Agent output
    synthesis: str
    contradictions: List[str]
    consensus_points: List[str]

    # QA Agent output
    final_answer: str
    citations: List[Dict[str, Any]]
    confidence: str

    # Metadata
    error: Optional[str]
    steps_completed: List[str]