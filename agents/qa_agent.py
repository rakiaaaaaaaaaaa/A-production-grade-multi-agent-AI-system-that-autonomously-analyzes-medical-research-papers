"""
Agent 4 — QA Agent
Answers the user's question with full source citations
and confidence assessment.
"""
from agents.state import AgentState
from mistralai import Mistral
from config import MISTRAL_API_KEY, LLM_MODEL

client = Mistral(api_key=MISTRAL_API_KEY)


def qa_agent(state: AgentState) -> AgentState:
    """
    Produces the final answer to the user's query with:
    - Direct answer grounded in the retrieved evidence
    - Full source citations
    - Confidence level assessment
    """
    print("\n🤖 Agent 4: QA Agent running...")

    query = state["query"]
    synthesis = state.get("synthesis", "")
    findings = state.get("key_findings", [])
    chunks = state.get("retrieved_chunks", [])
    pico = state.get("pico_framework", {})
    consensus = state.get("consensus_points", [])

    # Build citations from chunks
    citations = []
    seen = set()
    for chunk in chunks:
        source = chunk["metadata"]["source"]
        if source not in seen:
            seen.add(source)
            citations.append({
                "title": chunk["metadata"]["title"],
                "source": source,
                "page": chunk["metadata"]["page"],
                "author": chunk["metadata"].get("author", "Unknown"),
                "url": chunk["metadata"].get("filepath", "")
            })

    context = f"""
Synthesis: {synthesis}

Key Findings:
{chr(10).join([f'- {f}' for f in findings])}

Consensus Points:
{chr(10).join([f'- {c}' for c in consensus])}

PICO Framework:
- Population: {pico.get('population', 'N/A')}
- Intervention: {pico.get('intervention', 'N/A')}
- Comparison: {pico.get('comparison', 'N/A')}
- Outcome: {pico.get('outcome', 'N/A')}
"""

    try:
        response = client.chat.complete(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": """You are a clinical AI assistant providing 
                    evidence-based answers to medical research questions. 
                    Always ground your answers in the provided evidence. 
                    Flag uncertainty clearly. Never fabricate information.
                    End every answer with a disclaimer that this is for 
                    research purposes only and not medical advice."""
                },
                {
                    "role": "user",
                    "content": f"""Question: {query}

Evidence base:
{context}

Provide a comprehensive, well-structured answer that:
1. Directly addresses the question
2. References specific findings from the evidence
3. Acknowledges any limitations or contradictions
4. Rates your confidence: High / Medium / Low based on evidence quality

Format your response clearly with sections."""
                }
            ]
        )

        answer = response.choices[0].message.content

        # Assess confidence based on evidence quality
        confidence = "High" if len(findings) >= 3 and synthesis else \
                     "Medium" if len(findings) >= 1 else "Low"

        print(f"✅ Agent 4 complete — answer generated (confidence: {confidence})")

        return {
            **state,
            "final_answer": answer,
            "citations": citations,
            "confidence": confidence,
            "steps_completed": state.get("steps_completed", []) + ["qa_agent"]
        }

    except Exception as e:
        print(f"❌ Agent 4 error: {e}")
        return {
            **state,
            "final_answer": f"Error generating answer: {e}",
            "citations": citations,
            "confidence": "Low",
            "error": str(e),
            "steps_completed": state.get("steps_completed", []) + ["qa_agent"]
        }