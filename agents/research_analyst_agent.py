"""
Agent 2 — Research Analyst Agent
Extracts structured clinical insights using the PICO framework.
"""
from agents.state import AgentState
from mistralai import Mistral
from config import MISTRAL_API_KEY, LLM_MODEL
import json
import re

client = Mistral(api_key=MISTRAL_API_KEY)


def research_analyst_agent(state: AgentState) -> AgentState:
    """
    Analyzes retrieved chunks and extracts:
    - Key findings
    - Methodology used
    - PICO framework (Population, Intervention, Comparison, Outcome)
    """
    print("\n🤖 Agent 2: Research Analyst Agent running...")

    chunks = state.get("retrieved_chunks", [])
    query = state["query"]

    if not chunks:
        return {
            **state,
            "key_findings": [],
            "methodology": "No documents available for analysis.",
            "pico_framework": {},
            "steps_completed": state.get("steps_completed", []) + ["research_analyst"]
        }

    context = "\n\n".join([
        f"[{c['metadata']['title']} | Page {c['metadata']['page']}]\n{c['text']}"
        for c in chunks[:6]
    ])

    try:
        response = client.chat.complete(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": """You are a clinical research analyst expert in 
                    evidence-based medicine. Extract structured information from 
                    medical literature using the PICO framework. 
                    Always respond in valid JSON only, no markdown."""
                },
                {
                    "role": "user",
                    "content": f"""Analyze these medical research excerpts for the query: "{query}"

{context}

Return a JSON object with exactly these keys:
{{
    "key_findings": ["finding 1", "finding 2", "finding 3"],
    "methodology": "description of methods used in the studies",
    "pico": {{
        "population": "who was studied",
        "intervention": "what intervention or approach was used",
        "comparison": "what was compared against",
        "outcome": "what outcomes were measured"
    }}
}}"""
                }
            ]
        )

        raw = response.choices[0].message.content
        # Clean JSON
        raw = re.sub(r'```json|```', '', raw).strip()
        parsed = json.loads(raw)

        print(f"✅ Agent 2 complete — {len(parsed.get('key_findings', []))} findings extracted")

        return {
            **state,
            "key_findings": parsed.get("key_findings", []),
            "methodology": parsed.get("methodology", ""),
            "pico_framework": parsed.get("pico", {}),
            "steps_completed": state.get("steps_completed", []) + ["research_analyst"]
        }

    except Exception as e:
        print(f"❌ Agent 2 error: {e}")
        return {
            **state,
            "key_findings": [],
            "methodology": "",
            "pico_framework": {},
            "error": str(e),
            "steps_completed": state.get("steps_completed", []) + ["research_analyst"]
        }