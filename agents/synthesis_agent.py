"""
Agent 3 — Synthesis Agent
Synthesizes findings across multiple papers,
identifies contradictions and consensus points.
"""
from agents.state import AgentState
from mistralai import Mistral
from config import MISTRAL_API_KEY, LLM_MODEL
import json
import re

client = Mistral(api_key=MISTRAL_API_KEY)


def synthesis_agent(state: AgentState) -> AgentState:
    """
    Takes key findings and produces:
    - A structured synthesis across papers
    - Identified contradictions
    - Consensus points
    """
    print("\n🤖 Agent 3: Synthesis Agent running...")

    findings = state.get("key_findings", [])
    methodology = state.get("methodology", "")
    pico = state.get("pico_framework", {})
    query = state["query"]

    if not findings:
        return {
            **state,
            "synthesis": "Insufficient findings for synthesis.",
            "contradictions": [],
            "consensus_points": [],
            "steps_completed": state.get("steps_completed", []) + ["synthesis_agent"]
        }

    try:
        response = client.chat.complete(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": """You are a senior clinical researcher specializing 
                    in systematic reviews and meta-analyses. Your role is to synthesize 
                    findings from multiple studies, identify where they agree or 
                    contradict each other, and produce a clear clinical summary.
                    Always respond in valid JSON only."""
                },
                {
                    "role": "user",
                    "content": f"""Synthesize the following research findings for: "{query}"

Key Findings:
{json.dumps(findings, indent=2)}

Methodology: {methodology}

PICO Framework:
{json.dumps(pico, indent=2)}

Return a JSON object with exactly these keys:
{{
    "synthesis": "A comprehensive 3-4 paragraph synthesis of all findings",
    "contradictions": ["contradiction 1", "contradiction 2"],
    "consensus_points": ["consensus 1", "consensus 2", "consensus 3"]
}}"""
                }
            ]
        )

        raw = response.choices[0].message.content
        raw = re.sub(r'```json|```', '', raw).strip()
        parsed = json.loads(raw)

        print(f"✅ Agent 3 complete — synthesis generated")

        return {
            **state,
            "synthesis": parsed.get("synthesis", ""),
            "contradictions": parsed.get("contradictions", []),
            "consensus_points": parsed.get("consensus_points", []),
            "steps_completed": state.get("steps_completed", []) + ["synthesis_agent"]
        }

    except Exception as e:
        print(f"❌ Agent 3 error: {e}")
        return {
            **state,
            "synthesis": "",
            "contradictions": [],
            "consensus_points": [],
            "error": str(e),
            "steps_completed": state.get("steps_completed", []) + ["synthesis_agent"]
        }