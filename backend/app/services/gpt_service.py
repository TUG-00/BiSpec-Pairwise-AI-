import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from backend.app.services.rag_service import build_evidence_context


ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")

MODEL = os.getenv("OPENAI_MODEL", "gpt-6")


def interpret_pair(cancer, target_a, target_b):

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Configure it in the backend .env file."
        )

    retrieved = build_evidence_context(
        cancer,
        target_a,
        target_b
    )

    if not retrieved["found"]:
        return {
            "success": False,
            "message": "No evidence available for this target pair."
        }

    client = OpenAI(api_key=api_key)

    instructions = """
You are the scientific evidence interpretation assistant
for the BiSpec Pairwise AI research project.

Your task is to explain bispecific antibody target-pair
evidence using ONLY the supplied retrieved evidence.

Rules:

1. Never invent experimental findings, statistics, or citations.
2. Explain target activity and normal-tissue expression separately.
3. Explain co-expression using the supplied cell counts and percentages.
4. Explain STRING scores as functional associations, not proof of
   physical binding.
5. RNA co-expression does not prove protein co-localization,
   cell-surface accessibility, or successful bispecific binding.
6. Normal-tissue RNA and IHC evidence do not establish clinical safety.
7. Clearly identify missing or unavailable evidence.
8. Never describe the model ranking as a probability.
9. Do not claim clinical efficacy or safety.
10. State that this is a research-support interpretation.

Use these headings:

- Pair overview
- Target A evidence
- Target B evidence
- Pairwise co-expression
- Normal-tissue evidence
- Evidence limitations
- Overall research interpretation
"""

    response = client.responses.create(
        model=MODEL,
        instructions=instructions,
        input=(
            "Interpret this retrieved evidence for the selected "
            "cancer and target pair:\n\n"
            + retrieved["context"]
        )
    )

    return {
        "success": True,
        "cancer": cancer,
        "pair_id": retrieved["evidence"]["pair_id"],
        "model": MODEL,
        "interpretation": response.output_text,
        "evidence_source": "BSPAI processed biological evidence",
        "evidence_groups_used": len(
            retrieved["evidence"]["pair_evidence"]
        )
    }