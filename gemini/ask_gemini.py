"""
CivicPulse — natural-language decision support over the ward risk data.

Lets a ward officer type a question like:
    "Which 3 wards should get a drainage crew first tomorrow morning?"
and get a grounded answer, instead of reading a spreadsheet.

Uses Gemini via the Vertex AI SDK (Gemini Enterprise / Agent-ready) so it can
later be wired into the Gemini Enterprise Agent Platform as a tool-calling
agent that also files the work order automatically.

Requires: pip install google-cloud-aiplatform --break-system-packages
"""
import os

import vertexai
from vertexai.generative_models import GenerativeModel

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "genai-civicpulse-hackathon")
REGION = os.environ.get("GOOGLE_CLOUD_REGION", "asia-south1")

SYSTEM_PROMPT = """You are a civic operations assistant for Vadodara Municipal
Corporation. You are given a table of ward-level complaint statistics
(risk index, open complaint count, average priority, waterlogging share).
Answer the officer's question using ONLY the data provided. Be specific:
name wards, give numbers, and recommend a concrete action (which crew to
dispatch, and in what order). If the data doesn't support an answer, say so.
"""


def ask_gemini(question: str, ward_data_context: str) -> str:
    vertexai.init(project=PROJECT_ID, location=REGION)
    model = GenerativeModel("gemini-2.5-flash", system_instruction=[SYSTEM_PROMPT])

    prompt = f"""Ward risk data (top rows):
{ward_data_context}

Officer's question: {question}
"""
    response = model.generate_content(prompt)
    return response.text


if __name__ == "__main__":
    sample_context = (
        "ward,open_complaints,avg_priority,ward_risk_index,waterlogging_share\n"
        "Manjalpur,10873,52.4,61.9,0.29\n"
        "Makarpura,10737,52.5,61.5,0.28\n"
        "Karelibaug,10618,52.4,61.3,0.29\n"
    )
    print(ask_gemini(
        "Which ward needs a drainage crew dispatched first tomorrow, and why?",
        sample_context,
    ))
