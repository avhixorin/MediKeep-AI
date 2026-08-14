from enum import Enum

from app.providers.chat_types import ChatMessage
from app.providers.factory import get_llm_provider

_INTENT_PROMPT = """Classify this question into exactly one category:

RECORD_QUERY: asks about specific medical record content (reports, prescriptions, results, "my latest X", comparisons between records).
PATIENT_QUERY: asks about the patient's own identity/profile/documents-uploaded-count, not clinical content.
DOCTOR_QUERY: asks "who is my doctor" / about the doctor's identity, not clinical content.
COMPLEX: a multi-step question requiring retrieving and comparing/analyzing multiple records.
PLATFORM_QUERY: asks how to use the app itself (uploading, connecting, what a status means) — not about any patient's medical data.

Respond with ONLY the category name.

Question: {query}"""


class Intent(str, Enum):
    RECORD_QUERY = "RECORD_QUERY"
    PATIENT_QUERY = "PATIENT_QUERY"
    DOCTOR_QUERY = "DOCTOR_QUERY"
    COMPLEX = "COMPLEX"
    PLATFORM_QUERY = "PLATFORM_QUERY"


async def classify_intent(query: str) -> Intent:
    completion = await get_llm_provider().chat([ChatMessage(role="user", content=_INTENT_PROMPT.format(query=query))])
    raw = (completion.text or "").strip().upper()
    for intent in Intent:
        if intent.value in raw:
            return intent
    return Intent.RECORD_QUERY
