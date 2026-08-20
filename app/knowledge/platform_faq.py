"""A small, curated, non-clinical knowledge base for platform questions
("how do I upload a record?"). Deliberately kept as plain in-memory data,
structurally separate from Pinecone — there is no shared store a filtering
bug could ever leak medical records through. Simple keyword scoring is
enough for a handful of entries; no embedding model call needed."""

FAQ_ENTRIES = [
    {
        "id": "upload-record",
        "keywords": ["upload", "add", "record", "document", "file", "attach"],
        "answer": (
            "To upload a record: go to Records, select the connected doctor or patient you want to "
            "share it with, then use the upload area on that connection's records page to add a PDF, "
            "PNG, or JPEG file. The system automatically classifies the document type and extracts key "
            "details in the background — you'll see its status change from Pending to Processing to "
            "Completed."
        ),
    },
    {
        "id": "connect-doctor",
        "keywords": ["connect", "doctor", "patient", "link", "add", "appointment"],
        "answer": (
            "You become clinically connected to a doctor once you have a scheduled appointment together. "
            "After that, you'll see each other in your Records section and can share documents."
        ),
    },
    {
        "id": "processing-status",
        "keywords": ["pending", "processing", "failed", "status", "stuck", "retry"],
        "answer": (
            "Pending means a record is queued; Processing means it's being read and classified; Completed "
            "means it's ready and searchable; Failed means something went wrong (e.g. an unreadable file) — "
            "you can retry a failed record from its card, up to a few attempts."
        ),
    },
    {
        "id": "ask-ai",
        "keywords": ["ask", "ai", "chat", "assistant", "question"],
        "answer": (
            "Ask AI lets you ask questions about the records shared on a specific connection, such as "
            "summarizing a report or comparing two results over time. It only answers from records you're "
            "actually authorized to see, and it will say so plainly if it can't find enough information "
            "rather than guessing."
        ),
    },
    {
        "id": "document-types",
        "keywords": ["type", "prescription", "blood", "ecg", "xray", "x-ray", "sono", "ultrasound", "classify"],
        "answer": (
            "Uploaded documents are automatically classified into one of: Prescription, Blood Report, "
            "ECG Report, X-Ray Report, Sonography Report, or Other, based on their content — you don't "
            "need to tag them yourself."
        ),
    },
]


def _score(entry: dict, query: str) -> int:
    query_lower = query.lower()
    return sum(1 for kw in entry["keywords"] if kw in query_lower)


def search(query: str, *, top_n: int = 2) -> list[dict]:
    scored = [(entry, _score(entry, query)) for entry in FAQ_ENTRIES]
    relevant = [entry for entry, score in scored if score > 0]
    relevant.sort(key=lambda e: _score(e, query), reverse=True)
    return relevant[:top_n]
