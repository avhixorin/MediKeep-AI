import json
import logging
import re
import typing

from pydantic import BaseModel

from app.schemas.document import EXTRACTION_SCHEMAS, DocumentType

logger = logging.getLogger(__name__)

CLASSIFICATION_PROMPT = """You are classifying a medical document into exactly one category.

Categories: PRESCRIPTION, BLOOD_REPORT, ECG_REPORT, XRAY_REPORT, SONOGRAPHY_REPORT, OTHER

Rules:
- PRESCRIPTION: a doctor's prescription listing medicines/dosages.
- BLOOD_REPORT: a laboratory blood test report with parameters/values.
- ECG_REPORT: an electrocardiogram report.
- XRAY_REPORT: an X-ray (radiograph) imaging report, e.g. a chest or limb X-ray.
- SONOGRAPHY_REPORT: an ultrasound/sonography imaging report (abdomen, pelvis, obstetric, thyroid, etc.) — this includes sonograms and ultrasonography reports, which use sound waves and are NOT X-rays.
- OTHER: anything that does not clearly match the above.
- If uncertain, choose OTHER rather than guessing.

Respond with ONLY the category name, nothing else.

Document text:
---
{text}
---"""


def build_classification_prompt(text: str) -> str:
    return CLASSIFICATION_PROMPT.format(text=text[:8000])


def parse_classification(raw: str) -> DocumentType:
    cleaned = raw.strip().upper()
    for doc_type in DocumentType:
        if doc_type.value in cleaned:
            return doc_type
    return DocumentType.OTHER


EXTRACTION_PROMPT = """Extract structured information from this {doc_type} document into JSON.

Your response MUST be a JSON object using EXACTLY this shape (the same keys,
nesting, and lists) — do not rename, add, or remove keys:
{skeleton}

CRITICAL RULES:
- Only extract information that is EXPLICITLY present in the text.
- If a field's value cannot be found in the text, set it to null. Do NOT guess, infer, or fabricate any value.
- Never invent dates, names, dosages, or numeric values that are not written in the text.
- For list fields, include one entry per item actually present in the text (e.g. one entry per lab parameter, per medicine).
- Respond with ONLY a single valid JSON object, no explanation, no markdown code fences.

Document text:
---
{text}
---"""


def _skeleton_for(model: type[BaseModel]) -> dict:
    """Builds a {field_name: "field_name"} example structure (recursing
    into nested models and list-of-model fields) so the prompt shows the
    LLM the exact key names to use at every level — a plain top-level
    field list isn't enough to stop it inventing its own names for nested
    objects, which otherwise silently drops real extracted data."""
    skeleton: dict[str, object] = {}
    for name, field in model.model_fields.items():
        annotation = field.annotation
        # Unwrap Optional[...]/X | None
        args = typing.get_args(annotation)
        inner = next((a for a in args if a is not type(None)), annotation) if args else annotation

        list_args = typing.get_args(inner) if typing.get_origin(inner) is list else None
        if list_args and isinstance(list_args[0], type) and issubclass(list_args[0], BaseModel):
            skeleton[name] = [_skeleton_for(list_args[0])]
        elif isinstance(inner, type) and issubclass(inner, BaseModel):
            skeleton[name] = _skeleton_for(inner)
        else:
            skeleton[name] = name
    return skeleton


def build_extraction_prompt(text: str, document_type: DocumentType) -> str:
    schema = EXTRACTION_SCHEMAS[document_type]
    skeleton = json.dumps(_skeleton_for(schema), indent=2)
    return EXTRACTION_PROMPT.format(doc_type=document_type.value, skeleton=skeleton, text=text[:12000])


def _strip_code_fences(raw: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)


def parse_extraction_json(raw: str, document_type: DocumentType) -> dict:
    """Parses the model's JSON response defensively; on any parse failure
    or validation error, degrades to an empty dict rather than raising —
    a classification/extraction hiccup should never fail the whole
    ingestion job (see orchestrator's soft-fail policy for these steps)."""
    schema = EXTRACTION_SCHEMAS[document_type]
    match = re.search(r"\{.*\}", _strip_code_fences(raw), re.DOTALL)
    if not match:
        logger.warning("Extraction response contained no JSON object for %s", document_type)
        return {}
    try:
        parsed = json.loads(match.group(0))
        validated = schema(**{k: v for k, v in parsed.items() if k in schema.model_fields})
        return validated.model_dump(exclude_none=True)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Extraction JSON did not match %s schema: %s", document_type, exc)
        return {}
