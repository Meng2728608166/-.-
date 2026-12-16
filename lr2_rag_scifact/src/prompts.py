"""Prompt templates and the answer schema shared by all three modes."""
from __future__ import annotations

import json

SCHEMA_NAME = "verdict"

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "doc_id", "sentences"],
    "properties": {
        "label": {"enum": ["SUPPORT", "CONTRADICT", "NOINFO"]},
        "doc_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "sentences": {"type": "array", "items": {"type": "integer"}},
    },
}

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": SCHEMA_NAME, "strict": True, "schema": SCHEMA},
}

LABEL_DEFINITIONS = (
    "Label definitions:\n"
    "- SUPPORT: the provided documents contain evidence that the claim is true.\n"
    "- CONTRADICT: the provided documents contain evidence that the claim is false.\n"
    "- NOINFO: the provided documents do not contain evidence for or against the claim.\n"
)

RAG_INSTRUCTION = (
    "You are a scientific fact-checking assistant. Decide whether the claim below is "
    "supported or contradicted by the documents, or whether the documents contain no "
    "information about it. Use only the documents, not your own knowledge.\n\n"
)

LLM_ONLY_INSTRUCTION = (
    "You are a scientific fact-checking assistant. Decide whether the claim below is "
    "true (SUPPORT), false (CONTRADICT), or whether you cannot decide from your own "
    "knowledge (NOINFO). You may rely on your own knowledge; there are no documents.\n\n"
)

ORACLE_INSTRUCTION = (
    "You are a scientific fact-checking assistant. You are given the abstract of one "
    "scientific paper. Decide whether it supports or contradicts the claim below, or "
    "whether it contains no information about it. Use only the given abstract.\n\n"
)

OUTPUT_RULES = (
    "\nAnswer with a single JSON object and nothing else:\n"
    '{"label": "SUPPORT|CONTRADICT|NOINFO", "doc_id": "<document id or null>", '
    '"sentences": [<sentence numbers>]}\n'
    "For SUPPORT and CONTRADICT set doc_id to the identifier of the document that "
    "supports the verdict and sentences to the numbers of the sentences that contain "
    "the evidence. For NOINFO set doc_id to null and sentences to [].\n"
    "doc_id is the number only, exactly as printed in square brackets after "
    "\"doc_id=\", for example \"13734012\".\n"
)


def rag_parts(claim: str) -> tuple[str, str]:
    """Instruction + claim (preamble) and the output rules (tail) of a RAG prompt."""
    preamble = (
        RAG_INSTRUCTION
        + LABEL_DEFINITIONS
        + f"Claim: {claim}\n\n"
        + "Documents:\n"
    )
    return preamble, OUTPUT_RULES


def build_rag_prompt(claim: str, documents_block: str) -> list[dict]:
    preamble, tail = rag_parts(claim)
    return [{"role": "user", "content": preamble + documents_block + tail}]


def build_llm_only_prompt(claim: str) -> list[dict]:
    content = (
        LLM_ONLY_INSTRUCTION
        + LABEL_DEFINITIONS
        + f"Claim: {claim}\n"
        + OUTPUT_RULES
    )
    return [{"role": "user", "content": content}]


def build_oracle_prompt(claim: str, doc: dict, sentence_ids: list[int]) -> list[dict]:
    """Same document format as RAG, but with the gold sentences only."""
    lines = [f"[doc_id={doc['doc_id']}] Title: {doc['title'].strip()}"]
    for i in sentence_ids:
        if 0 <= i < len(doc["abstract"]):
            lines.append(f"[{i}] {doc['abstract'][i].strip()}")
    block = "\n".join(lines)
    content = (
        ORACLE_INSTRUCTION
        + LABEL_DEFINITIONS
        + f"Claim: {claim}\n\n"
        + "Documents:\n"
        + block
        + OUTPUT_RULES
    )
    return [{"role": "user", "content": content}]


def parse_answer(raw: str, passed: dict[str, set[int]], require_citation: bool = True) -> tuple[dict | None, str]:
    """Parse and validate the answer against the documents that were actually passed.

    In RAG and Oracle modes a SUPPORT/CONTRADICT answer must name a document that
    was in the prompt and sentences that were in that document. In LLM-only mode
    no document was passed at all, so the citation is not required and only the
    label is kept. Returns (answer, status); status is 'ok', 'invalid:<reason>' or
    'unparsed:<reason>'.
    """
    if raw is None or not raw.strip():
        return None, "unparsed:empty"
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None, "unparsed:no_json"
    try:
        obj = json.loads(text[start : end + 1])
    except Exception as exc:  # noqa: BLE001
        return None, f"unparsed:json_error:{type(exc).__name__}"
    if not isinstance(obj, dict):
        return None, "invalid:not_object"
    extra = set(obj) - {"label", "doc_id", "sentences"}
    if extra:
        return None, f"invalid:extra_fields:{sorted(extra)}"
    label = obj.get("label")
    if label not in {"SUPPORT", "CONTRADICT", "NOINFO"}:
        return None, f"invalid:label:{label}"
    doc_id = obj.get("doc_id")
    sentences = obj.get("sentences")
    if not isinstance(sentences, list) or any(not isinstance(s, int) or isinstance(s, bool) for s in sentences):
        return None, "invalid:sentences_type"
    if any(s < 0 for s in sentences):
        return None, "invalid:negative_sentence"
    if label == "NOINFO":
        if doc_id is not None and doc_id not in ("", "null"):
            return None, "invalid:noinfo_doc"
        return {"label": label, "doc_id": None, "sentences": []}, "ok"
    if not require_citation:
        return {"label": label, "doc_id": None, "sentences": []}, "ok"
    if isinstance(doc_id, str):
        # tolerate the form the model copies from the prompt ("doc 123", "doc_id=123")
        normalized = doc_id.strip().strip('"')
        for prefix in ("doc_id=", "doc_id:", "doc=", "doc ", "doc:", "#"):
            if normalized.lower().startswith(prefix):
                normalized = normalized[len(prefix) :]
                break
        doc_id = normalized.strip()
    if doc_id is None or str(doc_id) not in passed:
        return None, f"invalid:doc_not_passed:{doc_id}"
    allowed = passed[str(doc_id)]
    if not sentences:
        return None, "invalid:empty_sentences"
    if not set(sentences).issubset(allowed):
        return None, "invalid:sentence_not_passed"
    return {"label": label, "doc_id": str(doc_id), "sentences": sorted(set(sentences))}, "ok"
