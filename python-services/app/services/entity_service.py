"""
Entity and relation extraction -> Neo4j.

One LLM call per chunk extracts entities (methods, datasets, metrics, concepts, authors)
and relations between them. Entities are keyed by (type, normalized name) and shared
across documents, so a metric mentioned in two papers becomes ONE node that links both.
"""
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.services import llm_service
from app.services.graph_service import chunk_key, ensure_schema, get_driver, lock_document_tx
from app.services.retrieval_service import is_bibliography

logger = logging.getLogger(__name__)

ENTITY_TYPES = {"METHOD", "DATASET", "METRIC", "CONCEPT", "AUTHOR"}
RELATION_TYPES = {"USES", "EXTENDS", "COMPARES_TO", "EVALUATES_ON", "MEASURED_BY"}

MIN_CHUNK_CHARS = int(os.getenv("ENTITY_MIN_CHUNK_CHARS", 150))
MAX_CHUNK_CHARS = 2000
MAX_ENTITIES_PER_CHUNK = 8
# Stop (and report) after this many model failures in a row instead of grinding through every chunk.
MAX_CONSECUTIVE_LLM_FAILURES = int(os.getenv("ENTITY_MAX_LLM_FAILURES", 3))
MAX_RELATIONS_PER_CHUNK = 6

# Entity calls can use a smaller/faster model than answering (e.g. ENTITY_MODEL=qwen2.5:3b).
ENTITY_MODEL = os.getenv("ENTITY_MODEL") or None
ENTITY_LLM_TIMEOUT = int(os.getenv("ENTITY_LLM_TIMEOUT", 300))  # a slow chunk should not fail at 180s
ENTITY_MAX_TOKENS = int(os.getenv("ENTITY_MAX_TOKENS", 512))    # the JSON answer is short


def normalize(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def _entity_key(etype: str, name: str) -> str:
    return f"{etype}:{normalize(name)}"


PROMPT = """Extract a small knowledge graph from this passage of an academic paper.

Entity types: METHOD, DATASET, METRIC, CONCEPT, AUTHOR.
Relation types: USES, EXTENDS, COMPARES_TO, EVALUATES_ON, MEASURED_BY.

Rules:
- Only include entities explicitly named in the passage. Do not infer.
- Use the shortest canonical name (e.g. "BERT", not "the BERT model").
- Relations may only connect entities you listed. At most {max_e} entities and {max_r} relations.
- If nothing qualifies, return empty lists.

Return JSON only:
{{"entities": [{{"name": "...", "type": "..."}}],
  "relations": [{{"source": "...", "target": "...", "type": "..."}}]}}

Passage:
{text}"""


def _parse(raw: Dict[str, Any], text: str) -> Tuple[List[dict], List[dict]]:
    """Validate LLM output: whitelist types, drop names not literally in the passage
    (cheap hallucination guard), dedupe, cap sizes."""
    haystack = normalize(text)
    entities: Dict[str, dict] = {}

    for item in raw.get("entities") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        etype = str(item.get("type", "")).strip().upper()
        if etype not in ENTITY_TYPES or not (2 <= len(name) <= 80):
            continue
        if normalize(name) not in haystack:
            continue
        key = _entity_key(etype, name)
        entities.setdefault(key, {"key": key, "name": name, "type": etype})
        if len(entities) >= MAX_ENTITIES_PER_CHUNK:
            break

    by_name = {normalize(e["name"]): e["key"] for e in entities.values()}
    relations: List[dict] = []
    for item in raw.get("relations") or []:
        if not isinstance(item, dict):
            continue
        rtype = str(item.get("type", "")).strip().upper()
        src = by_name.get(normalize(str(item.get("source", ""))))
        dst = by_name.get(normalize(str(item.get("target", ""))))
        if rtype in RELATION_TYPES and src and dst and src != dst:
            relations.append({"source": src, "target": dst, "type": rtype})
        if len(relations) >= MAX_RELATIONS_PER_CHUNK:
            break

    return list(entities.values()), relations


def extract_from_chunk(text: str) -> Tuple[List[dict], List[dict]]:
    text = (text or "")[:MAX_CHUNK_CHARS]
    if len(text) < MIN_CHUNK_CHARS:
        return [], []
    raw = llm_service.chat_json(
        [{"role": "user", "content": PROMPT.format(
            text=text, max_e=MAX_ENTITIES_PER_CHUNK, max_r=MAX_RELATIONS_PER_CHUNK)}],
        default={},
        strict=True,  # a dead model must raise, not look like "no entities found"
        model=ENTITY_MODEL,
        max_tokens=ENTITY_MAX_TOKENS,
        timeout=ENTITY_LLM_TIMEOUT,
        raise_on_invalid_json=True,
    )
    return _parse(raw, text)



def _persist_entity_batch(
    document_id: int,
    generation: str,
    mention_rows: List[dict],
    relation_rows: List[dict],
) -> bool:
    """Persist one batch only while the document still has the expected generation."""
    ensure_schema()

    def write(tx):
        # Acquire the same per-document lock used by graph replacement/deletion.
        lock_document_tx(tx, document_id)
        current = tx.run(
            """
            MATCH (d:Document {id: $document_id})
            WHERE d.generation = $generation
            RETURN d.id AS id
            """,
            document_id=document_id,
            generation=generation,
        ).single()
        if current is None:
            return False

        if mention_rows:
            tx.run(
                """
                UNWIND $rows AS row
                MATCH (c:Chunk {key: row.chunk_key, document_id: $document_id})
                MERGE (e:Entity {key: row.key})
                  ON CREATE SET e.name = row.name, e.type = row.type
                MERGE (c)-[:MENTIONS]->(e)
                """,
                rows=mention_rows,
                document_id=document_id,
            )
        if relation_rows:
            tx.run(
                """
                UNWIND $rows AS row
                MATCH (a:Entity {key: row.source})
                MATCH (b:Entity {key: row.target})
                MERGE (a)-[:RELATED_TO {
                    type: row.type,
                    document_id: row.document_id,
                    chunk_key: row.chunk_key
                }]->(b)
                """,
                rows=relation_rows,
            )
        return True

    with get_driver().session() as session:
        return session.execute_write(write)


def extract_and_store_entities(
    document_id: int,
    chunks: List[dict],
    generation: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Extract entities with source validation and persist recoverable batches."""
    document_id = int(document_id)
    batch_size = max(1, int(os.getenv("ENTITY_PERSIST_BATCH_CHUNKS", "5")))
    mention_rows: List[dict] = []
    relation_rows: List[dict] = []
    mention_count = 0
    relation_count = 0
    entity_keys = set()
    failed_chunks = 0
    skipped_chunks = 0
    written_batches = 0
    consecutive_failures = 0

    def flush() -> bool:
        nonlocal mention_rows, relation_rows
        nonlocal mention_count, relation_count, written_batches

        has_rows = bool(mention_rows or relation_rows)

        if not _persist_entity_batch(
            document_id,
            generation,
            mention_rows,
            relation_rows,
        ):
            return False

        if not has_rows:
            return True

        mention_count += len(mention_rows)
        relation_count += len(relation_rows)
        entity_keys.update(row["key"] for row in mention_rows)
        written_batches += 1

        mention_rows = []
        relation_rows = []

        return True

    def stats(**extra):
        result = {
            "mentions": mention_count,
            "relations": relation_count,
            "entities": len(entity_keys),
            "failed_chunks": failed_chunks,
            "skipped_chunks": skipped_chunks,
            "written_batches": written_batches,
        }
        result.update(extra)
        return result

    for idx, chunk in enumerate(chunks):
        if should_stop and should_stop():
            if not flush():
                return stats(status="stale", stale=True)
            logger.info(
                f"Entity extraction for document {document_id} cancelled at chunk {idx}"
            )
            return stats(cancelled=True, status="cancelled")

        if on_progress and idx % 5 == 0:
            on_progress(idx, len(chunks))

        text = (chunk.get("text") or "")[:MAX_CHUNK_CHARS]
        if len(text) < MIN_CHUNK_CHARS:
            skipped_chunks += 1
        elif is_bibliography(chunk.get("headings"), text):
            skipped_chunks += 1
        else:
            try:
                entities, relations = extract_from_chunk(text)
                consecutive_failures = 0
                ck = chunk_key(document_id, idx)
                mention_rows.extend({"chunk_key": ck, **entity} for entity in entities)
                relation_rows.extend(
                    {"chunk_key": ck, "document_id": document_id, **relation}
                    for relation in relations
                )
            except llm_service.LLMError as exc:
                failed_chunks += 1
                consecutive_failures += 1
                logger.warning(
                    f"Entity extraction: model call failed for chunk {idx}: {exc}"
                )
                if consecutive_failures >= MAX_CONSECUTIVE_LLM_FAILURES:
                    if not flush():
                        return stats(status="stale", stale=True)
                    raise llm_service.LLMError(
                        "Language model unavailable: entity extraction stopped after "
                        f"{consecutive_failures} consecutive failures ({exc})"
                    ) from exc

        if (idx + 1) % batch_size == 0:
            if not flush():
                logger.info(
                    f"Entity extraction for document {document_id} stopped: generation changed"
                )
                return stats(status="stale", stale=True)
            if on_progress:
                on_progress(idx + 1, len(chunks))
            logger.info(
                f"Entity extraction: {idx + 1}/{len(chunks)} chunks; "
                f"{written_batches} batches persisted"
            )

    if should_stop and should_stop():
        if not flush():
            return stats(status="stale", stale=True)
        logger.info(
            f"Entity extraction for document {document_id} cancelled after final chunk"
        )
        return stats(cancelled=True, status="cancelled")

    if not flush():
        return stats(status="stale", stale=True)
    if on_progress:
        on_progress(len(chunks), len(chunks))
    logger.info(f"Entities stored for document {document_id}: {stats()}")
    return stats(status="completed")