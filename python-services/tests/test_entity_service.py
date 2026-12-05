import pytest

from app.services.entity_service import _parse
import app.services.entity_service as entity_service


def test_extracts_only_entities_present_in_text():
    text = "Laravel uses Eloquent ORM and MySQL."

    raw = {
        "entities": [
            {"name": "Laravel", "type": "METHOD"},
            {"name": "Eloquent ORM", "type": "METHOD"},
            {"name": "MySQL", "type": "DATASET"},
            {"name": "PostgreSQL", "type": "DATASET"},
        ],
        "relations": [],
    }

    entities, relations = _parse(raw, text)

    names = {entity["name"] for entity in entities}

    assert names == {"Laravel", "Eloquent ORM", "MySQL"}
    assert relations == []


def test_rejects_invalid_entity_types():
    text = "Laravel uses Eloquent ORM."

    raw = {
        "entities": [
            {"name": "Laravel", "type": "METHOD"},
            {"name": "Eloquent ORM", "type": "UNKNOWN"},
        ],
        "relations": [],
    }

    entities, _ = _parse(raw, text)

    assert [entity["name"] for entity in entities] == ["Laravel"]


def test_deduplicates_entities():
    text = "Laravel is a PHP framework."

    raw = {
        "entities": [
            {"name": "Laravel", "type": "METHOD"},
            {"name": "Laravel", "type": "METHOD"},
        ],
        "relations": [],
    }

    entities, _ = _parse(raw, text)

    assert len(entities) == 1


def test_accepts_only_relations_between_extracted_entities():
    text = "Laravel uses Eloquent ORM and MySQL."

    raw = {
        "entities": [
            {"name": "Laravel", "type": "METHOD"},
            {"name": "Eloquent ORM", "type": "METHOD"},
            {"name": "MySQL", "type": "DATASET"},
        ],
        "relations": [
            {
                "source": "Laravel",
                "target": "Eloquent ORM",
                "type": "USES",
            },
            {
                "source": "Laravel",
                "target": "PostgreSQL",
                "type": "USES",
            },
            {
                "source": "Laravel",
                "target": "MySQL",
                "type": "INVALID",
            },
        ],
    }

    entities, relations = _parse(raw, text)

    assert len(entities) == 3
    assert len(relations) == 1
    assert relations[0]["type"] == "USES"


def test_empty_model_output_returns_empty_results():
    entities, relations = _parse({}, "Laravel uses Eloquent ORM.")

    assert entities == []
    assert relations == []


def test_entity_keys_are_normalized():
    text = "Laravel Framework"

    raw = {
        "entities": [
            {"name": "Laravel   Framework", "type": "METHOD"},
        ],
        "relations": [],
    }

    entities, _ = _parse(raw, text)

    assert entities[0]["key"] == "METHOD:laravel framework"


def test_persist_batch_rejects_stale_generation(monkeypatch):
    from app.services import entity_service

    class Result:
        def consume(self):
            return self

        def single(self):
            return None

    class Tx:
        def __init__(self):
            self.calls = []

        def run(self, query, **kwargs):
            self.calls.append((query, kwargs))
            return Result()

    class Session:
        def __init__(self, tx):
            self.tx = tx

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute_write(self, callback):
            return callback(self.tx)

    tx = Tx()
    monkeypatch.setattr(entity_service, "ensure_schema", lambda: None)
    monkeypatch.setattr(
        entity_service, "get_driver",
        lambda: type("Driver", (), {"session": lambda self: Session(tx)})()
    )

    result = entity_service._persist_entity_batch(
        7, "old-generation",
        [{"key": "METHOD:bert", "name": "BERT", "type": "METHOD",
          "chunk_key": "7:0"}],
        [],
    )

    assert result is False
    assert len(tx.calls) == 2

    lock_query = tx.calls[0][0]
    generation_query = tx.calls[1][0]

    assert "MERGE (l:DocumentLock" in lock_query
    assert "d.generation = $generation" in generation_query

    # A stale generation must never reach entity/relation writes.
    assert not any(
        "MENTIONS" in query or "RELATED_TO" in query
        for query, _ in tx.calls
    )


def test_persist_batch_scopes_chunks_and_preserves_relation_provenance(monkeypatch):
    from app.services import entity_service

    class Result:
        def consume(self):
            return self

        def single(self):
            return {"id": 7}

    class Tx:
        def __init__(self):
            self.calls = []

        def run(self, query, **kwargs):
            self.calls.append((query, kwargs))
            return Result()

    class Session:
        def __init__(self, tx):
            self.tx = tx

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute_write(self, callback):
            return callback(self.tx)

    tx = Tx()
    monkeypatch.setattr(entity_service, "ensure_schema", lambda: None)
    monkeypatch.setattr(
        entity_service, "get_driver",
        lambda: type("Driver", (), {"session": lambda self: Session(tx)})()
    )

    mentions = [{
        "key": "METHOD:bert", "name": "BERT", "type": "METHOD",
        "chunk_key": "7:0",
    }]
    relations = [{
        "source": "METHOD:bert", "target": "DATASET:glue",
        "type": "EVALUATES_ON", "document_id": 7, "chunk_key": "7:0",
    }]

    result = entity_service._persist_entity_batch(
        7, "current-generation", mentions, relations
    )

    assert result is True
    assert len(tx.calls) == 4

    # Lock and generation validation must precede all writes.
    assert "MERGE (l:DocumentLock" in tx.calls[0][0]
    generation_query, generation_params = tx.calls[1]
    assert "d.generation = $generation" in generation_query
    assert generation_params["document_id"] == 7
    assert generation_params["generation"] == "current-generation"

    mention_query, mention_params = tx.calls[2]
    assert "MENTIONS" in mention_query

    assert "document_id: $document_id" in mention_query
    assert mention_params["document_id"] == 7

    relation_query, relation_params = tx.calls[3]
    assert "chunk_key: row.chunk_key" in relation_query
    assert relation_params["rows"] == relations


def test_extract_and_store_processes_chunks_independently(monkeypatch):
    monkeypatch.setenv("ENTITY_PERSIST_BATCH_CHUNKS", "2")
    monkeypatch.setattr(entity_service, "MIN_CHUNK_CHARS", 1)
    monkeypatch.setattr(entity_service, "is_bibliography", lambda *args: False)

    extracted = []
    persisted = []

    def fake_extract(text):
        extracted.append(text)
        name = "BERT" if "first" in text else "GLUE"
        entity_type = "METHOD" if name == "BERT" else "DATASET"
        return ([{
            "key": f"{entity_type}:{name.lower()}",
            "name": name,
            "type": entity_type,
        }], [])

    def fake_persist(document_id, generation, mentions, relations):
        persisted.append((document_id, generation, mentions, relations))
        return True

    monkeypatch.setattr(entity_service, "extract_from_chunk", fake_extract)
    monkeypatch.setattr(entity_service, "_persist_entity_batch", fake_persist)

    chunks = [
        {"text": "first chunk"},
        {"text": "second chunk"},
    ]

    result = entity_service.extract_and_store_entities(
        7, chunks, "generation-1"
    )

    assert extracted == ["first chunk", "second chunk"]
    non_empty_persists = [
        call for call in persisted if call[2] or call[3]
    ]
    assert len(non_empty_persists) == 1
    assert len(persisted) == 2  # One data flush and one final generation check.
    assert [row["name"] for row in non_empty_persists[0][2]] == ["BERT", "GLUE"]
    assert [row["chunk_key"] for row in non_empty_persists[0][2]] == ["7:0", "7:1"]
    assert result["mentions"] == 2
    assert result["entities"] == 2
    assert result["written_batches"] == 1
    assert result["status"] == "completed"


def test_cancellation_persists_pending_entities(monkeypatch):
    monkeypatch.setenv("ENTITY_PERSIST_BATCH_CHUNKS", "5")
    monkeypatch.setattr(entity_service, "MIN_CHUNK_CHARS", 1)
    monkeypatch.setattr(entity_service, "is_bibliography", lambda *args: False)

    persisted = []
    stop_checks = 0

    def fake_extract(text):
        return ([{
            "key": "METHOD:bert",
            "name": "BERT",
            "type": "METHOD",
        }], [])

    def fake_persist(document_id, generation, mentions, relations):
        persisted.append((document_id, generation, mentions, relations))
        return True

    def should_stop():
        nonlocal stop_checks
        stop_checks += 1
        return stop_checks == 2

    monkeypatch.setattr(entity_service, "extract_from_chunk", fake_extract)
    monkeypatch.setattr(entity_service, "_persist_entity_batch", fake_persist)

    result = entity_service.extract_and_store_entities(
        7,
        [{"text": "first chunk"}, {"text": "second chunk"}],
        "generation-1",
        should_stop=should_stop,
    )

    assert len(persisted) == 1
    assert [row["chunk_key"] for row in persisted[0][2]] == ["7:0"]
    assert result["mentions"] == 1
    assert result["written_batches"] == 1
    assert result["cancelled"] is True
    assert result["status"] == "cancelled"


def test_stale_generation_stops_extraction(monkeypatch):
    monkeypatch.setenv("ENTITY_PERSIST_BATCH_CHUNKS", "1")
    monkeypatch.setattr(entity_service, "MIN_CHUNK_CHARS", 1)
    monkeypatch.setattr(entity_service, "is_bibliography", lambda *args: False)

    extracted = []
    persist_calls = []

    def fake_extract(text):
        extracted.append(text)
        return ([{
            "key": "METHOD:bert",
            "name": "BERT",
            "type": "METHOD",
        }], [])

    def fake_persist(document_id, generation, mentions, relations):
        persist_calls.append((document_id, generation))
        return False

    monkeypatch.setattr(entity_service, "extract_from_chunk", fake_extract)
    monkeypatch.setattr(entity_service, "_persist_entity_batch", fake_persist)

    result = entity_service.extract_and_store_entities(
        7,
        [{"text": "first chunk"}, {"text": "second chunk"}],
        "old-generation",
    )

    assert extracted == ["first chunk"]
    assert persist_calls == [(7, "old-generation")]
    assert result["status"] == "stale"
    assert result["stale"] is True
    assert result["mentions"] == 0


def test_progress_callback_reports_batch_boundaries(monkeypatch):
    monkeypatch.setattr(entity_service, "_persist_entity_batch", lambda *args: True)
    monkeypatch.setenv("ENTITY_PERSIST_BATCH_CHUNKS", "2")
    monkeypatch.setattr(entity_service, "MIN_CHUNK_CHARS", 1)
    monkeypatch.setattr(entity_service, "is_bibliography", lambda *args: True)

    progress = []

    result = entity_service.extract_and_store_entities(
        7,
        [{"text": "first"}, {"text": "second"}, {"text": "third"}],
        "generation-1",
        on_progress=lambda current, total: progress.append((current, total)),
    )

    assert progress == [(0, 3), (2, 3), (3, 3)]
    assert result["skipped_chunks"] == 3
    assert result["status"] == "completed"


def test_llm_failure_counter_resets_after_success(monkeypatch):
    monkeypatch.setenv("ENTITY_PERSIST_BATCH_CHUNKS", "10")
    monkeypatch.setattr(entity_service, "MIN_CHUNK_CHARS", 1)
    monkeypatch.setattr(entity_service, "is_bibliography", lambda *args: False)

    calls = []
    persisted = []

    def fake_extract(text):
        calls.append(text)
        if text in {"first", "third"}:
            raise entity_service.llm_service.LLMError("temporary model failure")
        return ([{
            "key": "METHOD:bert",
            "name": "BERT",
            "type": "METHOD",
        }], [])

    def fake_persist(document_id, generation, mentions, relations):
        persisted.append((document_id, generation, mentions, relations))
        return True

    monkeypatch.setattr(entity_service, "extract_from_chunk", fake_extract)
    monkeypatch.setattr(entity_service, "_persist_entity_batch", fake_persist)

    result = entity_service.extract_and_store_entities(
        7,
        [{"text": "first"}, {"text": "second"}, {"text": "third"}],
        "generation-1",
    )

    assert calls == ["first", "second", "third"]
    assert result["failed_chunks"] == 2
    assert result["mentions"] == 1
    assert result["status"] == "completed"
    assert len(persisted) == 1
    assert [row["chunk_key"] for row in persisted[0][2]] == ["7:1"]


def test_consecutive_llm_failures_persist_pending_entities_before_raising(monkeypatch):
    monkeypatch.setenv("ENTITY_PERSIST_BATCH_CHUNKS", "10")
    monkeypatch.setattr(entity_service, "MIN_CHUNK_CHARS", 1)
    monkeypatch.setattr(entity_service, "is_bibliography", lambda *args: False)
    monkeypatch.setattr(entity_service, "MAX_CONSECUTIVE_LLM_FAILURES", 3)

    persisted = []

    def fake_extract(text):
        if text == "first":
            return ([{
                "key": "METHOD:bert",
                "name": "BERT",
                "type": "METHOD",
            }], [])
        raise entity_service.llm_service.LLMError("model unavailable")

    def fake_persist(document_id, generation, mentions, relations):
        persisted.append((document_id, generation, mentions, relations))
        return True

    monkeypatch.setattr(entity_service, "extract_from_chunk", fake_extract)
    monkeypatch.setattr(entity_service, "_persist_entity_batch", fake_persist)

    chunks = [
        {"text": "first"},
        {"text": "second"},
        {"text": "third"},
        {"text": "fourth"},
    ]

    with pytest.raises(entity_service.llm_service.LLMError, match="3 consecutive failures"):
        entity_service.extract_and_store_entities(7, chunks, "generation-1")

    assert len(persisted) == 1
    assert persisted[0][0:2] == (7, "generation-1")
    assert [row["chunk_key"] for row in persisted[0][2]] == ["7:0"]
    assert [row["name"] for row in persisted[0][2]] == ["BERT"]


def test_unexpected_extraction_error_is_not_silently_swallowed(monkeypatch):
    monkeypatch.setattr(entity_service, "MIN_CHUNK_CHARS", 1)
    monkeypatch.setattr(entity_service, "is_bibliography", lambda *args: False)

    def fake_extract(text):
        raise TypeError("unexpected programming error")

    monkeypatch.setattr(entity_service, "extract_from_chunk", fake_extract)

    with pytest.raises(TypeError, match="unexpected programming error"):
        entity_service.extract_and_store_entities(
            7,
            [{"text": "valid chunk"}],
            "generation-1",
        )



def test_cancellation_after_last_chunk_persists_pending_entities(monkeypatch):
    monkeypatch.setenv("ENTITY_PERSIST_BATCH_CHUNKS", "5")
    monkeypatch.setattr(entity_service, "MIN_CHUNK_CHARS", 1)
    monkeypatch.setattr(entity_service, "is_bibliography", lambda *args: False)

    persisted = []
    stop_checks = 0

    def fake_extract(text):
        return ([{
            "key": "METHOD:bert",
            "name": "BERT",
            "type": "METHOD",
        }], [])

    def fake_persist(document_id, generation, mentions, relations):
        persisted.append((document_id, generation, mentions, relations))
        return True

    def should_stop():
        nonlocal stop_checks
        stop_checks += 1
        return stop_checks == 3

    monkeypatch.setattr(entity_service, "extract_from_chunk", fake_extract)
    monkeypatch.setattr(entity_service, "_persist_entity_batch", fake_persist)

    result = entity_service.extract_and_store_entities(
        7,
        [{"text": "first chunk"}, {"text": "second chunk"}],
        "generation-1",
        should_stop=should_stop,
    )

    assert stop_checks == 3
    assert len(persisted) == 1
    assert [row["chunk_key"] for row in persisted[0][2]] == ["7:0", "7:1"]
    assert result["mentions"] == 2
    assert result["written_batches"] == 1
    assert result["cancelled"] is True
    assert result["status"] == "cancelled"
