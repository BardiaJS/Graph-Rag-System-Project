import pytest

from app import jobs
from app import document_processor
from app.services import (
    document_service,
    embedding_service,
    figure_service,
    graph_service,
)


@pytest.fixture(autouse=True)
def mock_document_operation_lock(monkeypatch):
    class FakeLock:
        def __init__(self):
            self.acquired = False

        def acquire(self):
            self.acquired = True
            return True

        def release(self):
            assert self.acquired
            self.acquired = False

    def fake_lock(name, **kwargs):
        assert name.startswith("graphrag:document:operation:")
        assert kwargs["timeout"] == jobs.DOCUMENT_OPERATION_LOCK_TTL
        assert kwargs["blocking_timeout"] == 5
        return FakeLock()

    monkeypatch.setattr(jobs.redis_conn, "lock", fake_lock)
    monkeypatch.setattr(
        jobs.redis_conn,
        "get",
        lambda key: b"test-token"
        if key == jobs.document_job_token_key(7)
        else None,
    )


def test_process_document_job_success(monkeypatch, tmp_path):
    calls = []

    chunks = [
        {"text": "First chunk", "headings": ["Introduction"]},
        {"text": "Second chunk", "headings": ["Conclusion"]},
    ]
    figures = [{"figure_index": 0, "caption": "Example figure"}]

    class FakeProcessor:
        def __init__(self, file_path):
            calls.append(("processor_init", file_path))

        def ocr_plan(self):
            calls.append(("ocr_plan",))
            return {"use_ocr": False, "kind": "digital", "pages_total": 2}

        def docling_service(self):
            calls.append(("docling_service",))
            return "# Test document"

        def chunking_service(self):
            calls.append(("chunking_service",))
            return chunks

        def figures_service(self, output_dir):
            calls.append(("figures_service", output_dir))
            return figures

    markdown_file = tmp_path / "document.md"

    monkeypatch.setattr(document_processor, "DocumentProcessor", FakeProcessor)
    monkeypatch.setattr(
        document_service,
        "markdown_path",
        lambda document_id: markdown_file,
    )
    monkeypatch.setattr(
        document_service,
        "purge_qdrant",
        lambda document_id: calls.append(("purge_qdrant", document_id)),
    )
    monkeypatch.setattr(
        embedding_service,
        "upload_chunks",
        lambda chunks, user_id, document_id: (
            calls.append(("upload_chunks", document_id, user_id))
            or len(chunks)
        ),
    )
    monkeypatch.setattr(
        figure_service,
        "figure_dir",
        lambda document_id: tmp_path / f"figures-{document_id}",
    )
    monkeypatch.setattr(
        figure_service,
        "purge_figure_files",
        lambda document_id: calls.append(("purge_figure_files", document_id)),
    )
    monkeypatch.setattr(
        figure_service,
        "store_figures",
        lambda document_id, figures, chunks, generation: (
            calls.append(("store_figures", document_id, generation))
            or {"figures": 1, "links": 1, "unlinked": 0}
        ),
    )
    monkeypatch.setattr(
        graph_service,
        "build_graph",
        lambda **kwargs: (
            calls.append(("build_graph", kwargs["document_id"]))
            or "test-generation"
        ),
    )
    monkeypatch.setattr(
        jobs,
        "enqueue_entities",
        lambda document_id, generation: (
            calls.append(("enqueue_entities", document_id, generation))
            or {"status": "queued", "job_id": "entity-test"}
        ),
    )
    monkeypatch.setattr(jobs, "_cancel_entity_work", lambda document_id: None)
    monkeypatch.setattr(jobs, "_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "_debug", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "ENABLE_ENTITY_EXTRACTION", True)

    result = jobs.process_document_job(
        document_id=7,
        file_path="/fake/document.pdf",
        user_id="1",
        run_token="test-token",
        session_id="1",
    )

    assert markdown_file.read_text(encoding="utf-8") == "# Test document"
    assert result["document_id"] == 7
    assert result["chunks"] == 2
    assert result["qdrant_points"] == 2
    assert result["figures"] == {"figures": 1, "links": 1, "unlinked": 0}
    assert result["entities"]["status"] == "queued"
    assert result["figure_error"] is None
    assert result["entity_error"] is None

    names = [call[0] for call in calls]
    assert names.index("purge_qdrant") < names.index("upload_chunks")
    assert names.index("upload_chunks") < names.index("build_graph")
    assert names.index("build_graph") < names.index("store_figures")
    assert names.index("store_figures") < names.index("enqueue_entities")


def test_process_document_job_stops_when_qdrant_purge_fails(monkeypatch, tmp_path):

    calls = []

    class FakeProcessor:
        def __init__(self, file_path):
            pass

        def ocr_plan(self):
            return {"use_ocr": False, "kind": "digital", "pages_total": 1}

        def docling_service(self):
            return "# Test"

        def chunking_service(self):
            return [{"text": "Test chunk"}]

        def figures_service(self, output_dir):
            return []

    def fail_purge(document_id):
        calls.append("purge_qdrant")
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(document_processor, "DocumentProcessor", FakeProcessor)
    monkeypatch.setattr(document_service, "markdown_path", lambda _: tmp_path / "test.md")
    monkeypatch.setattr(document_service, "purge_qdrant", fail_purge)
    monkeypatch.setattr(figure_service, "figure_dir", lambda _: tmp_path / "figures")
    monkeypatch.setattr(figure_service, "purge_figure_files", lambda _: None)
    monkeypatch.setattr(embedding_service, "upload_chunks", lambda **kwargs: calls.append("upload"))
    monkeypatch.setattr(graph_service, "build_graph", lambda **kwargs: calls.append("graph"))
    monkeypatch.setattr(jobs, "_cancel_entity_work", lambda _: None)
    monkeypatch.setattr(jobs, "_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "_debug", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        jobs.process_document_job(7, "/fake.pdf", "1", "test-token")

    assert calls == ["purge_qdrant"]


def test_process_document_job_stops_when_chunk_upload_fails(monkeypatch, tmp_path):

    calls = []

    class FakeProcessor:
        def __init__(self, file_path):
            pass

        def ocr_plan(self):
            return {"use_ocr": False, "kind": "digital", "pages_total": 1}

        def docling_service(self):
            return "# Test"

        def chunking_service(self):
            return [{"text": "Test chunk"}]

        def figures_service(self, output_dir):
            return []

    def fail_upload(chunks, user_id, document_id):
        calls.append("upload")
        raise RuntimeError("Embedding service unavailable")

    monkeypatch.setattr(document_processor, "DocumentProcessor", FakeProcessor)
    monkeypatch.setattr(document_service, "markdown_path", lambda _: tmp_path / "test.md")
    monkeypatch.setattr(document_service, "purge_qdrant", lambda _: calls.append("purge"))
    monkeypatch.setattr(embedding_service, "upload_chunks", fail_upload)
    monkeypatch.setattr(figure_service, "figure_dir", lambda _: tmp_path / "figures")
    monkeypatch.setattr(figure_service, "purge_figure_files", lambda _: None)
    monkeypatch.setattr(graph_service, "build_graph", lambda **kwargs: calls.append("graph"))
    monkeypatch.setattr(jobs, "_cancel_entity_work", lambda _: None)
    monkeypatch.setattr(jobs, "_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "_debug", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="Embedding service unavailable"):
        jobs.process_document_job(7, "/fake.pdf", "1", "test-token")

    assert calls == ["purge", "upload"]


def test_process_document_job_stops_when_graph_build_fails(monkeypatch, tmp_path):

    calls = []

    class FakeProcessor:
        def __init__(self, file_path):
            pass

        def ocr_plan(self):
            return {"use_ocr": False, "kind": "digital", "pages_total": 1}

        def docling_service(self):
            return "# Test"

        def chunking_service(self):
            return [{"text": "Test chunk"}]

        def figures_service(self, output_dir):
            return [{"figure_index": 0}]

    def fail_graph(**kwargs):
        calls.append("graph")
        raise RuntimeError("Neo4j unavailable")

    monkeypatch.setattr(document_processor, "DocumentProcessor", FakeProcessor)
    monkeypatch.setattr(document_service, "markdown_path", lambda _: tmp_path / "test.md")
    monkeypatch.setattr(document_service, "purge_qdrant", lambda _: calls.append("purge"))
    monkeypatch.setattr(embedding_service, "upload_chunks", lambda *args, **kwargs: 1)
    monkeypatch.setattr(figure_service, "figure_dir", lambda _: tmp_path / "figures")
    monkeypatch.setattr(figure_service, "purge_figure_files", lambda _: None)
    monkeypatch.setattr(figure_service, "store_figures", lambda *args, **kwargs: calls.append("store_figures"))
    monkeypatch.setattr(graph_service, "build_graph", fail_graph)
    monkeypatch.setattr(jobs, "enqueue_entities", lambda *args, **kwargs: calls.append("enqueue_entities"))
    monkeypatch.setattr(jobs, "_cancel_entity_work", lambda _: None)
    monkeypatch.setattr(jobs, "_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "_debug", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "ENABLE_ENTITY_EXTRACTION", True)

    with pytest.raises(RuntimeError, match="Neo4j unavailable"):
        jobs.process_document_job(7, "/fake.pdf", "1", "test-token")

    assert calls == ["purge", "graph"]


def test_process_document_job_continues_when_figure_extraction_fails(monkeypatch, tmp_path):

    calls = []

    class FakeProcessor:
        def __init__(self, file_path):
            pass

        def ocr_plan(self):
            return {"use_ocr": False, "kind": "digital", "pages_total": 1}

        def docling_service(self):
            return "# Test"

        def chunking_service(self):
            return [{"text": "Test chunk"}]

        def figures_service(self, output_dir):
            raise RuntimeError("Figure extraction failed")

    monkeypatch.setattr(document_processor, "DocumentProcessor", FakeProcessor)
    monkeypatch.setattr(document_service, "markdown_path", lambda _: tmp_path / "test.md")
    monkeypatch.setattr(document_service, "purge_qdrant", lambda _: None)
    monkeypatch.setattr(embedding_service, "upload_chunks", lambda *args, **kwargs: 1)
    monkeypatch.setattr(figure_service, "figure_dir", lambda _: tmp_path / "figures")
    monkeypatch.setattr(figure_service, "purge_figure_files", lambda _: None)
    monkeypatch.setattr(graph_service, "build_graph", lambda **kwargs: calls.append("graph") or "generation-1")
    monkeypatch.setattr(jobs, "enqueue_entities", lambda *args, **kwargs: calls.append("enqueue") or {"status": "queued"})
    monkeypatch.setattr(jobs, "_cancel_entity_work", lambda _: None)
    monkeypatch.setattr(jobs, "_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "_debug", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "ENABLE_ENTITY_EXTRACTION", True)

    result = jobs.process_document_job(7, "/fake.pdf", "1", "test-token")

    assert result["figure_error"] == "Figure extraction failed"
    assert result["figures"] == {"figures": 0, "links": 0, "unlinked": 0}
    assert result["entity_error"] is None
    assert result["entities"]["status"] == "queued"
    assert calls == ["graph", "enqueue"]


def test_process_document_job_continues_when_entity_enqueue_fails(monkeypatch, tmp_path):

    class FakeProcessor:
        def __init__(self, file_path):
            pass

        def ocr_plan(self):
            return {"use_ocr": False, "kind": "digital", "pages_total": 1}

        def docling_service(self):
            return "# Test"

        def chunking_service(self):
            return [{"text": "Test chunk"}]

        def figures_service(self, output_dir):
            return []

    monkeypatch.setattr(document_processor, "DocumentProcessor", FakeProcessor)
    monkeypatch.setattr(document_service, "markdown_path", lambda _: tmp_path / "test.md")
    monkeypatch.setattr(document_service, "purge_qdrant", lambda _: None)
    monkeypatch.setattr(embedding_service, "upload_chunks", lambda *args, **kwargs: 1)
    monkeypatch.setattr(figure_service, "figure_dir", lambda _: tmp_path / "figures")
    monkeypatch.setattr(figure_service, "purge_figure_files", lambda _: None)
    monkeypatch.setattr(graph_service, "build_graph", lambda **kwargs: "generation-1")

    def fail_enqueue(*args, **kwargs):
        raise RuntimeError("Entity queue unavailable")

    monkeypatch.setattr(jobs, "enqueue_entities", fail_enqueue)
    monkeypatch.setattr(jobs, "_cancel_entity_work", lambda _: None)
    monkeypatch.setattr(jobs, "_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "_debug", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "ENABLE_ENTITY_EXTRACTION", True)

    result = jobs.process_document_job(7, "/fake.pdf", "1", "test-token")

    assert result["entity_error"] == "Could not queue entity extraction: Entity queue unavailable"
    assert result["figures"] == {"figures": 0, "links": 0, "unlinked": 0}
    assert result["qdrant_points"] == 1


def test_process_document_job_cleans_up_when_no_chunks(monkeypatch, tmp_path):
    calls = []

    class FakeProcessor:
        def __init__(self, file_path):
            pass

        def ocr_plan(self):
            return {"use_ocr": False, "kind": "digital", "pages_total": 1}

        def docling_service(self):
            return "# Empty document"

        def chunking_service(self):
            return []

        def figures_service(self, output_dir):
            return []

    monkeypatch.setattr(document_processor, "DocumentProcessor", FakeProcessor)
    monkeypatch.setattr(document_service, "markdown_path", lambda _: tmp_path / "empty.md")
    monkeypatch.setattr(document_service, "purge_qdrant", lambda _: calls.append("purge_qdrant"))
    monkeypatch.setattr(figure_service, "figure_dir", lambda _: tmp_path / "figures")
    monkeypatch.setattr(
        figure_service,
        "purge_figure_files",
        lambda _: calls.append("purge_figures"),
    )
    monkeypatch.setattr(
        graph_service,
        "delete_document_graph",
        lambda _: calls.append("delete_graph"),
    )
    monkeypatch.setattr(
        embedding_service,
        "upload_chunks",
        lambda *args, **kwargs: calls.append("upload_chunks"),
    )
    monkeypatch.setattr(
        graph_service,
        "build_graph",
        lambda **kwargs: calls.append("build_graph"),
    )
    monkeypatch.setattr(
        jobs,
        "enqueue_entities",
        lambda *args, **kwargs: calls.append("enqueue_entities"),
    )
    monkeypatch.setattr(jobs, "_cancel_entity_work", lambda _: None)
    monkeypatch.setattr(jobs, "_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "_debug", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs, "ENABLE_ENTITY_EXTRACTION", True)

    result = jobs.process_document_job(7, "/fake.pdf", "1", "test-token")

    assert result["chunks"] == 0
    assert result["warning"] == "No text chunks extracted"
    assert "qdrant_points" not in result
    assert calls.count("purge_figures") == 2
    assert calls == [
        "purge_figures",
        "purge_qdrant",
        "delete_graph",
        "purge_figures",
    ]


def test_process_document_job_releases_lock_on_success(monkeypatch):
    events = []
    result = {"status": "done"}

    class FakeLock:
        def acquire(self):
            events.append("acquire")
            return True

        def release(self):
            events.append("release")

    monkeypatch.setattr(
        jobs.redis_conn, "lock",
        lambda *args, **kwargs: FakeLock(),
    )
    monkeypatch.setattr(
        jobs, "_process_document_job",
        lambda **kwargs: result,
    )

    actual = jobs.process_document_job(7, "file.pdf", "user-1", "test-token")

    assert actual == result
    assert events == ["acquire", "release"]


def test_process_document_job_releases_lock_on_exception(monkeypatch):
    events = []

    class FakeLock:
        def acquire(self):
            events.append("acquire")
            return True

        def release(self):
            events.append("release")

    def fail(**kwargs):
        raise ValueError("processing failed")

    monkeypatch.setattr(
        jobs.redis_conn, "lock",
        lambda *args, **kwargs: FakeLock(),
    )
    monkeypatch.setattr(jobs, "_process_document_job", fail)

    with pytest.raises(ValueError, match="processing failed"):
        jobs.process_document_job(7, "file.pdf", "user-1", "test-token")

    assert events == ["acquire", "release"]


def test_process_document_job_stops_if_lock_not_acquired(monkeypatch):
    class FakeLock:
        def acquire(self):
            return False

        def release(self):
            pytest.fail("Lock must not be released when acquisition fails")

    def should_not_run(**kwargs):
        pytest.fail("Processing must not start without the lock")

    monkeypatch.setattr(
        jobs.redis_conn, "lock",
        lambda *args, **kwargs: FakeLock(),
    )
    monkeypatch.setattr(jobs, "_process_document_job", should_not_run)

    with pytest.raises(RuntimeError, match="Could not acquire operation lock"):
        jobs.process_document_job(7, "file.pdf", "user-1", "test-token")


@pytest.mark.parametrize("current_token", [None, b"old-token"])
def test_process_document_job_skips_superseded_token(monkeypatch, current_token):
    events = []

    class FakeLock:
        def acquire(self):
            events.append("acquire")
            return True

        def release(self):
            events.append("release")

    monkeypatch.setattr(
        jobs.redis_conn, "lock",
        lambda *args, **kwargs: FakeLock(),
    )
    monkeypatch.setattr(
        jobs.redis_conn, "get",
        lambda key: current_token,
    )

    def should_not_run(**kwargs):
        pytest.fail("Superseded jobs must not start processing")

    monkeypatch.setattr(jobs, "_process_document_job", should_not_run)

    result = jobs.process_document_job(7, "file.pdf", "user-1", "test-token")

    assert result == {"status": "superseded", "document_id": 7}
    assert events == ["acquire", "release"]


def _mock_callback_lock(monkeypatch, current_token):
    class FakeLock:
        acquired = False

        def acquire(self):
            self.acquired = True
            return True

        def release(self):
            assert self.acquired
            self.acquired = False

    def fake_lock(name, **kwargs):
        assert name == jobs.process_lock_key(7)
        assert kwargs["timeout"] == 30
        assert kwargs["blocking_timeout"] == 5
        return FakeLock()

    monkeypatch.setattr(jobs.redis_conn, "lock", fake_lock)
    monkeypatch.setattr(
        jobs.redis_conn,
        "get",
        lambda key: current_token
        if key == jobs.document_job_token_key(7)
        else None,
    )


def test_success_callback_is_sent_for_current_token(monkeypatch):
    from types import SimpleNamespace

    _mock_callback_lock(monkeypatch, b"test-token")
    sent = []
    monkeypatch.setattr(jobs, "_notify", lambda payload: sent.append(payload))

    job = SimpleNamespace(
        id="doc-7-test",
        meta={"document_id": 7, "run_token": "test-token"},
    )

    jobs.on_success(job, None, {"status": "done"})

    assert len(sent) == 1
    assert sent[0]["job_id"] == "doc-7-test"
    assert sent[0]["document_id"] == 7
    assert sent[0]["status"] == "success"


@pytest.mark.parametrize("current_token", [None, b"old-token"])
def test_stale_success_callback_is_skipped(monkeypatch, current_token):
    from types import SimpleNamespace

    _mock_callback_lock(monkeypatch, current_token)
    sent = []
    monkeypatch.setattr(jobs, "_notify", lambda payload: sent.append(payload))

    job = SimpleNamespace(
        id="doc-7-old",
        meta={"document_id": 7, "run_token": "job-token"},
    )

    jobs.on_success(job, None, {"status": "done"})

    assert sent == []


def test_superseded_success_callback_is_skipped(monkeypatch):
    from types import SimpleNamespace

    sent = []
    monkeypatch.setattr(jobs, "_notify", lambda payload: sent.append(payload))

    job = SimpleNamespace(
        id="doc-7-old",
        meta={"document_id": 7, "run_token": "old-token"},
    )

    jobs.on_success(job, None, {"status": "superseded"})

    assert sent == []


def test_failure_callback_is_sent_for_current_token(monkeypatch):
    from types import SimpleNamespace

    _mock_callback_lock(monkeypatch, b"test-token")
    sent = []
    monkeypatch.setattr(jobs, "_notify", lambda payload: sent.append(payload))

    job = SimpleNamespace(
        id="doc-7-test",
        meta={"document_id": 7, "run_token": "test-token"},
    )

    jobs.on_failure(job, None, RuntimeError, RuntimeError("processing failed"), None)

    assert len(sent) == 1
    assert sent[0]["job_id"] == "doc-7-test"
    assert sent[0]["document_id"] == 7
    assert sent[0]["status"] == "failed"
    assert sent[0]["error"] == "processing failed"
