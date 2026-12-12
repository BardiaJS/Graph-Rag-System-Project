from contextlib import contextmanager

import pytest
from fastapi import HTTPException

from app import main


@pytest.fixture(autouse=True)
def mock_document_job_registry(monkeypatch):
    state = {}

    def fake_get(key):
        return state.get(key)

    def fake_set(key, value, **kwargs):
        state[key] = str(value)
        return True

    def fake_delete(*keys):
        deleted = 0
        for key in keys:
            if key in state:
                del state[key]
                deleted += 1
        return deleted

    monkeypatch.setattr(main.redis_conn, "get", fake_get)
    monkeypatch.setattr(main.redis_conn, "set", fake_set)
    monkeypatch.setattr(main.redis_conn, "delete", fake_delete)
    return state


class FakeJob:
    def __init__(self, status):
        self.status = status
        self.deleted = False

    def get_status(self):
        return self.status

    def delete(self, remove_from_queue=True):
        self.deleted = True


@contextmanager
def fake_lock(*args, **kwargs):
    yield


def make_request():
    return main.ProcessRequest(
        user_id=1,
        session_id=1,
        file_path="/fake/document.pdf",
        document_ids=[7],
    )


def setup_endpoint(monkeypatch, existing_job=None, lock_error=None):
    enqueued = []

    monkeypatch.setattr(
        main,
        "resolve_upload_path",
        lambda path: "/fake/document.pdf",
    )
    jobs = {}

    def fake_fetch_job(job_id):
        return jobs.get(job_id, existing_job)

    monkeypatch.setattr(main, "_fetch_job", fake_fetch_job)

    def fake_enqueue(*args, **kwargs):
        enqueued.append((args, kwargs))
        jobs[kwargs["job_id"]] = FakeJob("queued")

    monkeypatch.setattr(main.queue, "enqueue", fake_enqueue)

    if lock_error:
        @contextmanager
        def failing_lock(*args, **kwargs):
            raise lock_error
            yield

        monkeypatch.setattr(main.redis_conn, "lock", failing_lock)
    else:
        monkeypatch.setattr(main.redis_conn, "lock", fake_lock)

    return enqueued


@pytest.mark.parametrize(
    "status",
    ["queued", "started", "deferred", "scheduled", "created",
     "rate_limited", "ready_to_enqueue"],
)
def test_process_deduplicates_active_job(monkeypatch, status):
    existing = FakeJob(status)
    enqueued = setup_endpoint(monkeypatch, existing)

    result = main.process_document(make_request())

    assert result["deduplicated"] is True
    assert result["job_id"] == "doc-7"
    assert existing.deleted is False
    assert enqueued == []


@pytest.mark.parametrize(
    "status",
    ["failed", "finished", "stopped", "canceled"],
)
def test_process_deletes_terminal_job_before_reenqueue(monkeypatch, status):
    existing = FakeJob(status)
    enqueued = setup_endpoint(monkeypatch, existing)

    result = main.process_document(make_request())

    assert result["status"] == "queued"
    assert result["job_id"].startswith("doc-7-")
    assert existing.deleted is True
    assert len(enqueued) == 1
    assert enqueued[0][1]["job_id"] == result["job_id"]


def test_process_enqueues_when_no_existing_job(monkeypatch, mock_document_job_registry):
    enqueued = setup_endpoint(monkeypatch)

    result = main.process_document(make_request())

    assert result["status"] == "queued"
    assert result["job_id"].startswith("doc-7-")
    token = enqueued[0][1]["run_token"]
    assert token
    assert enqueued[0][1]["meta"]["run_token"] == token
    assert enqueued[0][1]["document_id"] == 7
    assert mock_document_job_registry[main.document_job_key(7)] == result["job_id"]
    assert mock_document_job_registry[main.document_job_token_key(7)] == token
    assert len(enqueued) == 1


def test_process_returns_503_when_lock_fails(monkeypatch):
    enqueued = setup_endpoint(
        monkeypatch,
        lock_error=RuntimeError("Redis unavailable"),
    )

    with pytest.raises(HTTPException) as exc:
        main.process_document(make_request())

    assert exc.value.status_code == 503
    assert enqueued == []


def test_process_returns_503_when_enqueue_fails(monkeypatch, mock_document_job_registry):
    setup_endpoint(monkeypatch)

    def failing_enqueue(*args, **kwargs):
        raise RuntimeError("Redis enqueue failed")

    monkeypatch.setattr(main.queue, "enqueue", failing_enqueue)

    with pytest.raises(HTTPException) as exc:
        main.process_document(make_request())

    assert exc.value.status_code == 503
    assert main.document_job_key(7) not in mock_document_job_registry
    assert main.document_job_token_key(7) not in mock_document_job_registry


@pytest.mark.parametrize(
    "document_ids, expected_detail",
    [
        ([], "document_ids required"),
        (["abc"], "document_ids must be integers"),
    ],
)
def test_process_rejects_invalid_document_ids(document_ids, expected_detail):
    request = main.ProcessRequest(
        user_id=1,
        session_id=1,
        file_path="document.pdf",
        document_ids=document_ids,
    )

    with pytest.raises(HTTPException) as exc:
        main.process_document(request)

    assert exc.value.status_code == 400
    assert exc.value.detail == expected_detail


def test_process_rejects_invalid_file_path(monkeypatch):
    def invalid_path(path):
        raise HTTPException(status_code=400, detail="Invalid file path")

    monkeypatch.setattr(main, "resolve_upload_path", invalid_path)

    with pytest.raises(HTTPException) as exc:
        main.process_document(make_request())

    assert exc.value.status_code == 400
    assert exc.value.detail == "Invalid file path"


def test_process_releases_lock_when_enqueue_fails(monkeypatch):
    lock_state = {"entered": False, "released": False}

    @contextmanager
    def tracking_lock(*args, **kwargs):
        lock_state["entered"] = True
        try:
            yield
        finally:
            lock_state["released"] = True

    setup_endpoint(monkeypatch)
    monkeypatch.setattr(main.redis_conn, "lock", tracking_lock)

    def failing_enqueue(*args, **kwargs):
        raise RuntimeError("Redis enqueue failed")

    monkeypatch.setattr(main.queue, "enqueue", failing_enqueue)

    with pytest.raises(HTTPException) as exc:
        main.process_document(make_request())

    assert exc.value.status_code == 503
    assert lock_state["entered"] is True
    assert lock_state["released"] is True


def test_process_prevents_concurrent_duplicate_enqueues(monkeypatch, mock_document_job_registry):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    locks = {
        main.process_lock_key(7): threading.Lock(),
        main.document_operation_lock_key(7): threading.Lock(),
    }

    state = {"job": None}
    enqueued = []

    @contextmanager
    def serialized_lock(name, *args, **kwargs):
        with locks[name]:
            yield

    monkeypatch.setattr(main.redis_conn, "lock", serialized_lock)
    monkeypatch.setattr(
        main,
        "resolve_upload_path",
        lambda path: "/fake/document.pdf",
    )
    monkeypatch.setattr(
        main,
        "_fetch_job",
        lambda job_id: state["job"],
    )

    def fake_enqueue(*args, **kwargs):
        enqueued.append(kwargs)
        state["job"] = FakeJob("queued")

    monkeypatch.setattr(main.queue, "enqueue", fake_enqueue)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(main.process_document, make_request())
            for _ in range(2)
        ]
        results = [future.result() for future in futures]

    assert len(enqueued) == 1
    assert sorted(result.get("deduplicated", False) for result in results) == [
        False,
        True,
    ]
    assert results[0]["job_id"] == results[1]["job_id"]
    assert results[0]["job_id"].startswith("doc-7-")
    assert mock_document_job_registry[main.document_job_key(7)] == results[0]["job_id"]
    assert mock_document_job_registry[main.document_job_token_key(7)] == enqueued[0]["run_token"]
    assert enqueued[0]["meta"]["run_token"] == enqueued[0]["run_token"]
