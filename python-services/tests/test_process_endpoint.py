from contextlib import contextmanager

import pytest
from fastapi import HTTPException

from app import main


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
    monkeypatch.setattr(
        main,
        "_fetch_job",
        lambda job_id: existing_job,
    )

    def fake_enqueue(*args, **kwargs):
        enqueued.append((args, kwargs))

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
    assert result["job_id"] == "doc-7"
    assert existing.deleted is True
    assert len(enqueued) == 1
    assert enqueued[0][1]["job_id"] == "doc-7"


def test_process_enqueues_when_no_existing_job(monkeypatch):
    enqueued = setup_endpoint(monkeypatch)

    result = main.process_document(make_request())

    assert result["status"] == "queued"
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
