from contextlib import contextmanager
import pytest

from app import main


def test_delete_document_without_job_acquires_both_locks(monkeypatch):
    acquired = []
    deleted = []
    redis_deleted = []

    @contextmanager
    def fake_lock(name, **kwargs):
        acquired.append(name)
        yield

    monkeypatch.setattr(main.redis_conn, "lock", fake_lock)
    monkeypatch.setattr(
        main.redis_conn,
        "delete",
        lambda *keys: redis_deleted.extend(keys),
    )
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(main, "_fetch_job", lambda job_id: None)
    monkeypatch.setattr(main, "_stop_entity_work", lambda document_id: None)
    monkeypatch.setattr(
        main,
        "delete_document",
        lambda document_id: {
            "document_id": document_id,
            "complete": True,
        },
    )

    result = main.document_delete(7)

    assert result["status"] == "success"
    assert result["document_id"] == 7
    assert acquired == [main.process_lock_key(7), main.document_operation_lock_key(7)]
    assert redis_deleted == [
        main.document_job_key(7),
        main.document_job_token_key(7),
    ]


def test_delete_document_rejects_started_job(monkeypatch):
    from fastapi import HTTPException
    import pytest

    class FakeJob:
        def get_status(self):
            return "started"

    class FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    acquired = []
    deleted = []
    redis_deleted = []

    def fake_lock(name, **kwargs):
        acquired.append(name)
        return FakeLock()

    monkeypatch.setattr(main.redis_conn, "lock", fake_lock)
    monkeypatch.setattr(main.redis_conn, "delete", lambda *keys: redis_deleted.extend(keys))
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(main, "_fetch_job", lambda job_id: FakeJob())
    monkeypatch.setattr(main, "delete_document", lambda *args: deleted.append(args))

    with pytest.raises(HTTPException) as exc:
        main.document_delete(7)

    assert exc.value.status_code == 409
    assert acquired == [main.process_lock_key(7), main.document_operation_lock_key(7)]
    assert deleted == []
    assert redis_deleted == []


def test_delete_document_cancels_queued_job_before_deleting(monkeypatch):
    events = []

    class FakeJob:
        def get_status(self):
            return "queued"

        def cancel(self):
            events.append(("job_cancel",))

    class FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(main.redis_conn, "lock", lambda *a, **k: FakeLock())
    monkeypatch.setattr(
        main.redis_conn,
        "delete",
        lambda *keys: events.append(("redis_delete", *keys)),
    )
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(main, "_fetch_job", lambda job_id: FakeJob())
    monkeypatch.setattr(
        main,
        "_stop_entity_work",
        lambda document_id: events.append(("stop_entity_work", document_id)),
    )
    monkeypatch.setattr(
        main,
        "delete_document",
        lambda document_id: events.append(("document_delete", document_id)) or {
            "document_id": document_id,
            "complete": True,
        },
    )

    result = main.document_delete(7)

    assert events == [
        ("job_cancel",),
        (
            "redis_delete",
            main.document_job_key(7),
            main.document_job_token_key(7),
        ),
        ("stop_entity_work", 7),
        ("document_delete", 7),
    ]
    assert result["status"] == "success"



def test_delete_document_aborts_if_queued_job_cancellation_fails(monkeypatch):
    from fastapi import HTTPException
    import pytest

    class FakeJob:
        def get_status(self):
            return "queued"

        def cancel(self):
            raise RuntimeError("Redis cancellation failed")

    class FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    deleted = []
    redis_deleted = []

    monkeypatch.setattr(main.redis_conn, "lock", lambda *a, **k: FakeLock())
    monkeypatch.setattr(main.redis_conn, "delete", lambda *keys: redis_deleted.extend(keys))
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(main, "_fetch_job", lambda job_id: FakeJob())
    monkeypatch.setattr(
        main,
        "delete_document",
        lambda document_id: deleted.append(document_id),
    )

    with pytest.raises(HTTPException) as exc:
        main.document_delete(7)

    assert exc.value.status_code == 503
    assert deleted == []
    assert redis_deleted == []


def test_delete_document_removes_finished_job_before_data(monkeypatch):
    events = []

    class FakeJob:
        def get_status(self):
            return "finished"

        def delete(self, remove_from_queue=False):
            events.append(("job_delete", remove_from_queue))

    class FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(main.redis_conn, "lock", lambda *a, **k: FakeLock())
    monkeypatch.setattr(main.redis_conn, "delete", lambda *keys: events.append(("redis_delete", *keys)))
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(main, "_fetch_job", lambda job_id: FakeJob())
    monkeypatch.setattr(main, "_stop_entity_work", lambda document_id: events.append(("stop_entity_work", document_id)))
    monkeypatch.setattr(
        main,
        "delete_document",
        lambda document_id: events.append(("document_delete", document_id)) or {
            "document_id": document_id,
            "complete": True,
        },
    )

    result = main.document_delete(7)

    assert events == [
        ("job_delete", True),
        ("redis_delete", main.document_job_key(7), main.document_job_token_key(7)),
        ("stop_entity_work", 7),
        ("document_delete", 7),
    ]
    assert result["status"] == "success"


def test_delete_document_aborts_if_finished_job_deletion_fails(monkeypatch):
    import pytest

    class FakeJob:
        def get_status(self):
            return "finished"

        def delete(self, remove_from_queue=False):
            raise RuntimeError("Redis job deletion failed")

    class FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    deleted = []
    redis_deleted = []

    monkeypatch.setattr(main.redis_conn, "lock", lambda *a, **k: FakeLock())
    monkeypatch.setattr(main.redis_conn, "delete", lambda *keys: redis_deleted.extend(keys))
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(main, "_fetch_job", lambda job_id: FakeJob())
    monkeypatch.setattr(
        main,
        "delete_document",
        lambda document_id: deleted.append(document_id),
    )

    with pytest.raises(RuntimeError, match="Redis job deletion failed"):
        main.document_delete(7)

    assert deleted == []
    assert redis_deleted == []


def test_delete_document_fetches_job_using_redis_pointer(monkeypatch):
    fetched_ids = []

    class FakeJob:
        def get_status(self):
            return "finished"

        def delete(self, remove_from_queue=False):
            assert remove_from_queue is True

    class FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    job_id = "doc-7-abc123"

    monkeypatch.setattr(main.redis_conn, "lock", lambda *a, **k: FakeLock())
    monkeypatch.setattr(
        main.redis_conn,
        "get",
        lambda key: job_id.encode()
        if key == main.document_job_key(7)
        else None,
    )
    monkeypatch.setattr(main.redis_conn, "delete", lambda *keys: None)
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(
        main,
        "_fetch_job",
        lambda value: fetched_ids.append(value) or FakeJob(),
    )
    monkeypatch.setattr(main, "_stop_entity_work", lambda document_id: None)
    monkeypatch.setattr(
        main,
        "delete_document",
        lambda document_id: {"document_id": document_id, "complete": True},
    )

    result = main.document_delete(7)

    assert result["status"] == "success"
    assert fetched_ids == [job_id]




@pytest.mark.parametrize(
    "status",
    [
        "created",
        "queued",
        "deferred",
        "scheduled",
        "rate_limited",
        "ready_to_enqueue",
    ],
)
def test_delete_document_cancels_all_pending_job_statuses(monkeypatch, status):
    events = []

    class FakeJob:
        def get_status(self):
            return status

        def cancel(self):
            events.append("cancel")

    class FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(main.redis_conn, "lock", lambda *a, **k: FakeLock())
    monkeypatch.setattr(main.redis_conn, "delete", lambda *keys: None)
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(main, "_fetch_job", lambda job_id: FakeJob())
    monkeypatch.setattr(main, "_stop_entity_work", lambda document_id: None)
    monkeypatch.setattr(
        main,
        "delete_document",
        lambda document_id: events.append("delete_document")
        or {"document_id": document_id, "complete": True},
    )

    result = main.document_delete(7)

    assert result["status"] == "success"
    assert events == ["cancel", "delete_document"]


def test_delete_document_returns_409_when_operation_lock_is_busy(monkeypatch):
    from fastapi import HTTPException
    from redis.exceptions import LockError

    acquired = []
    deleted = []
    redis_deleted = []

    class FakeLock:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            if self.name == main.document_operation_lock_key(7):
                raise LockError("Operation lock is busy")
            return self

        def __exit__(self, *args):
            pass

    def fake_lock(name, **kwargs):
        acquired.append(name)
        return FakeLock(name)

    monkeypatch.setattr(main.redis_conn, "lock", fake_lock)
    monkeypatch.setattr(
        main.redis_conn,
        "delete",
        lambda *keys: redis_deleted.extend(keys),
    )
    monkeypatch.setattr(main, "_check_owner", lambda *args: None)
    monkeypatch.setattr(
        main,
        "delete_document",
        lambda document_id: deleted.append(document_id),
    )

    with pytest.raises(HTTPException) as exc:
        main.document_delete(7)

    assert exc.value.status_code == 409
    assert acquired == [
        main.process_lock_key(7),
        main.document_operation_lock_key(7),
    ]
    assert deleted == []
    assert redis_deleted == []
