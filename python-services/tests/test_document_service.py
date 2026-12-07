import pytest

from app.services import document_service


def setup_delete_dependencies(monkeypatch, tmp_path, calls, failures=None):
    failures = failures or {}

    def make_step(name):
        def step(document_id):
            calls.append((name, document_id))
            if name in failures:
                raise RuntimeError(f"{name} unavailable")
        return step

    monkeypatch.setattr(
        document_service,
        "count_qdrant_points",
        lambda document_id: 12,
    )
    monkeypatch.setattr(
        document_service,
        "purge_qdrant",
        make_step("qdrant"),
    )
    monkeypatch.setattr(
        document_service,
        "markdown_path",
        lambda document_id: tmp_path / f"{document_id}.md",
    )

    from app.services import figure_service, graph_service

    monkeypatch.setattr(
        graph_service,
        "delete_document_graph",
        make_step("graph"),
    )
    monkeypatch.setattr(
        figure_service,
        "purge_figure_files",
        make_step("figures"),
    )


def test_delete_document_removes_all_stores_in_order(monkeypatch, tmp_path):
    calls = []
    setup_delete_dependencies(monkeypatch, tmp_path, calls)

    markdown = tmp_path / "7.md"
    markdown.write_text("document")

    result = document_service.delete_document("7")

    assert calls == [
        ("qdrant", 7),
        ("graph", 7),
        ("figures", 7),
    ]
    assert not markdown.exists()
    assert result == {
        "document_id": 7,
        "qdrant_points_deleted": 12,
        "removed": {
            "qdrant": True,
            "graph": True,
            "figures": True,
            "markdown": True,
        },
        "errors": [],
        "complete": True,
    }


@pytest.mark.parametrize(
    ("failed_step", "expected_removed"),
    [
        ("qdrant", "qdrant"),
        ("graph", "graph"),
        ("figures", "figures"),
        ("markdown", "markdown"),
    ],
)
def test_delete_document_continues_after_step_failure(
    monkeypatch, tmp_path, failed_step, expected_removed
):
    calls = []
    setup_delete_dependencies(
        monkeypatch,
        tmp_path,
        calls,
        failures={failed_step: True} if failed_step != "markdown" else None,
    )

    if failed_step == "markdown":
        markdown = tmp_path / "7.md"
        markdown.write_text("document")

        def fail_unlink(*args, **kwargs):
            calls.append(("markdown", 7))
            raise OSError("markdown unavailable")

        monkeypatch.setattr(
            document_service.Path,
            "unlink",
            fail_unlink,
        )

    result = document_service.delete_document(7)

    assert result["complete"] is False
    assert result["removed"][expected_removed] is False
    assert len(result["errors"]) == 1
    assert result["errors"][0]["store"] == expected_removed

    if failed_step == "qdrant":
        assert result["qdrant_points_deleted"] is None
        assert ("graph", 7) in calls
        assert ("figures", 7) in calls
    else:
        assert result["removed"]["qdrant"] is True


def test_delete_document_continues_when_qdrant_count_is_unavailable(
    monkeypatch, tmp_path
):
    calls = []
    setup_delete_dependencies(monkeypatch, tmp_path, calls)

    monkeypatch.setattr(
        document_service,
        "count_qdrant_points",
        lambda document_id: None,
    )

    result = document_service.delete_document(7)

    assert result["qdrant_points_deleted"] is None
    assert result["complete"] is True
    assert all(value is True for value in result["removed"].values())
    assert len(calls) == 3
