from app.services import graph_service, figure_service


class FakeResult:
    def __init__(self, single_result=None):
        self.single_result = single_result

    def consume(self):
        return self

    def single(self):
        return self.single_result


class FakeTx:
    def __init__(self, single_result=None):
        self.calls = []
        self.single_result = single_result

    def run(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return FakeResult(self.single_result)


class FakeSession:
    def __init__(self, tx):
        self.tx = tx

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute_write(self, callback):
        return callback(self.tx)


class FakeDriver:
    def __init__(self, tx):
        self.tx = tx

    def session(self):
        return FakeSession(self.tx)


def test_lock_document_tx_updates_stable_lock():
    tx = FakeTx()

    graph_service.lock_document_tx(tx, "7")

    assert len(tx.calls) == 1
    query, params = tx.calls[0]
    assert "MERGE (l:DocumentLock" in query
    assert "lock_version" in query
    assert params["document_id"] == 7


def test_delete_document_graph_locks_before_deleting(monkeypatch):
    tx = FakeTx()
    monkeypatch.setattr(graph_service, "ensure_schema", lambda: None)
    monkeypatch.setattr(graph_service, "get_driver", lambda: FakeDriver(tx))

    graph_service.delete_document_graph(7)

    assert len(tx.calls) == 4
    assert "MERGE (l:DocumentLock" in tx.calls[0][0]
    assert "RELATED_TO" in tx.calls[1][0]
    assert "DETACH DELETE n" in tx.calls[2][0]
    assert "DETACH DELETE d" in tx.calls[3][0]


def test_build_graph_locks_before_replacing_graph(monkeypatch):
    tx = FakeTx()
    monkeypatch.setattr(graph_service, "ensure_schema", lambda: None)
    monkeypatch.setattr(graph_service, "get_driver", lambda: FakeDriver(tx))

    generation = graph_service.build_graph(
        7,
        [{"text": "A test chunk", "headings": ["Introduction"]}],
        title="Test document",
    )

    assert isinstance(generation, str)
    assert generation

    assert "MERGE (l:DocumentLock" in tx.calls[0][0]
    assert "RELATED_TO" in tx.calls[1][0]
    assert "DETACH DELETE n" in tx.calls[2][0]
    assert "DETACH DELETE d" in tx.calls[3][0]

    create_query, create_params = tx.calls[4]
    assert "CREATE (d:Document" in create_query
    assert create_params["generation"] == generation


def test_store_figures_rejects_stale_generation(monkeypatch):
    tx = FakeTx(single_result=None)
    monkeypatch.setattr(graph_service, "ensure_schema", lambda: None)
    monkeypatch.setattr(graph_service, "get_driver", lambda: FakeDriver(tx))

    result = figure_service.store_figures(
        7,
        [{
            "figure_index": 0,
            "caption": "Figure 1: Example caption",
            "page": 1,
        }],
        [{"text": "Figure 1: Example caption", "page": 1}],
        generation="old-generation",
    )

    assert result == {
        "figures": 0,
        "links": 0,
        "unlinked": 0,
        "stale": True,
    }

    assert len(tx.calls) == 2
    assert "MERGE (l:DocumentLock" in tx.calls[0][0]
    assert "d.generation = $generation" in tx.calls[1][0]


def test_store_figures_writes_only_after_generation_check(monkeypatch):
    tx = FakeTx(single_result={"id": 7})
    monkeypatch.setattr(graph_service, "ensure_schema", lambda: None)
    monkeypatch.setattr(graph_service, "get_driver", lambda: FakeDriver(tx))

    result = figure_service.store_figures(
        7,
        [{
            "figure_index": 0,
            "caption": "Figure 1: Example caption",
            "page": 1,
        }],
        [{"text": "Figure 1: Example caption", "page": 1}],
        generation="current-generation",
    )

    assert result["figures"] == 1
    assert result["links"] == 1
    assert "stale" not in result

    assert "MERGE (l:DocumentLock" in tx.calls[0][0]
    assert "d.generation = $generation" in tx.calls[1][0]
    assert "MERGE (f:Figure" in tx.calls[2][0]
    assert "DESCRIBES" in tx.calls[3][0]
