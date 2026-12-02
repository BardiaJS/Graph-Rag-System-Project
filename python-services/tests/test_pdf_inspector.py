import pytest

from app.services.pdf_inspector import classify


def test_empty_document_is_unknown():
    assert classify([]) == {
        "kind": "unknown",
        "needs_ocr": False,
        "pages_checked": 0,
        "pages_without_text": 0,
    }


def test_digital_document_does_not_need_ocr():
    result = classify([100, 100, 0, 100])

    assert result["kind"] == "digital"
    assert result["needs_ocr"] is False
    assert result["pages_without_text"] == 1


def test_exact_30_percent_without_text_is_mixed():
    result = classify([0, 0, 0, 100, 100, 100, 100, 100, 100, 100])

    assert result["kind"] == "mixed"
    assert result["needs_ocr"] is True
    assert result["pages_without_text"] == 3


def test_exact_90_percent_without_text_is_scanned():
    result = classify([0] * 9 + [100])

    assert result["kind"] == "scanned"
    assert result["needs_ocr"] is True
    assert result["pages_without_text"] == 9


def test_below_90_percent_without_text_is_mixed():
    result = classify([0] * 8 + [100, 100])

    assert result["kind"] == "mixed"
    assert result["needs_ocr"] is True


def test_page_at_minimum_character_threshold_has_text():
    result = classify([49, 50, 100, 100])

    assert result["pages_without_text"] == 1
    assert result["kind"] == "digital"


def test_custom_min_chars_threshold():
    result = classify([19, 20, 100, 100], min_chars=20)

    assert result["pages_without_text"] == 1
    assert result["kind"] == "digital"


def test_custom_fraction_threshold():
    result = classify([0, 0, 100, 100], fraction=0.5)

    assert result["kind"] == "mixed"
    assert result["needs_ocr"] is True


@pytest.mark.parametrize(
    ("char_counts", "expected_kind"),
    [
        ([100, 100, 100], "digital"),
        ([0, 100, 100], "mixed"),
        ([0, 0, 0, 0, 0, 0, 0, 0, 0, 100], "scanned"),
    ],
)
def test_classification_boundaries(char_counts, expected_kind):
    result = classify(char_counts)

    assert result["kind"] == expected_kind
    assert result["needs_ocr"] is (expected_kind != "digital")


def test_inspect_pdf_reads_text_and_closes_resources(monkeypatch):
    import sys
    from types import ModuleType

    from app.services.pdf_inspector import inspect_pdf

    closed = []

    class FakeTextPage:
        def __init__(self, text):
            self.text = text

        def get_text_range(self):
            return self.text

        def close(self):
            closed.append("textpage")

    class FakePage:
        def __init__(self, text):
            self.text = text

        def get_textpage(self):
            return FakeTextPage(self.text)

        def close(self):
            closed.append("page")

    class FakePdf:
        pages = ["A" * 60, "", "B" * 60]

        def __len__(self):
            return len(self.pages)

        def __getitem__(self, index):
            return FakePage(self.pages[index])

        def close(self):
            closed.append("pdf")

    fake_module = ModuleType("pypdfium2")
    fake_module.PdfDocument = lambda path: FakePdf()
    monkeypatch.setitem(sys.modules, "pypdfium2", fake_module)

    result = inspect_pdf("sample.pdf")

    assert result["kind"] == "mixed"
    assert result["needs_ocr"] is True
    assert result["pages_checked"] == 3
    assert result["pages_without_text"] == 1
    assert result["pages_total"] == 3
    assert closed.count("textpage") == 3
    assert closed.count("page") == 3
    assert closed.count("pdf") == 1


def test_inspect_pdf_samples_at_most_100_pages(monkeypatch):
    import sys
    from types import ModuleType

    from app.services.pdf_inspector import inspect_pdf

    visited = []

    class FakeTextPage:
        def get_text_range(self):
            return "A" * 60

        def close(self):
            pass

    class FakePage:
        def get_textpage(self):
            return FakeTextPage()

        def close(self):
            pass

    class FakePdf:
        def __len__(self):
            return 101

        def __getitem__(self, index):
            visited.append(index)
            return FakePage()

        def close(self):
            pass

    fake_module = ModuleType("pypdfium2")
    fake_module.PdfDocument = lambda path: FakePdf()
    monkeypatch.setitem(sys.modules, "pypdfium2", fake_module)

    inspect_pdf("sample.pdf")

    assert len(visited) <= 100


def test_inspect_pdf_closes_page_when_get_textpage_fails(monkeypatch):
    import sys
    from types import ModuleType

    from app.services.pdf_inspector import inspect_pdf

    closed = []

    class FakePage:
        def get_textpage(self):
            raise RuntimeError("text extraction failed")

        def close(self):
            closed.append("page")

    class FakePdf:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return FakePage()

        def close(self):
            closed.append("pdf")

    fake_module = ModuleType("pypdfium2")
    fake_module.PdfDocument = lambda path: FakePdf()
    monkeypatch.setitem(sys.modules, "pypdfium2", fake_module)

    result = inspect_pdf("sample.pdf")

    assert result["kind"] == "unknown"
    assert result["needs_ocr"] is False
    assert "error" in result
    assert "page" in closed
    assert "pdf" in closed
