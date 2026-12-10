"""Smoke tests: modules import cleanly and expose the documented contract."""
from inspect import signature


def test_modules_import_without_side_effects() -> None:
    import app  # noqa: F401
    import batch  # noqa: F401
    import scanner  # noqa: F401
    import sources  # noqa: F401


def test_scan_document_signature() -> None:
    from scanner import scan_document

    params = signature(scan_document).parameters
    assert list(params) == ["image", "mode"]
    assert params["mode"].default == "bw"
