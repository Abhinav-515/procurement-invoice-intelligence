from importlib.util import find_spec


def test_package_is_importable() -> None:
    assert find_spec("procurement_invoice_intelligence") is not None
