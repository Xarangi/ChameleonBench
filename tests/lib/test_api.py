"""Every name the top-level crypsis API exports resolves."""

import crypsis as cx


def test_all_exports_resolve():
    for name in cx.__all__:
        assert getattr(cx, name) is not None, name
