"""A probe kind registered outside the package, as a user would (named ``tests.lib.own_kind.Mine``)."""

from crypsis.probes.kinds.registry import KindInfo

Mine = KindInfo("tests.lib.own_kind.Mine", fit=lambda request: (None, {}))
