"""crypsis.config: run configs as object graphs.

    cfg = load("tica/k03q.yaml", ["env.adversary.refit[0].p=0.5", "+record.text=none"])
    built = build(cfg)                 # objects; check(path) is the dry run
    resolved = dump(built)             # every field; factory nodes, never data
    h = recipe_hash(resolved, built.input_hashes)
"""

from crypsis.config.aliases import ALIASES, resolve
from crypsis.config.build import (
    Built,
    DumpError,
    Placeholder,
    build,
    check,
    dump,
    factory,
    is_reproducible,
    make,
    recipe_hash,
    user_modules,
)
from crypsis.config.loader import PRESETS, ConfigError, load, pretty

__all__ = ["ALIASES", "PRESETS", "Built", "ConfigError", "DumpError", "Placeholder", "build", "check", "dump",
           "factory", "is_reproducible", "load", "make", "pretty", "recipe_hash", "resolve", "user_modules"]
