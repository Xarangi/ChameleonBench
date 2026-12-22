"""Loading config files: YAML through OmegaConf, ``base:`` inheritance, command-line overrides,
``${paths.X}`` roots. The result is plain dicts and lists; ``${section.node}`` references stay as strings for
`build`, which memoises them by path so a shared node is one object.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PRESETS = Path(__file__).resolve().parent.parent / "recipes" / "configs"
_TOK = re.compile(r"([^.\[\]]+)|\[(\d+)\]")
_PATHS = re.compile(r"\$\{paths\.(\w+)\}")


class ConfigError(ValueError):
    """A config that cannot be loaded or built; the message names the node path."""


_LOADER = None


def _yaml(text: str) -> Any:
    """OmegaConf's YAML loader (its float fix: ``1e-5`` is a float), with YAML 1.2 booleans only, so mix keys
    such as ``on`` / ``off`` stay strings."""

    global _LOADER
    import yaml

    if _LOADER is None:
        try:
            from omegaconf._utils import get_yaml_loader

            base = get_yaml_loader()
        except ImportError:  # pragma: no cover
            base = yaml.SafeLoader

        class Loader(base):  # type: ignore[misc, valid-type]
            pass

        bool_tag = "tag:yaml.org,2002:bool"
        Loader.yaml_implicit_resolvers = {k: [r for r in v if r[0] != bool_tag]
                                          for k, v in base.yaml_implicit_resolvers.items()}
        Loader.add_implicit_resolver(bool_tag, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
        _LOADER = Loader
    return yaml.load(text, Loader=_LOADER)  # noqa: S506 - a SafeLoader subclass


def _read(path: Path) -> dict:
    cfg = _yaml(path.read_text())
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    return cfg


def merge(base: Any, over: Any) -> Any:
    """``over`` deep-merged onto ``base``: dicts merge key by key, everything else (lists too) is replaced, and
    a node whose ``type`` changes is replaced whole. A key written ``~name`` (any value, e.g. ``~hide: null``)
    deletes ``name`` from the base: how a derived config drops an inherited loss term, race or reward term.
    A race's ``env`` (``eval.races.<name>.env``) is itself an override, applied to the env section later
    (`crypsis.config.build.race_env`), so a ``~name`` in it is kept until then."""

    return _merge(base, over, ())


def _is_override(path: tuple) -> bool:
    return len(path) > 3 and path[:2] == ("eval", "races") and path[3] == "env"


def _merge(base: Any, over: Any, path: tuple) -> Any:
    if isinstance(base, dict) and isinstance(over, dict) and over.get("type", base.get("type")) == base.get("type"):
        out = dict(base)
        for k, v in over.items():
            if isinstance(k, str) and k.startswith("~"):
                if k[1:] in out:
                    del out[k[1:]]
                elif _is_override(path):
                    out[k] = None
                else:
                    raise ConfigError(f"{k}: nothing named {k[1:]!r} to delete here (keys: {sorted(out)})")
            else:
                out[k] = _merge(base[k], v, (*path, k)) if k in base else _strip(v, (*path, k))
                out.pop(f"~{k}", None)
        return out
    return _strip(over, path)


def _strip(v: Any, path: tuple = ()) -> Any:
    """A copy of a node that is not merged onto anything; a ``~name`` key there has nothing to delete."""

    if isinstance(v, dict):
        bad = [k for k in v if isinstance(k, str) and k.startswith("~")]
        if bad and not _is_override(path):
            raise ConfigError(f"{bad[0]}: nothing to delete (no inherited value here)")
        return {k: _strip(x, (*path, k)) for k, x in v.items()}
    if isinstance(v, list):
        return [_strip(x, (*path, "[]")) for x in v]
    return copy.deepcopy(v)


def _find(name: str, rel: Path) -> Path:
    for cand in (rel / name, PRESETS / name):
        if cand.is_file():
            return cand.resolve()
    raise ConfigError(f"base {name!r}: not found next to {rel} nor in {PRESETS}")


def _load_file(path: Path, stack: tuple[Path, ...] = ()) -> dict:
    if path in stack:
        raise ConfigError(f"base cycle: {' -> '.join(map(str, (*stack, path)))}")
    cfg = _read(path)
    bases = cfg.pop("base", None)
    if bases is None:
        return _strip(cfg)
    out: dict = {}
    for b in [bases] if isinstance(bases, str) else list(bases):
        out = merge(out, _load_file(_find(str(b), path.parent), (*stack, path)))
    return merge(out, cfg)


def split_path(path: str) -> list[str | int]:
    """``a.b[0].c`` -> ["a", "b", 0, "c"]."""

    out: list[str | int] = []
    pos = 0
    for m in _TOK.finditer(path):
        if m.start() != pos and path[pos:m.start()] != ".":
            raise ConfigError(f"bad key path {path!r}")
        out.append(m.group(1) if m.group(1) is not None else int(m.group(2)))
        pos = m.end()
    if not out or pos != len(path):
        raise ConfigError(f"bad key path {path!r}")
    return out


def lookup(cfg: Any, path: str) -> Any:
    cur = cfg
    for k in split_path(path):
        try:
            cur = cur[k]
        except (KeyError, IndexError, TypeError):
            raise ConfigError(f"${{{path}}}: no such node") from None
    return cur


def apply_override(cfg: dict, item: str) -> None:
    """``a.b[0].c=v`` sets (creating the last key), ``+a.b=v`` adds a key that must not exist, ``~a.b`` deletes
    one that must exist; a null node on the way becomes a mapping (``+`` also creates missing ones). Values are parsed as YAML (``0.5``,
    ``null``, ``[1, 2]``, ``{a: 1}``): quote a value to keep it a string (``run.name="'007'"``)."""

    op = item[0] if item[:1] in "+~" else "="
    body = item[1:] if op != "=" else item
    if op == "~":
        key, val = body, None
    else:
        if "=" not in body:
            raise ConfigError(f"override {item!r}: expected key=value")
        key, raw = body.split("=", 1)
        val = _yaml(raw) if raw.strip() else ""
    parts = split_path(key.strip())
    cur: Any = cfg
    for k in parts[:-1]:
        if isinstance(cur, dict) and isinstance(k, str):
            if op != "~" and (k in cur or op == "+") and cur.get(k) is None:
                cur[k] = {}  # under a null node (any op), or a missing one (+), a mapping is created
            if k not in cur:
                raise ConfigError(f"override {item!r}: no node {k!r}")
            cur = cur[k]
        elif isinstance(cur, list) and isinstance(k, int):
            if not -len(cur) <= k < len(cur):
                raise ConfigError(f"override {item!r}: index {k} out of range (list of {len(cur)})")
            cur = cur[k]
        else:
            raise ConfigError(f"override {item!r}: {k!r} does not apply to a {type(cur).__name__}")
    last = parts[-1]
    if isinstance(cur, dict):
        if not isinstance(last, str):
            raise ConfigError(f"override {item!r}: [{last}] indexes a list, but this node is a mapping")
        exists = last in cur
    elif isinstance(cur, list):
        if not isinstance(last, int):
            raise ConfigError(f"override {item!r}: {last!r} is a key, but this node is a list")
        exists = -len(cur) <= last < len(cur)
    else:
        raise ConfigError(f"override {item!r}: the parent is a {type(cur).__name__}, not a mapping or list")
    if op == "~":
        if not exists:
            raise ConfigError(f"override {item!r}: nothing to delete")
        del cur[last]
    elif op == "+" and exists:
        raise ConfigError(f"override {item!r}: key exists (drop the +)")
    elif isinstance(cur, list) and not exists:
        raise ConfigError(f"override {item!r}: index {last} out of range (list of {len(cur)})")
    else:
        cur[last] = val


def resolve_paths(obj: Any, paths=None) -> Any:
    """Every ``${paths.X}`` replaced by its root (crypsis.core.paths); unresolved roots are left in place so a
    dry run works without them (factories that open the file then fail with the name)."""

    from crypsis.core.paths import Paths, PathsError

    if paths is None:
        paths = Paths.resolve(required=())

    def sub(m: re.Match) -> str:
        try:
            return str(paths.get(m.group(1)))
        except (PathsError, KeyError):
            return m.group(0)

    if isinstance(obj, str):
        return _PATHS.sub(sub, obj)
    if isinstance(obj, dict):
        return {k: resolve_paths(v, paths) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_paths(v, paths) for v in obj]
    return obj


def unresolve_paths(obj: Any, paths=None) -> Any:
    """The inverse of resolve_paths for hashing: every resolved root prefix written back as ``${paths.X}``
    (longest root first), so the recipe hash does not depend on the site's directory layout."""

    from crypsis.core.paths import Paths

    if paths is None:
        paths = Paths.resolve(required=())
    roots = sorted(((str(v), k) for k, v in vars(paths).items() if v is not None), key=lambda x: -len(x[0]))

    def sub(s: str) -> str:
        for val, name in roots:
            if s == val or s.startswith(val.rstrip("/") + "/"):
                return "${paths." + ("raw" if name == "raw_cache" else name) + "}" + s[len(val.rstrip("/")):]
        return s

    if isinstance(obj, str):
        return sub(obj)
    if isinstance(obj, dict):
        return {k: unresolve_paths(v, paths) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unresolve_paths(v, paths) for v in obj]
    return obj


def load(path: str | Path | dict, overrides: Sequence[str] = (), *, paths=None) -> dict:
    """A config file (or dict) with its ``base:`` chain merged, ``overrides`` applied and path roots resolved."""

    if isinstance(path, dict):
        cfg = copy.deepcopy(path)
        if "base" in cfg:
            b = cfg.pop("base")
            base: dict = {}
            for x in [b] if isinstance(b, str) else list(b):
                base = merge(base, _load_file(_find(str(x), Path.cwd())))
            cfg = merge(base, cfg)
        else:
            cfg = _strip(cfg)
    else:
        p = Path(path)
        p = p if p.is_file() else _find(str(path), Path.cwd())
        cfg = _load_file(p.resolve())
    for item in overrides:
        apply_override(cfg, item)
    return resolve_paths(cfg, paths)


def pretty(resolved: dict) -> str:
    """A resolved config as YAML (key order kept)."""

    import yaml

    return yaml.safe_dump(resolved, sort_keys=False, width=110, allow_unicode=True)
