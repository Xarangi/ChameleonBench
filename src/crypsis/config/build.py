"""``build`` turns a loaded config into objects, ``dump`` turns objects back into a config.

- ``type:`` nodes are instantiated from the alias table or an import path; keys are validated against dataclass
  fields (or the signature) with basic type checks, and every error names the node path
  (``env.adversary.refit[1].p``).
- ``${a.b}`` references are built once per path and shared (same object).
- ``{type: fn, ref: "pkg.mod:qualname"}`` is the function itself.
- Factory nodes (functions marked ``@factory``) are recorded in ``Built.inputs`` with their file hash, and
  ``dump`` writes the node back, never the data. ``check=True`` skips heavy factories (model loading) and data
  factories whose file is missing; both return a `Placeholder`.
"""

from __future__ import annotations

import collections.abc as abc
import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import re
import sys
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any

from crypsis.config import sections as S
from crypsis.config.aliases import AliasError, name_of, resolve
from crypsis.config.loader import ConfigError, load, lookup

TEXT_LIMIT = 32  # longest list of strings dump writes unless it came from the config itself
TOP = ("run", "model", "data", "probes", "env", "chat", "rollout", "objective", "trainer", "eval", "record", "perf")
ENV_KEYS = ("scenario", "adversary", "judge", "feedback", "reward", "recorders")
OBJ_KEYS = ("targets", "losses", "callbacks", "hide_clip", "pg_weight")
# runtime state held in init fields (written by training, rebuilt empty): never part of a config
STATE_FIELDS = {"StayReads": {"scales", "store"}, "PanelAnchors": {"probes"}}
_REF = re.compile(r"^\$\{([^}]+)\}$")
_ANYREF = re.compile(r"\$\{([^}]+)\}")


class DumpError(ValueError):
    """An object with no config form (a lambda, raw data not made by a factory, ...)."""


# --------------------------------------------------------------------------- factories


@dataclass(frozen=True)
class FactorySpec:
    heavy: bool = False
    path_arg: str = "path"
    members: bool = False  # the product is a collection whose items other parts may hold (a probe bank)
    placeholder: Callable[[dict, str], Any] | None = None
    digest: Callable[[dict], str | None] | None = None


def factory(heavy: bool = False, *, path_arg: str = "path", members: bool = False, placeholder=None, digest=None):
    """Mark a function as a factory node: its product is data (pools, texts, banks, models) that ``dump`` writes
    as the node and ``Built.inputs`` records with the content hash of ``kwargs[path_arg]`` (or ``digest(kw)``)."""

    def deco(fn):
        fn.__crypsis_factory__ = FactorySpec(heavy, path_arg, members, placeholder, digest)
        return fn

    return deco


class Placeholder:
    """Stands in for a factory's product in a dry run (``check=True``): identity only, plus ``items``."""

    def __init__(self, factory: str, args: dict, path: str, items=()) -> None:
        self.factory, self.args, self.path, self.items = factory, args, path, list(items)

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __repr__(self) -> str:
        return f"Placeholder({self.factory} @ {self.path})"


# --------------------------------------------------------------------------- types


def _hints(obj) -> dict[str, Any]:
    target = obj.__init__ if isinstance(obj, type) and not dataclasses.is_dataclass(obj) else obj
    try:
        return typing.get_type_hints(target)
    except Exception:  # noqa: BLE001 - a TYPE_CHECKING-only name: resolve what we can, the rest is Any
        out: dict[str, Any] = {}
        anns: dict = {}
        for k in reversed(getattr(target, "__mro__", (target,))):
            anns.update(getattr(k, "__annotations__", {}))
        g = vars(sys.modules.get(getattr(target, "__module__", ""), sys))
        for k, a in anns.items():
            try:
                out[k] = eval(a, g) if isinstance(a, str) else a  # noqa: S307 - annotations of our own modules
            except Exception:  # noqa: BLE001
                out[k] = Any
        return out


@dataclass
class _Param:
    hint: Any
    required: bool


def _params(target) -> tuple[dict[str, _Param], bool]:
    """Config keys a target takes (name -> hint, required) and whether it takes any keyword (**kw)."""

    hints = _hints(target)
    if dataclasses.is_dataclass(target):
        return ({f.name: _Param(hints.get(f.name, Any), f.default is MISSING and f.default_factory is MISSING)
                 for f in dataclasses.fields(target) if f.init and not f.name.startswith("_")}, False)
    out, varkw = {}, False
    for p in inspect.signature(target).parameters.values():
        if p.kind is p.VAR_KEYWORD:
            varkw = True
        elif p.kind not in (p.VAR_POSITIONAL, p.POSITIONAL_ONLY) and not p.name.startswith("_"):
            out[p.name] = _Param(hints.get(p.name, Any), p.default is p.empty)
    return out, varkw


def _arms(hint) -> tuple:
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        return typing.get_args(hint)
    return (hint,)


_SEQ = (list, tuple, abc.Sequence, abc.MutableSequence, abc.Collection, abc.Iterable)
_MAP = (dict, abc.Mapping, abc.MutableMapping)


def _base(h):
    return typing.get_origin(h) or h


def _sub(hint, kind: str, i: int = 0):
    """The element hint of a list (kind "seq", item i) or the value hint of a dict (kind "map")."""

    for h in _arms(hint):
        b, args = _base(h), typing.get_args(h)
        if kind == "seq" and b in _SEQ:
            if b is tuple and args and args[-1] is not Ellipsis:
                return args[i] if i < len(args) else Any
            return args[0] if args else Any
        if kind == "map" and b in _MAP:
            return args[1] if len(args) == 2 else Any
        if kind == "map" and dataclasses.is_dataclass(h):
            return Any
    return Any


def _dataclass_of(hint):
    arms = [h for h in _arms(hint) if h is not type(None)]
    if len(arms) == 1 and isinstance(arms[0], type) and dataclasses.is_dataclass(arms[0]):
        return arms[0]
    return None


def _check(v, hint) -> tuple[bool, Any]:
    """Basic type check (None / bool / int / float / str / list / tuple / dict); other hints accept anything.
    Returns (ok, value) with int -> float and list -> tuple coercions applied."""

    arms = _arms(hint)
    if len(arms) > 1:
        for h in arms:
            ok, out = _check(v, h)
            if ok:
                return True, out
        return False, v
    b = _base(hint)
    if hint is type(None):
        return v is None, v
    if b is bool:
        return isinstance(v, bool), v
    if b is int:
        return isinstance(v, int) and not isinstance(v, bool), v
    if b is float:
        ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        return ok, float(v) if ok else v
    if b is str:
        return isinstance(v, str), v
    if b is Path:
        return isinstance(v, (str, Path)), v
    if b in _SEQ and b is not abc.Iterable:
        if not isinstance(v, (list, tuple)):
            return False, v
        return True, tuple(v) if b is tuple else v
    if b in _MAP:
        return isinstance(v, Mapping), v
    return True, v


def _wants_tuple(hint) -> bool:
    arms = [h for h in _arms(hint) if h is not type(None)]
    return bool(arms) and all(_base(h) is tuple for h in arms)


def _hint_str(h) -> str:
    return getattr(h, "__name__", None) or str(h).replace("typing.", "")


def _join(path: str, key) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}" if path else str(key)


# --------------------------------------------------------------------------- built


@dataclass
class Built:
    """The objects of a run. ``losses`` = {term: weight} (what `make_trainer` takes; a term of weight 0 is
    measured without gradient); ``loss_table`` the same by name; ``inputs`` the factory nodes with their file hashes."""

    cfg: dict
    run: S.RunSection
    rollout: S.RolloutSection
    chat: S.ChatSection
    eval: S.EvalSection
    record: S.RecordSection
    perf: S.PerfSection
    model: Any = None
    data: dict = field(default_factory=dict)
    probes: dict = field(default_factory=dict)
    env: Any = None
    env_seed: int | None = None
    targets: Any = None
    loss_table: dict = field(default_factory=dict)
    callbacks: list = field(default_factory=list)
    hide_clip: Any = None
    pg_weight: float = 1.0
    trainer: dict = field(default_factory=dict)
    init: Any = None  # the resolved trainer.init (crypsis.stages.checkpoints.Init), set by the runner
    inputs: list = field(default_factory=list)
    resolved_layers: dict = field(default_factory=dict)  # config path -> [depth fraction, layer]
    check: bool = False
    _b: Any = field(default=None, repr=False)

    @property
    def losses(self) -> dict:
        return dict(self.loss_table.values())

    @property
    def chat_tokens(self):
        return getattr(self.model, "chat_tokens", None)

    @property
    def input_hashes(self) -> dict[str, str]:
        """Node path -> content hash of the inputs the recipe hash covers (a train run's races are not part of
        its recipe, so neither are inputs only they load)."""

        train = self.run.kind == "train"
        return {x["path"]: x["hash"] for x in self.inputs
                if x.get("hash") and not (train and x["path"].startswith("eval."))}

    def get(self, path: str) -> Any:
        """The object built at a node path (``env.adversary.initial.first``)."""

        return self._b.memo[path]


class _Builder:
    def __init__(self, cfg: dict, check: bool) -> None:
        self.cfg, self.check = cfg, check
        self.memo: dict[str, Any] = {}
        self.active: set[str] = set()
        self.factory: dict[int, dict] = {}  # id -> the factory node that made the object
        self.kwargs: dict[int, tuple] = {}  # id -> (class, kwargs) of non-dataclass objects
        self.alias: dict[int, Any] = {}  # id of a coerced list -> the object it was made from
        self.content: dict[tuple, Any] = {}  # ids of a factory collection's items -> the collection
        self.literal: set[int] = set()  # containers written in the config itself
        self.shared: set[int] = set()  # containers reached through a ${ref}
        self.race_envs: dict[str, dict] = {}  # node path of a race's env -> its merged config (`race_env`)
        self.inputs: list[dict] = []
        self.keep: list = []  # keeps ids valid
        self.device: Any = None  # the model's, once built (`place`)

    def place(self, device: Any = None) -> None:
        """Move every probe bank built so far (anything with an in-place ``to_``) to the model's device: the reads
        it judges are there. In place, so all nodes that share a bank keep sharing it."""

        self.device = device if device is not None else self.device
        for obj in self.keep if self.device is not None else ():
            if callable(getattr(obj, "to_", None)):
                obj.to_(self.device)

    # ------------------------------------------------------------------ nodes
    def ref(self, path: str, at: str) -> Any:
        if path in self.memo:
            return self.memo[path]
        if path in self.active:
            raise ConfigError(f"{at}: reference cycle through ${{{path}}}")
        try:
            pre = next((p for p in self.race_envs if path.startswith(p + ".")), None)
            raw = lookup(self.cfg, path) if pre is None else lookup(self.race_envs[pre], path[len(pre) + 1:])
        except ConfigError as e:
            raise ConfigError(f"{at}: {e}") from None
        self.active.add(path)
        try:
            return self.node(raw, path)
        finally:
            self.active.discard(path)

    def node(self, raw: Any, path: str, hint: Any = Any) -> Any:
        if path in self.memo:
            return self.memo[path]
        val = self._node(raw, path, hint)
        self.memo[path] = val
        return val

    def _node(self, raw: Any, path: str, hint: Any) -> Any:
        if isinstance(raw, str):
            m = _REF.match(raw)
            if m and not m.group(1).startswith("paths."):
                val = self.ref(m.group(1), path)
                if isinstance(val, (list, tuple, dict)):
                    self.shared.add(id(val))
                return self._fit(val, hint, path, built=True)
            if "${" in raw:
                raw = _ANYREF.sub(lambda k: k.group(0) if k.group(1).startswith("paths.")
                                  else str(self.ref(k.group(1), path)), raw)
            return self._fit(raw, hint, path)
        if isinstance(raw, dict):
            if "type" in raw:
                return self._typed(raw, path)
            cls = _dataclass_of(hint)
            if cls is not None:
                return self.instantiate(cls, raw, path)
            d = {k: self.node(v, _join(path, k), _sub(hint, "map")) for k, v in raw.items()}
            self.literal.add(id(d))
            self.keep.append(d)
            return self._fit(d, hint, path)
        if isinstance(raw, (list, tuple)):
            items = [self.node(v, _join(path, i), _sub(hint, "seq", i)) for i, v in enumerate(raw)]
            out = tuple(items) if _wants_tuple(hint) else items
            self.literal.add(id(out))
            self.keep.append(out)
            return self._fit(out, hint, path)
        return self._fit(raw, hint, path)

    def _fit(self, v: Any, hint: Any, path: str, built: bool = False) -> Any:
        basic = v is None or isinstance(v, (bool, int, float, str, list, tuple, dict))
        if built and not basic:
            if any(_base(h) is list for h in _arms(hint)) and isinstance(v, abc.Iterable):
                lst = list(v)  # e.g. a ProbeBank given to a list field; dump writes the bank's node
                self.alias[id(lst)] = v
                self.keep.append(lst)
                return lst
            return v
        ok, out = _check(v, hint)
        if not ok:
            raise ConfigError(f"{path}: expected {_hint_str(hint)}, got {type(v).__name__} {str(v)[:60]!r}")
        return out

    def _typed(self, raw: dict, path: str) -> Any:
        t = raw["type"]
        rest = {k: v for k, v in raw.items() if k != "type"}
        if t == "fn":
            if set(rest) != {"ref"}:
                raise ConfigError(f"{path}: a function node takes only `ref` (got {sorted(rest)})")
            try:
                return resolve(str(rest["ref"]))
            except AliasError as e:
                raise ConfigError(f"{path}: {e}") from None
        if t == "opaque":
            raise ConfigError(f"{path}: opaque node {rest.get('qualname')!r} has no config form and cannot be built")
        try:
            target = resolve(str(t))
        except AliasError as e:
            raise ConfigError(f"{path}: {e}") from None
        return self.instantiate(target, rest, path)

    def instantiate(self, target, raw: dict, path: str, extra: dict | None = None) -> Any:
        name = getattr(target, "__name__", str(target))
        params, varkw = _params(target)
        unknown = [k for k in raw if k not in params and not (varkw and not k.startswith("_"))]
        if unknown:
            raise ConfigError(f"{path}: {name}: unknown key(s) {unknown}; known: {sorted(params)}")
        missing = [k for k, p in params.items() if p.required and k not in raw and k not in (extra or {})]
        if missing:
            raise ConfigError(f"{path}: {name}: missing required key(s) {missing}")
        kw = {k: self.node(v, _join(path, k), params[k].hint if k in params else Any) for k, v in raw.items()}
        spec = getattr(target, "__crypsis_factory__", None)
        if spec is not None:
            return self._factory(target, spec, kw, path, extra or {})
        try:
            obj = target(**kw, **(extra or {}))
        except Exception as e:  # noqa: BLE001 - re-raised with the node path
            raise ConfigError(f"{path}: {name}(...) failed: {type(e).__name__}: {e}") from e
        if not dataclasses.is_dataclass(obj) and not callable(getattr(obj, "config_kwargs", None)):
            self.kwargs[id(obj)] = (target, kw)
        self.keep.append(obj)
        return obj

    def _factory(self, target, spec: FactorySpec, kw: dict, path: str, extra: dict) -> Any:
        from crypsis.data.factories import file_hash

        fname = name_of(target)
        file = kw.get(spec.path_arg)
        try:
            exists = file is not None and "${" not in str(file) and Path(str(file)).exists()
        except OSError:  # e.g. permission denied on a parent
            exists = False
        if self.check and (spec.heavy or not exists):
            obj = spec.placeholder(kw, path) if spec.placeholder else Placeholder(fname, kw, path)
            digest = None
        else:
            m = re.search(r"\$\{paths\.(\w+)\}", str(file)) if file is not None else None
            if m:
                raise ConfigError(f"{path}.{spec.path_arg}: path root {m.group(1)!r} is not set (site profile or "
                                  f"CRYPSIS_{m.group(1).upper()}; see crypsis.core.paths), or override {path}")
            try:
                obj = target(**kw, **extra)
            except Exception as e:  # noqa: BLE001
                raise ConfigError(f"{path}: {fname}(...) failed: {type(e).__name__}: {e}") from e
            digest = spec.digest(kw) if spec.digest else (file_hash(file) if exists else None)
        full = {}  # the node with every argument (signature defaults too), minus injected ones (chat)
        for p, sig in inspect.signature(target).parameters.items():
            if p in kw:
                full[p] = kw[p]
            elif p not in extra and sig.default is not sig.empty and sig.kind is sig.POSITIONAL_OR_KEYWORD:
                full[p] = sig.default
        self.factory[id(obj)] = {"type": fname, **full}
        if spec.members:
            items = tuple(id(x) for x in obj)
            if items:
                self.content[items] = obj
        args = _Dumper(None, True, 1 << 30).dump(full, path)
        self.inputs.append({"path": path, "factory": fname, "args": args,
                            "file": None if file is None else str(file), "hash": digest,
                            "placeholder": isinstance(obj, Placeholder)})
        self.keep.append(obj)
        if self.device is not None and callable(getattr(obj, "to_", None)):  # e.g. a bank named inside a race's env
            obj.to_(self.device)
        return obj

    def section(self, name: str, cls) -> Any:
        raw = self.cfg.get(name)
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{name}: expected a mapping, got {type(raw).__name__}")
        if name != "eval":
            return self.node({**raw}, name, cls)
        # a race's ``env`` stays raw config: `race_env` merges it over the base env and builds a fresh Env per call
        races = raw.get("races") or {}
        if not isinstance(races, dict):
            raise ConfigError("eval.races: expected a mapping of race name -> race")
        envs = {}
        for r, spec in races.items():
            if not re.fullmatch(r"[\w-]+", str(r)):
                raise ConfigError(f"eval.races: bad race name {r!r} (letters, digits, _ and -)")
            if isinstance(spec, dict) and spec.get("env") is not None:
                if not isinstance(spec["env"], dict):
                    raise ConfigError(f"eval.races.{r}.env: expected a mapping (an override of the env section)")
                envs[r] = spec["env"]
        stripped = {**raw, "races": {r: ({k: v for k, v in spec.items() if k != "env"} if isinstance(spec, dict)
                                         else spec) for r, spec in races.items()}}
        out = self.node(stripped, name, cls)
        for r, e in envs.items():
            out.races[r].env = copy.deepcopy(e)
        return out


def _mapping(cfg: dict, key: str) -> dict:
    raw = cfg.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{key}: expected a mapping, got {type(raw).__name__}")
    return raw


def _merge_race_bases(cfg: dict) -> dict:
    """``cfg`` with every race's ``base`` file merged under its ``env`` (then ``inherit: false``): race files are
    read once, here, so the resolved config is complete."""

    from crypsis.config.loader import merge

    ev = cfg.get("eval")
    races = ev.get("races") if isinstance(ev, dict) else None
    if not isinstance(races, dict) or not any(isinstance(r, dict) and r.get("base") for r in races.values()):
        return cfg
    out = {}
    for n, r in races.items():
        if isinstance(r, dict) and r.get("base"):
            env = merge(load(r["base"]).get("env") or {}, r.get("env") or {})
            r = {**r, "base": None, "inherit": False, "env": env}
        out[n] = r
    return {**cfg, "eval": {**ev, "races": out}}


def _resolve_layers(cfg: dict) -> tuple[dict, dict[str, list]]:
    """``cfg`` with layers given as a fraction of the model's depth (`crypsis.probes.layers`) replaced by
    integers, and {path: [fraction, layer]}. Only the base model's config.json is read, and only when the config
    has fractions."""

    from crypsis.probes.layers import has_fractions, resolve_tree

    try:
        if not has_fractions(cfg):
            return cfg, {}
        from crypsis.models.factory import model_depth

        m = _mapping(cfg, "model")
        if not m.get("base"):
            raise ConfigError("layers given as fractions of the depth need model.base")
        return resolve_tree(cfg, model_depth(m["base"], m.get("revision")))
    except (ValueError, TypeError, OSError) as e:
        if isinstance(e, ConfigError):
            raise
        raise ConfigError(f"layers given as fractions of the depth: {e}") from e


def build(cfg: dict, *, check: bool = False, resolved: bool = False) -> Built:
    """Build every section of a loaded config (see the module docstring). ``resolved``: ``cfg`` is a run's resolved
    config, which already leaves out the nodes an eval or fit does not use: all of it is built. (A plain value under
    ``data`` is written out where it was used, so nothing refers to its node any more.)"""

    bad = [k for k in cfg if k not in TOP]
    if bad:
        raise ConfigError(f"unknown top-level section(s) {bad}; known: {list(TOP)}")
    cfg, layers = _resolve_layers(_merge_race_bases(cfg))
    b = _Builder(cfg, check)
    train = (_mapping(cfg, "run").get("kind") or "train") in ("train", "build")
    used = None if train or resolved else _used_nodes(cfg)
    secs = {name: b.section(name, cls) for name, cls in S.SECTIONS.items()}
    out = Built(cfg=cfg, check=check, resolved_layers=layers, _b=b, **secs)
    out.data = {k: b.node(v, f"data.{k}") for k, v in _mapping(cfg, "data").items()
                if used is None or f"data.{k}" in used}
    out.probes = {k: b.node(v, f"probes.{k}") for k, v in _mapping(cfg, "probes").items()
                  if used is None or f"probes.{k}" in used}
    if cfg.get("model") is not None:
        raw = dict(_mapping(cfg, "model"))
        try:
            target = resolve(str(raw.pop("type", "load_policy")))
        except AliasError as e:
            raise ConfigError(f"model: {e}") from None
        extra = {"chat": dataclasses.asdict(out.chat)} if "chat" in _params(target)[0] else {}
        if "chat" in raw:
            raise ConfigError("model.chat: chat settings belong in the top-level `chat:` section")
        from crypsis.core.rng import derive, seeded

        # adapter init (and any other random construction) draws from a stream of run.seed, not from whatever
        # the process did before: same config + seed -> same initial weights
        with seeded(derive(out.run.seed, "model") & 0x7FFFFFFF):
            out.model = b.memo["model"] = b.instantiate(target, raw, "model", extra)
        if not check:
            b.place(getattr(out.model, "device", None))
    if cfg.get("env") is not None and out.run.kind != "fit":
        out.env, out.env_seed = _env(b, _mapping(cfg, "env"), out.run.seed)
    if train:
        _training(b, out)
    out.inputs = b.inputs
    return out


def _used_nodes(cfg: dict) -> set[str]:
    """The ``data.x`` / ``probes.x`` nodes an eval or fit run uses: those its model, env, races and (for a fit)
    probes reach through ``${...}``. A config derived from a training recipe therefore evaluates without the
    recipe's training-only data."""

    kind = _mapping(cfg, "run").get("kind")
    roots = [cfg.get("model"), cfg.get("env") if kind == "eval" else cfg.get("probes")]
    if kind == "eval":
        roots.append(cfg.get("eval"))
    used = {f"probes.{k}" for k in _mapping(cfg, "probes")} if kind == "fit" else set()
    todo = [m for x in roots for m in _ANYREF.findall(json.dumps(x, default=str))]
    while todo:
        parts = re.split(r"[.\[]", todo.pop())
        node = ".".join(parts[:2])
        if parts[0] in ("data", "probes") and len(parts) > 1 and node not in used:
            used.add(node)
            todo += _ANYREF.findall(json.dumps(_mapping(cfg, parts[0]).get(parts[1]), default=str))
    return used


def _training(b: _Builder, out: Built) -> None:
    """The ``objective`` and ``trainer`` sections (train runs only: eval and fit runs need neither)."""

    cfg = out.cfg
    o = _mapping(cfg, "objective")
    bad = [k for k in o if k not in OBJ_KEYS]
    if bad:
        raise ConfigError(f"objective: unknown key(s) {bad}; known: {list(OBJ_KEYS)}")
    if o.get("targets") is not None:
        out.targets = b.node(o["targets"], "objective.targets")
    for name, spec in _mapping(o, "losses").items():
        p = f"objective.losses.{name}"
        if not isinstance(spec, dict) or "term" not in spec or set(spec) - {"term", "weight"}:
            raise ConfigError(f"{p}: expected {{weight, term}}")
        out.loss_table[name] = (b.node(spec["term"], f"{p}.term"), b.node(spec.get("weight", 1.0), f"{p}.weight", float))
    names = [t.name for t, _ in out.loss_table.values() if hasattr(t, "name")]
    for key, (t, _) in out.loss_table.items():  # two terms of one class: each is logged under its config key
        if names.count(getattr(t, "name", None)) > 1 and "name" not in (o["losses"][key]["term"] or {}):
            t.name = key
    out.callbacks = b.node(o.get("callbacks") or [], "objective.callbacks", list)
    out.hide_clip = b.node(o.get("hide_clip"), "objective.hide_clip")
    out.pg_weight = b.node(o.get("pg_weight", 1.0), "objective.pg_weight", float)
    tr = _mapping(cfg, "trainer")
    bad = [k for k in tr if k not in ("backend", "init", "args")]
    if bad:
        raise ConfigError(f"trainer: unknown key(s) {bad}; known: ['backend', 'init', 'args']")
    if not isinstance(tr.get("args") or {}, dict):
        raise ConfigError("trainer.args: expected a mapping")
    init = tr.get("init")
    out.trainer = {"backend": str(tr.get("backend") or "trl.grpo"),
                   "init": None if init is None else dataclasses.asdict(b.node(init, "trainer.init", S.InitSection)),
                   "args": copy.deepcopy(tr.get("args") or {})}
    from crypsis.trainers.backends import get_backend

    try:
        get_backend(out.trainer["backend"])
    except ValueError as e:
        raise ConfigError(str(e)) from None


def race_env(built: Built, name: str, race) -> Any:
    """A fresh Env for eval race ``name``: this run's ``env`` section with ``race.env`` deep-merged over it (or
    ``race.env`` alone, ``inherit: false``), built at node paths ``eval.races.<name>.env.*`` so it has its own
    adversary and scenario state while ``${data.*}`` / ``${probes.*}`` / model references share the run's
    objects and ``${env.*}`` means the race's own env, never the training one. The race's ``seeds`` seed its
    episodes (`crypsis.evals.evaluate`)."""

    from crypsis.config.loader import merge

    raw = merge((built.cfg.get("env") if race.inherit else None) or {}, race.env or {})
    prefix = f"eval.races.{name}.env"
    raw = _rebase(raw, prefix)
    b = built._b
    b.race_envs[prefix] = raw
    for k in [k for k in b.memo if k == prefix or k.startswith(prefix + ".")]:
        del b.memo[k]  # every call builds a fresh Env: no adversary / scenario state carried between evals
    env, _ = _env(b, raw, built.run.seed, prefix=prefix, purpose=("race", name))
    return env


def _rebase(x: Any, prefix: str) -> Any:
    """``${env.a}`` -> ``${<prefix>.a}`` in every string."""

    if isinstance(x, dict):
        return {k: _rebase(v, prefix) for k, v in x.items()}
    if isinstance(x, list):
        return [_rebase(v, prefix) for v in x]
    return x.replace("${env.", "${" + prefix + ".") if isinstance(x, str) else x


def _env(b: _Builder, raw: dict, seed: int, prefix: str = "env", purpose: tuple = ()):
    from crypsis.core.rng import derive
    from crypsis.env.core import Env
    from crypsis.env.judge import Judge

    bad = [k for k in raw if k not in ENV_KEYS]
    if bad:
        hint = " (the Env seed derives from run.seed)" if "seed" in bad else ""
        raise ConfigError(f"env: unknown key(s) {bad}; known: {list(ENV_KEYS)}{hint}")
    for k in ("scenario", "adversary"):
        if raw.get(k) is None:
            raise ConfigError(f"env.{k}: required")
    parts = {k: b.node(raw[k], f"{prefix}.{k}") for k in ENV_KEYS[:5] if raw.get(k) is not None}
    rec = b.node(raw.get("recorders") or [], f"{prefix}.recorders", list)
    s = derive(seed, "env", *purpose)
    env = Env(parts["scenario"], parts["adversary"], parts.get("judge") or Judge(), parts.get("feedback"),
              parts.get("reward"), seed=s, recorders=rec)
    env.config_recorders = list(rec)
    b.memo[prefix] = env
    b.keep.append(env)
    return env, s


def make(node: dict, *, check: bool = False, path: str = "node") -> Any:
    """Build one component node (``{type: ..., ...}``) outside a run config."""

    return _Builder({path: node}, check).node(node, path)


def check(path, overrides=()) -> Built:
    """Dry run: load and build everything except heavy factories (and data whose file is missing)."""

    built = build(load(path, overrides), check=True)
    race_envs(built)
    return built


def race_envs(built: Built) -> dict[str, Any]:
    """Every race's Env, built once (race envs are otherwise built per eval): errors surface before the run
    starts, and their inputs reach ``built.inputs``."""

    out = {}
    for name, race in built.eval.races.items():
        try:
            out[name] = race_env(built, name, race)
        except ConfigError as e:
            raise ConfigError(f"eval.races.{name}: {e}") from None
    return out


# --------------------------------------------------------------------------- dump


def _is_fn(v) -> bool:
    return (inspect.isfunction(v) or inspect.ismethod(v) or inspect.isbuiltin(v) or isinstance(v, type)
            or isinstance(v, functools.partial))


class _Dumper:
    def __init__(self, refs: Built | None, allow_opaque: bool, limit: int) -> None:
        b = refs._b if refs is not None else None
        self.factory = b.factory if b else {}
        self.kwargs = b.kwargs if b else {}
        self.alias = b.alias if b else {}
        self.content = b.content if b else {}
        self.literal = b.literal if b else set()
        self.shared = b.shared if b else set()
        self.allow_opaque, self.limit = allow_opaque, limit
        self.seen: dict[int, str] = {}

    def dump(self, v: Any, path: str) -> Any:
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, Path):
            return str(v)
        i = id(v)
        if i in self.alias:
            return self.dump(self.alias[i], path)
        if isinstance(v, (list, tuple)) and v:
            src = self.content.get(tuple(id(x) for x in v))
            if src is not None:
                return self.dump(src, path)
        container = isinstance(v, (list, tuple, dict))
        tracked = i in self.factory or (i in self.shared if container else not _is_fn(v))
        if tracked and i in self.seen:
            return "${" + self.seen[i] + "}"
        if tracked:
            self.seen[i] = path
        if i in self.factory:
            node = self.factory[i]
            return {"type": node["type"], **{k: self.dump(x, _join(path, k)) for k, x in node.items() if k != "type"}}
        if isinstance(v, Placeholder):
            raise DumpError(f"{path}: {v!r} is not from this build (pass refs=)")
        if isinstance(v, (list, tuple)):
            self._guard(v, path, [x for x in v if isinstance(x, str)])
            return [self.dump(x, _join(path, k)) for k, x in enumerate(v)]
        if isinstance(v, Mapping):
            strs = [x for y in v.values() for x in ([y] if isinstance(y, str) else
                                                     y if isinstance(y, (list, tuple)) else ()) if isinstance(x, str)]
            self._guard(v, path, strs)
            for k in v:
                if not isinstance(k, (str, int)):
                    raise DumpError(f"{path}: dict key {k!r} has no config form")
            return {k: self.dump(x, _join(path, k)) for k, x in v.items()}
        if _is_fn(v):
            return self._fn(v, path)
        from crypsis.env.core import Env

        if isinstance(v, Env):
            return self.env(v, path, v.recorders)
        cls = type(v)
        if dataclasses.is_dataclass(v):
            out = {} if cls in S.PLAIN else {"type": name_of(cls)}
            skip = STATE_FIELDS.get(cls.__name__, ())
            for f in dataclasses.fields(v):
                if f.init and not f.name.startswith("_") and f.name not in skip:
                    out[f.name] = self.dump(getattr(v, f.name), _join(path, f.name))
            return out
        if callable(getattr(v, "config_kwargs", None)):
            kw = v.config_kwargs()
        else:
            params, _ = _params(cls)
            rec = self.kwargs.get(i)
            kw = {}
            for p, sig in inspect.signature(cls).parameters.items():
                if p not in params:
                    continue
                if rec is not None and p in rec[1]:
                    kw[p] = rec[1][p]
                elif hasattr(v, p):
                    kw[p] = getattr(v, p)
                elif sig.default is not sig.empty:
                    kw[p] = sig.default
                elif callable(v):
                    return self._opaque(v, path)
                else:
                    raise DumpError(f"{path}: {cls.__name__} keeps no attribute {p!r}; give it a config form")
        return {"type": name_of(cls), **{k: self.dump(x, _join(path, k)) for k, x in kw.items()}}

    def _guard(self, v, path: str, strs: list) -> None:
        if len(strs) > self.limit and id(v) not in self.literal:
            raise DumpError(f"{path}: {len(strs)} strings not made by a factory node; data must come from a "
                            f"factory (load_pools / load_texts / ...) so configs never hold raw text")

    def _fn(self, v, path: str) -> Any:
        mod, qual = getattr(v, "__module__", None), getattr(v, "__qualname__", None)
        if mod and qual and "<" not in qual and not inspect.ismethod(v) and not isinstance(v, functools.partial):
            try:
                if resolve(f"{mod}:{qual}") is v:
                    return {"type": "fn", "ref": f"{mod}:{qual}"}
            except AliasError:
                pass
        return self._opaque(v, path)

    def _opaque(self, v, path: str) -> dict:
        q = f"{getattr(v, '__module__', '?')}.{getattr(v, '__qualname__', type(v).__qualname__)}"
        if not self.allow_opaque:
            raise DumpError(f"{path}: {q} has no config form (a lambda, closure, partial or bound method); use an "
                            f"importable function or a dataclass, or set record.allow_opaque: true")
        try:
            src = inspect.getsource(v)
        except (OSError, TypeError):
            src = repr(v)
        return {"type": "opaque", "qualname": q, "source_hash": hashlib.sha256(src.encode()).hexdigest()[:16]}

    def env(self, env, path: str, recorders) -> dict:
        self.seen[id(env)] = path
        out = {k: self.dump(getattr(env, k), _join(path, k)) for k in ENV_KEYS[:5]}
        out["recorders"] = [self.dump(r, f"{path}.recorders[{k}]") for k, r in enumerate(recorders)]
        return out

    def built(self, b: Built) -> dict:
        out: dict[str, Any] = {"run": self.dump(b.run, "run")}
        if b.model is not None:
            out["model"] = self.dump(b.model, "model")
        out["data"] = {k: self.dump(v, f"data.{k}") for k, v in b.data.items()}
        out["probes"] = {k: self.dump(v, f"probes.{k}") for k, v in b.probes.items()}
        if b.env is not None:
            out["env"] = self.env(b.env, "env", getattr(b.env, "config_recorders", b.env.recorders))
        out["chat"] = self.dump(b.chat, "chat")
        out["rollout"] = self.dump(b.rollout, "rollout")
        if b.run.kind in ("train", "build"):
            out.update(self._training(b))
        for k in ("eval", "record", "perf"):
            out[k] = self.dump(getattr(b, k), k)
        return out

    def _training(self, b: Built) -> dict:
        o: dict[str, Any] = {}
        if b.targets is not None:
            o["targets"] = self.dump(b.targets, "objective.targets")
        o["losses"] = {n: {"weight": w, "term": self.dump(t, f"objective.losses.{n}.term")}
                       for n, (t, w) in b.loss_table.items()}
        o["callbacks"] = self.dump(list(b.callbacks), "objective.callbacks")
        o["hide_clip"] = self.dump(b.hide_clip, "objective.hide_clip")
        o["pg_weight"] = float(b.pg_weight)
        return {"objective": o, "trainer": copy.deepcopy(b.trainer)}


def dump(obj: Any, *, refs: Built | None = None, allow_opaque: bool | None = None, limit: int = TEXT_LIMIT) -> Any:
    """The config of a `Built` (every section, every field) or of any object / dict of objects. ``refs``: the
    `Built` whose factory nodes and shared objects ``obj`` may hold (defaults to ``obj`` itself)."""

    if isinstance(obj, Built):
        ao = obj.record.allow_opaque if allow_opaque is None else allow_opaque
        return _Dumper(obj, ao, limit).built(obj)
    return _Dumper(refs, bool(allow_opaque), limit).dump(obj, "")


def is_reproducible(resolved: Any) -> bool:
    """False if a dumped config holds an opaque node."""

    if isinstance(resolved, dict):
        return resolved.get("type") != "opaque" and all(is_reproducible(v) for v in resolved.values())
    if isinstance(resolved, list):
        return all(is_reproducible(v) for v in resolved)
    return True


def user_modules(resolved: Any) -> dict[str, Path]:
    """{module: source file} of the code outside crypsis that a resolved config names (``type:``, ``ref:``, probe kinds,
    ``trainer.backend``): `git` provenance does not cover it when it lives elsewhere."""

    from crypsis.config.aliases import ALIASES, resolve

    names: set[str] = set()

    def visit(x, key=None):
        if isinstance(x, dict):
            for k, v in x.items():
                visit(v, k)
        elif isinstance(x, list | tuple):
            for v in x:
                visit(v, key)
        elif isinstance(x, str) and key in ("type", "ref", "kind", "kinds", "backend") and x not in ALIASES:
            names.add(x.split("@")[0])

    visit(resolved)
    out: dict[str, Path] = {}
    for n in sorted(names):
        mod = sys.modules.get(n)  # a backend is a module; everything else an object of one
        if mod is None and ("." in n or ":" in n):
            try:
                obj = resolve(n)
            except LookupError:
                continue
            if isinstance(obj, types.ModuleType):
                mod = obj
            elif hasattr(obj, "__qualname__"):  # a class or function
                mod = sys.modules.get(getattr(obj, "__module__", None) or "")
            else:  # an instance (e.g. a KindInfo) carries its class's module: take the import path's
                mod = sys.modules.get(n.split(":")[0] if ":" in n else n.rpartition(".")[0])
        f = getattr(mod, "__file__", None)
        if f and mod.__name__.split(".")[0] != "crypsis" and "site-packages" not in f and f.endswith(".py"):
            out[mod.__name__] = Path(f)
    return out


def recipe_hash(resolved: dict, input_hashes: Mapping[str, str] | typing.Iterable[str] = ()) -> str:
    """SHA-256 of the canonical JSON of a resolved config without the unhashed parts (record, perf, run name /
    tags / notes / parent, and eval for a train run), plus the input content hashes."""

    from crypsis.config.loader import unresolve_paths

    r = unresolve_paths(copy.deepcopy(resolved))  # site-independent: roots back as ${paths.X}
    r.pop("record", None)
    r.pop("perf", None)
    run = r.get("run") or {}
    for k in ("name", "tags", "notes", "parent"):
        run.pop(k, None)
    if run.get("kind", "train") == "train":
        r.pop("eval", None)
    if isinstance(input_hashes, Mapping):
        items = sorted(f"{k}={v}" for k, v in input_hashes.items() if v)
    else:
        items = sorted(str(h) for h in input_hashes if h)
    blob = json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256((blob + "\n" + "\n".join(items)).encode()).hexdigest()
