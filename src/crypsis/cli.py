"""The crypsis command line.

    crypsis run <config.yaml> [key=value ...] [--root DIR]     build, record and run (run.kind: fit | train | eval)
    crypsis run --resume <run dir> [record.*=... perf.*=...]   continue a run from its resolved config
    crypsis check <config.yaml> [key=value ...] [--print]      dry run (no model, no data); --print the resolved config
    crypsis runs ls [--root DIR] [--tag T] [--kind K]          runs under the runs root
    crypsis runs show <run dir>                                config, status, lineage, sessions
    crypsis runs diff <run dir> <run dir>                      resolved-config and manifest diff
    crypsis runs mirror <run dir> [wandb.k=v ...]              replay metrics.jsonl into wandb (keys under record.mirror)

Overrides use the config syntax: ``a.b[0].c=v`` sets, ``+a.b=v`` adds, ``~a.b`` deletes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _runs_root(root):
    from crypsis.stages.runner import runs_root as rr

    return rr(root)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crypsis", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="build, record and run a config")
    r.add_argument("config", nargs="?")
    r.add_argument("overrides", nargs="*")
    r.add_argument("--resume", default=None, help="a run directory to continue")
    r.add_argument("--root", default=None, help="runs root (default: the site's runs path)")

    c = sub.add_parser("check", help="dry run: load and build without model or data")
    c.add_argument("config")
    c.add_argument("overrides", nargs="*")
    c.add_argument("--print", dest="show", action="store_true", help="print the resolved config")

    rs = sub.add_parser("runs", help="inspect recorded runs")
    rsub = rs.add_subparsers(dest="rcmd", required=True)
    ls = rsub.add_parser("ls")
    ls.add_argument("--root", default=None)
    ls.add_argument("--tag", default=None)
    ls.add_argument("--kind", default=None)
    sh = rsub.add_parser("show")
    sh.add_argument("run")
    df = rsub.add_parser("diff")
    df.add_argument("a")
    df.add_argument("b")
    mi = rsub.add_parser("mirror")
    mi.add_argument("run")
    mi.add_argument("overrides", nargs="*")

    a, rest = ap.parse_known_args(argv)  # overrides may follow options: `run cfg.yaml --root X k=v`
    if rest:
        if any(x.startswith("-") for x in rest) or not hasattr(a, "overrides"):
            ap.error(f"unrecognized arguments: {' '.join(rest)}")
        a.overrides = [*a.overrides, *rest]
    if a.cmd == "run":
        from crypsis.stages.runner import run

        if a.resume is None and a.config is None:
            ap.error("run: give a config file or --resume <run dir>")
        if a.resume is not None and a.config is not None:  # `run --resume DIR k=v`: the first override lands here
            a.overrides = [a.config, *a.overrides]
            a.config = None
        path = run(a.config, a.overrides, resume=a.resume, root=a.root)
        print(path)
        return 0
    if a.cmd == "check":
        from crypsis import config as C
        from crypsis.stages.runner import check

        built = check(a.config, a.overrides)
        resolved = C.dump(built)
        h = C.recipe_hash(resolved, built.input_hashes)
        if a.show:
            print(C.pretty(resolved))
        missing = [x["path"] for x in built.inputs if x.get("placeholder")]
        for x in built.inputs:
            f = (x.get("args") or {}).get("path")
            if x.get("placeholder") and isinstance(f, str) and "/" in f and not Path(f).exists():
                print(f"warning: {x['path']}: {f} does not exist here")
        print(f"ok: kind={built.run.kind} name={built.run.name} recipe_hash={h[:12]}"
              + (f" (not built here: {', '.join(missing)})" if missing else ""))
        return 0
    from crypsis.runs import commands as K

    if a.rcmd == "ls":
        print(K.format_ls(K.ls(_runs_root(a.root), tag=a.tag, kind=a.kind)))
    elif a.rcmd == "show":
        print(K.show(a.run))
    elif a.rcmd == "diff":
        print(K.diff(a.a, a.b))
    elif a.rcmd == "mirror":
        from crypsis.config.loader import apply_override
        from crypsis.runs import RunDir

        cfg = {"record": dict(RunDir.open(a.run).resolved.get("record") or {})}
        for o in a.overrides:
            op = o[0] if o[:1] in "+~" else ""
            body = o[len(op):]
            apply_override(cfg, op + (body if body.startswith("record.") else f"record.mirror.{body}"))
        n = K.mirror(a.run, (cfg["record"].get("mirror") or {}))
        print(f"mirrored {n} rows")
    return 0


def entry() -> int:
    """The command line: a mistake in a config is one message, not a traceback."""

    from crypsis.config import ConfigError
    from crypsis.runs import RecipeChanged

    try:
        return main()
    except (ConfigError, RecipeChanged) as e:
        print(f"crypsis: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
