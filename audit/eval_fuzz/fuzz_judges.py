"""監修（C）：評価の入口（cases/r0_eval.py）の全ての判定の関数に、異常なデータを与えて「合格」が返らないことを確かめる。
保存した JSON の runs を土台に、1 つずつ壊す。--quick でない JSON を使う。
usage: PYTHONPATH=<対象のツリー> python fuzz_judges.py docs/figures/r0_eval_<構成>.json [...]"""
import copy, json, math, sys
from cases import r0_eval as E

NAN = float("nan")


def passed(v):
    p = v.get("pass", v.get("verdict")) if isinstance(v, dict) else v
    return p is True or (isinstance(p, str) and p.upper() == "PASS")


def poison(o, val):
    """Every float in a run replaced by ``val`` (ints, strings, keys of the configuration kept)."""
    if isinstance(o, float):
        return val
    if isinstance(o, list):
        return [poison(x, val) for x in o]
    if isinstance(o, dict):
        return {k: (v if k in ("n", "N", "cfl", "t", "args", "offset", "dy", "dx", "ratio", "U") else poison(v, val))
                for k, v in o.items()}
    return o


def mutations(runs, keys, conf):
    own = [k for k in keys if "|%s|" % conf["name"] in k + "|"]
    others = [k for k in keys if any("|%s|" % c in k + "|" for c in E.CONFIGS if c != conf["name"])]
    mine = own or [k for k in keys if k not in others]
    yield "all this configuration's runs failed (values kept)", {k: dict(runs[k], failed="blow-up") for k in mine}, []
    yield "one run failed (values kept)", {mine[0]: dict(runs[mine[0]], failed="blow-up")}, []
    yield "one run failed with tiny values", {mine[-1]: dict(poison(runs[mine[-1]], 1e-30), failed="blow-up")}, []
    yield "one run all NaN", {mine[0]: poison(runs[mine[0]], NAN)}, []
    yield "all runs NaN", {k: poison(runs[k], NAN) for k in mine}, []
    yield "one run missing", {}, [mine[0]]
    yield "last run missing", {}, [mine[-1]]
    yield "all this configuration's runs missing", {}, mine
    yield "one run is an empty dict", {mine[0]: {}}, []
    if others:
        yield "all comparison runs missing", {}, others
        yield "one comparison run missing", {}, [others[0]]
        yield "all comparison runs failed", {k: dict(runs[k], failed="blow-up") for k in others}, []
    yield "no runs at all", {}, list(keys)


for path in sys.argv[1:]:
    doc = json.load(open(path))
    conf, runs = doc["config"], doc["runs"]
    print("== %s (%s, quick=%s)" % (path, conf.get("name"), doc.get("quick")))
    for row, spec in E.ROWS.items():
        judge = spec[1]
        keys = [k for k in runs if k.split("|")[0] in (row, row + "s", row + "d", row + "long")]
        if not keys:
            keys = [k for k in runs if k.startswith(row)]
        if row in ("R3", "R4"):
            keys = list(runs)
        try:
            base = judge(conf, runs, False)
        except Exception as exc:  # noqa: BLE001
            print("  %-4s base judge raises on the stored data: %s" % (row, repr(exc)[:90]))
            continue
        if not keys:
            print("  %-4s stored verdict %s; no stored runs to mutate" % (row, base.get("pass", base.get("verdict"))))
            continue
        bad = []
        for name, change, drop in mutations(runs, keys, conf):
            res = copy.copy(runs)
            for k in drop:
                res.pop(k, None)
            res.update(change)
            try:
                v = judge(conf, res, False)
            except Exception:  # noqa: BLE001 (evaluate() records an error, not a pass)
                continue
            if passed(v):
                bad.append(name)
        print("  %-4s stored %-5s | returns PASS for broken data: %s" % (row, base.get("pass", base.get("verdict")), "; ".join(bad) or "none"))
