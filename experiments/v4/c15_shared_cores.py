"""C15(1) -- how many constructs share set-A cores between the twins, keyed three ways.

Read-only on phase_battery. A core's identity can be keyed by
  (a) core_id ("For/c3"): an index within the twin's draw, so c3 in twin 1 and c3 in twin 2
      are different cores unless their axes agree -- this keying is shown to be meaningless;
  (b) the axes as recorded, per prompt: a core is the set of axes dicts its prompts carry
      (the `access` axis is rewritten to `self_attribute` in method scope, so one core can
      carry two dicts);
  (c) the axes with the scope-dependent rewrite undone (self_attribute -> attribute), one
      dict per core.
Two cores are shared when their keys are equal; for (b) a variant "any overlap" is also given.

    .venv/bin/python experiments/v4/c15_shared_cores.py
"""

import collections
import gzip
import json
import pathlib
import statistics as st
from profilebattery.paths import data_root

PB = data_root() / "phase_battery"
OUT = data_root() / "validation/paper1_v4/c15"


def cores(path):
    by = collections.defaultdict(set)
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        by[r["core_id"]].add(json.dumps(r["axes"], sort_keys=True))
    return by


def norm(sig):
    d = json.loads(sig)
    d = {k: ("attribute" if v == "self_attribute" else v) for k, v in d.items()}
    return json.dumps(d, sort_keys=True)


def main():
    man = json.loads((PB / "MANIFEST.json").read_text())
    stems = sorted(p.name[: -len("_A.jsonl.gz")] for p in (PB / "twin1").glob("*_A.jsonl.gz"))
    rows = {}
    for s in stems:
        c1, c2 = cores(PB / "twin1" / f"{s}_A.jsonl.gz"), cores(PB / "twin2" / f"{s}_A.jsonl.gz")
        k_id = len(set(c1) & set(c2))
        exact1 = {frozenset(v) for v in c1.values()}
        exact2 = {frozenset(v) for v in c2.values()}
        n1 = {frozenset(norm(x) for x in v) for v in c1.values()}
        n2 = {frozenset(norm(x) for x in v) for v in c2.values()}
        all1 = set().union(*c1.values())
        any_overlap = sum(1 for v in c1.values() if v & set().union(*c2.values()))
        rows[s] = {"n_cores": [len(c1), len(c2)],
                   "shared_by_core_id": k_id,
                   "shared_by_axes_exact": len(exact1 & exact2),
                   "shared_by_axes_normalised": len(n1 & n2),
                   "shared_by_axes_any_overlap": any_overlap,
                   "distinct_normalised_t1": len(n1)}
    out = {"n_constructs": len(rows), "keyings": {}}
    for k in ("shared_by_core_id", "shared_by_axes_exact", "shared_by_axes_normalised",
              "shared_by_axes_any_overlap"):
        v = [r[k] for r in rows.values()]
        out["keyings"][k] = {"share_none": sum(x == 0 for x in v),
                             "share_some": sum(0 < x < 8 for x in v),
                             "share_all_8": sum(x >= 8 for x in v),
                             "mean_shared": round(st.mean(v), 3)}
    out["constructs_where_keyings_differ"] = {
        s: r for s, r in rows.items()
        if len({r["shared_by_axes_exact"], r["shared_by_axes_normalised"],
                r["shared_by_axes_any_overlap"]}) > 1}
    out["constructs_with_fewer_than_8_distinct_cores"] = {
        s: r["distinct_normalised_t1"] for s, r in rows.items() if r["distinct_normalised_t1"] < 8}
    out["per_construct"] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "C15_shared_cores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_construct"}, indent=1))


if __name__ == "__main__":
    main()
