"""C20b (Paper 1 v4): Table B.3, the overlap from k cores by kind of construct, the twelve on 480 prompts.

Table B.3 (Table B.4 until draft 0.80) gives, by the generator's family and by whether a core's
form stands before the read site, the median overlap of the twins' carrier sets from k = 1, 2, 4
cores, the median twin ceiling, and the ratios to it; and the rank correlation of `cores_differ`
with the one-core ratio. Its version-1 form is `core_curve_by_kind.py`'s `CORE_CURVE_BY_KIND`.

Here the same over the 169, with the twelve constructs of D14 replaced by their rows on the 480
indented prompts from `c20_table2_for.py` (`TABLE2_v4.json`, `twelve.<c>.new`). Family, group and
`cores_differ` are those of `CORE_CURVE_BY_KIND.csv`: they describe set A's prompts, which D14 does
not change. No model, no record.

On 5 Dec this table was assembled without a script (`c20/TABLE_B4_BY_KIND_v4.json`); this script
writes it again, and `TABLE_B3_BY_KIND_v4.json` reproduces every value of that file.

    PYTHONPATH=. python experiments/v4/c20b_table_b3_by_kind.py
"""
from __future__ import annotations

import csv
import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

from profilebattery.paths import data_root

D = data_root() / "validation"
KS = (1, 2, 4)


def main():
    rows = {r["construct"]: r for r in csv.DictReader(open(D / "paper1/core_curve/CORE_CURVE_BY_KIND.csv"))}
    twelve = json.loads((D / "paper1_v4/c20/TABLE2_v4.json").read_text())["twelve"]
    table = []
    for c, r in sorted(rows.items()):
        src = twelve[c]["new"] if c in twelve else {k: float(v) for k, v in r.items()
                                                    if k == "twin_ceiling" or k.startswith("k")}
        table.append({"construct": c, "family": r["family"], "group": r["group"],
                      "cores_differ": float(r["cores_differ"]), "replaced": c in twelve,
                      "twin_ceiling": float(src["twin_ceiling"]),
                      **{f"k{k}": float(src[f"k{k}_mean"]) for k in KS},
                      **{f"k{k}_ratio": float(src[f"k{k}_ratio"]) for k in KS}})
    assert sum(t["replaced"] for t in table) == len(twelve), "a construct of the twelve is missing"

    def block(sel):
        out = {"n": len(sel), "ceiling": round(float(np.median([t["twin_ceiling"] for t in sel])), 3)}
        for k in KS:
            out[f"k{k}"] = round(float(np.median([t[f"k{k}"] for t in sel])), 3)
        for k in KS:
            out[f"k{k}_ratio"] = round(float(np.median([t[f"k{k}_ratio"] for t in sel])), 3)
        return out

    some = [t for t in table if t["group"] == "some"]
    doc = {"what": "Table B.3 (Table B.4 until draft 0.80) by family and by group, the twelve on 480 "
                   "prompts (C20 rows); cores_differ unchanged",
           "by": {"family": {f: block([t for t in table if t["family"] == f])
                             for f in sorted({t["family"] for t in table})},
                  "group": {g: block([t for t in table if t["group"] == g]) for g in ("none", "some")}},
           "spearman_all": list(map(float, spearmanr([t["cores_differ"] for t in table],
                                                    [t["k1_ratio"] for t in table]))),
           "spearman_some": list(map(float, spearmanr([t["cores_differ"] for t in some],
                                                     [t["k1_ratio"] for t in some]))),
           "inputs": ["validation/paper1/core_curve/CORE_CURVE_BY_KIND.csv",
                      "validation/paper1_v4/c20/TABLE2_v4.json"],
           "script": "experiments/v4/c20b_table_b3_by_kind.py"}
    out = D / "paper1_v4/c20/TABLE_B3_BY_KIND_v4.json"
    out.write_text(json.dumps(doc, indent=1))
    print(f"{len(table)} constructs, {len(twelve)} replaced -> {out}")


if __name__ == "__main__":
    main()
