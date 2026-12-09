"""C30 (Paper 1 v4): the one-pooled-cell carrier sets of the 169 at the final reference, version 4.

Appendix C.4 replicates its clustering on carrier sets named with one pooled cell
(`pooled_sets_169.py`, `validation/paper1/pooled_sets/<c>.npz`). There the twelve constructs of
D14 are on all 720 prompts. Here they are replaced by their sets on the 480 indented prompts:
the seven of the removal test from `c28_pooled_sets.py` (`paper1_v4/carriers_v4_one/`), the other
five from the same script run for them (`c28_pooled_sets.py --constructs Assert Delete Match
Pass Raise --refs pretrain_iter_0484865 --out paper1_v4/c30/carriers_v4_one_rest`). The other 157
keep version 1's sets, which D14 does not change.

Writes <data>/validation/paper1_v4/c30/pooled_sets_v4/<c>.npz (keys `twin1`, `twin2`), the folder
`c9_categories.py --pooled` reads.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from profilebattery.paths import data_root

V = data_root() / "validation"
LAST = "pretrain_iter_0484865"
TWELVE = ("Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With")
SOURCES = (V / "paper1_v4/carriers_v4_one", V / "paper1_v4/c30/carriers_v4_one_rest")


def main():
    out = V / "paper1_v4/c30/pooled_sets_v4"
    out.mkdir(parents=True, exist_ok=True)
    new = {}
    for src in SOURCES:
        with np.load(src / f"{LAST}.npz") as z:
            for k in z.files:
                t, c = k.split("/")[0], k.split("/", 1)[1].split("|")[0]
                new.setdefault(c, {})[t] = np.sort(np.asarray(z[k], np.int64))
    assert set(new) == set(TWELVE), sorted(set(TWELVE) ^ set(new))
    n_v1 = 0
    for p in sorted((V / "paper1/pooled_sets").glob("*.npz")):
        c = p.stem
        if c in new:
            sets = new[c]
        else:
            with np.load(p) as z:
                sets = {t: np.asarray(z[t], np.int64) for t in ("twin1", "twin2")}
            n_v1 += 1
        np.savez_compressed(out / f"{c}.npz", **sets)
    (out.parent / "C30_POOLED_SETS_V4.json").write_text(json.dumps({
        "what": "one-pooled-cell carrier sets at the final reference, the twelve on 480 indented prompts",
        "n_version1": n_v1, "n_replaced": len(new), "replaced": sorted(new),
        "script": "experiments/v4/c30_pooled_sets_v4.py"}, indent=1))
    print(f"{n_v1} kept, {len(new)} replaced -> {out}")


if __name__ == "__main__":
    main()
