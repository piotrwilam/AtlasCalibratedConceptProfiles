"""C28 (Paper 1 v4): Table C.1 with the seven of the twelve replaced.

Table C.1: the removal effect (rise over the random sets' mean, nats) with the carrier sets named
by the 20 cells and by one pooled cell; median over the 16 and the number above zero.
  * version 1: both columns from the 20-random-set run (`paper1/ablation_splits/ABLATION_<ref>.json`);
  * v4: for For, If, Import, ImportFrom, Try, While, With (on their 480 indented prompts, loss read
    on indented prompts, 200 random sets) the 20-cell value is C23's and the pooled value C28's,
    under the same random sets (checked); the other nine keep the 20-random-set run's values.
Writes $ATLAS_DATA/validation/paper1_v4/c28/TABLE_C1_v4.json.
"""
import json, pathlib
import numpy as np

from profilebattery.paths import data_root

H = data_root() / "validation"
REFS = {"pretrain_iter_0001000": "4.19 B", "pretrain_iter_0020000": "83.9 B", "pretrain_iter_0484865": "2,034 B"}
SEVEN = ("For", "If", "Import", "ImportFrom", "Try", "While", "With")


def eff(c):
    return c["current"] - c["random_mean"]


out = {}
for ref, lab in REFS.items():
    sp = json.load(open(H / f"paper1/ablation_splits/ABLATION_{ref}.json"))["constructs"]
    c23 = json.load(open(H / f"paper1_v4/c23/FULL_{ref}.json"))["constructs"]
    c28 = json.load(open(H / f"paper1_v4/c28/FULL_{ref}.json"))["constructs"]
    same = all(np.allclose(c23[c]["random_per_mask"], c28[c]["random_per_mask"]) for c in SEVEN)
    names = sorted(c for c in sp if "twenty" in sp[c] and "one" in sp[c])
    row = {"n": len(names), "same_random_sets_c23_c28": same}
    for ver in ("v1", "v4"):
        for col in ("twenty", "one"):
            x = []
            for c in names:
                if ver == "v4" and c in SEVEN:
                    x.append(eff(c23[c] if col == "twenty" else c28[c]))
                else:
                    x.append(sp[c][col]["rise_over_random_mean"])
            x = np.array(x)
            row[f"{ver}_{col}"] = {"median": float(np.median(x)), "n_above": int((x > 0).sum())}
    row["seven_v4"] = {c: {"twenty": eff(c23[c]), "one": eff(c28[c]),
                           "one_rank_of_201": int(1 + (np.array(c28[c]["random_per_mask"]) >= c28[c]["current"]).sum())}
                       for c in SEVEN}
    row["seven_v1"] = {c: {"twenty": sp[c]["twenty"]["rise_over_random_mean"],
                           "one": sp[c]["one"]["rise_over_random_mean"]} for c in SEVEN}
    out[ref] = row
    print(f"{lab:8} n={len(names)} same-random {same} | v1: 20-cell {row['v1_twenty']['median']:+.3f} "
          f"({row['v1_twenty']['n_above']})  one {row['v1_one']['median']:+.3f} ({row['v1_one']['n_above']}) "
          f"| v4: 20-cell {row['v4_twenty']['median']:+.3f} ({row['v4_twenty']['n_above']})  "
          f"one {row['v4_one']['median']:+.3f} ({row['v4_one']['n_above']})")
    for c in SEVEN:
        a, b = row["seven_v1"][c], row["seven_v4"][c]
        print(f"     {c:11} v1 20 {a['twenty']:+.3f} one {a['one']:+.3f} | v4 20 {b['twenty']:+.3f} one {b['one']:+.3f} (rank {b['one_rank_of_201']})")
(H / "paper1_v4/c28/TABLE_C1_v4.json").write_text(json.dumps(
    {"what": "Table C.1 with the seven replaced", "rows": out, "script": "experiments/v4/c28_table_c1.py"}, indent=1))
