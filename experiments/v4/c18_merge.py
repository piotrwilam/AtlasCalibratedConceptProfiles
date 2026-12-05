"""C18, second part: the carrier index with the 12 scope-varying constructs on their indented
profile (D14), and the twin ceilings recomputed from it. Local only.

Writes $ATLAS_DATA/validation/paper1_v4/carriers_v4/<ref>.npz (released index with the 12
replaced) and paper1_v4/c18/TWIN_CEILINGS_v4.json (median over 188 and over P1, per reference).
"""
import json, os, pathlib
import numpy as np
from profilebattery.paths import data_root

D = data_root()
SRC, NEW, OUT = D / "validation/carriers", D / "validation/paper1_v4/c18/carriers", D / "validation/paper1_v4/carriers_v4"
K = 7373


def main():
    p1 = set(json.loads((D / "validation/battery/SPLIT.json").read_text())["p1"])
    summ = {}
    for f in sorted(SRC.glob("*.npz")):
        ref = f.stem
        with np.load(f) as z:
            arr = {k: z[k] for k in z.files}
        with np.load(NEW / f"{ref}.npz") as z:
            for k in z.files:
                arr[k] = z[k]
        np.savez_compressed(OUT / f"{ref}.npz", **arr)
        cons = sorted({k.split("/", 1)[1].split("|")[0] for k in arr if k.startswith("twin1/")})
        ceil = {c: float(np.intersect1d(arr[f"twin1/{c}|product"], arr[f"twin2/{c}|product"]).size / K)
                for c in cons if f"twin2/{c}|product" in arr}
        stem = lambda c: c.replace("__builtin", "")
        summ[ref] = {"median_188": float(np.median(list(ceil.values()))), "n_188": len(ceil),
                     "median_p1": float(np.median([v for c, v in ceil.items() if stem(c) in p1])),
                     "n_p1": sum(1 for c in ceil if stem(c) in p1)}
    (D / "validation/paper1_v4/c18/TWIN_CEILINGS_v4.json").write_text(json.dumps(
        {"what": "twin ceilings (|twin1 n twin2|/K, product space) with the 12 scope-varying constructs on 480 prompts (D14)",
         "per_reference": summ, "script": "experiments/v4/c18_merge.py"}, indent=1))
    for r in ("untrained", "untrained_seed2", "pretrain_iter_0001000", "pretrain_iter_0020000", "pretrain_iter_0484865"):
        print(r, summ[r])


if __name__ == "__main__":
    main()
