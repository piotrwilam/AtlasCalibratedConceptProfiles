"""C27 (Paper 1 v4): intervals for C.1's three medians with the seven replaced (C23).

The method is `ablation_nats._ci`'s: a construct bootstrap, 10,000 resamples of the 16 constructs,
95% percentile interval, seed 20261023 (a fresh generator at each reference). The effect is the
carrier set's rise minus the mean rise of the random sets. The v1 row is recomputed as a control.
The other nine constructs keep their v1 rows.
"""
import json, pathlib
import numpy as np
from scipy.stats import binomtest

from profilebattery.paths import data_root

H = data_root()
V1 = H / "validation/ablation"
V4 = H / "validation/paper1_v4"
REFS = ["pretrain_iter_0001000", "pretrain_iter_0020000", "pretrain_iter_0484865"]
SEVEN = ["For", "If", "Import", "ImportFrom", "Try", "While", "With"]
N_BOOT, SEED = 10_000, 20261023


def eff(c):
    return c["current"] - c["random_mean"]


def ci(x, rng):
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    d = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


out = {}
for name, src in (("v1", None), ("v4_c23", "c23"), ("c23b_v1_sets_indented", "c23b")):
    out[name] = {}
    for ref in REFS:
        v1 = json.load(open(V1 / f"FULL_{ref}.json"))["constructs"]
        rep = json.load(open(V4 / src / f"FULL_{ref}.json"))["constructs"] if src else {}
        x = np.array([eff(rep[c]) if c in rep and c in SEVEN else eff(e) for c, e in sorted(v1.items())])
        m, lo, hi = ci(x, np.random.default_rng(SEED))
        k = int((x > 0).sum())
        out[name][ref] = {"median": m, "lo": lo, "hi": hi, "n_above": k, "n": len(x),
                          "sign_p": float(binomtest(k, len(x), 0.5, alternative="greater").pvalue)}
        print(f"{name:22} {ref}  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {k}/{len(x)} p={out[name][ref]['sign_p']:.3f}")
(V4 / "c27").mkdir(exist_ok=True)
(V4 / "c27/C1_INTERVALS_v4.json").write_text(json.dumps(
    {"method": "construct bootstrap, 10,000 resamples of the 16, 95% percentile, seed 20261023 per reference",
     "rows": out, "script": "experiments/v4/c27_c1_intervals.py"}, indent=1))
