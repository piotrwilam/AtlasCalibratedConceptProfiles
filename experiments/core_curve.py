r"""Carrier-set overlap between the twins as a function of the number of cores, final checkpoint.

**The question (paper-1 chat, 1 Dec 2026; Piotr: "go").** A set A has eight cores per twin, and
the two twins have different cores. How much does a reading depend on which forms of the
construct it covers? Fixed before any number was seen:

  * for each of the 169 constructs of P1, at the final pretraining checkpoint, the overlap of
    the top-5% carrier sets (7,373 of 147,456) of a profile from k cores of twin 1 and a profile
    from k cores of twin 2, for k = 1, 2, 4, 8;
  * a k-core profile is the mean over those k cores of set A, standardised with that twin's
    yardstick, minus the **whole** of that twin's set B;
  * k = 1: all pairs (core of twin 1, core of twin 2), 64 when both have eight; k = 2 and 4: 64
    pairs of subsets drawn with a fixed seed; k = 8 (all cores) is the stored twin ceiling, and
    the script stops if it does not reproduce `TWIN_CEILINGS.json`;
  * reported: per construct the mean overlap at each k and its ratio to the twin ceiling; over
    constructs the median and quartiles; the references are 0.05 (two random 5% sets) and 1.

**What is read.** Twin 1: `A_cores`, `B_mean` and `concept` of the derived profile, by member.
Twin 2: the record's per-cell accumulators of set A, standardised against twin 2's own yardstick
by `from_accumulators`, and the stored `concept`; twin 2's whole-B profile is then
`mean(A cores) - concept`, which equals the released B to 2e-6 (checked on `For` against the B
accumulators, 1 Dec) and saves fetching B's accumulators for 169 constructs.

**The cut** is `p8_bootstrap.masks_for`'s: the top K by squared value, ties trimmed by index.

    PYTHONPATH=. python experiments/core_curve.py [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from profilebattery.paths import data_root, dataset_repo

D = data_root()
OUT = D / "validation/paper1/core_curve"
REF = "pretrain_iter_0484865"
REPO = dataset_repo()
N_UNITS = 24 * 6144
K = 7373
KS = (1, 2, 4, 8)
N_PAIRS = 64
SEED = 20261201
#: |recomputed k=8 overlap - stored twin ceiling| must not exceed this
TOL = 1e-9


def top(v: np.ndarray) -> np.ndarray:
    """The carrier mask: top K by squared value, ties trimmed by index (as `masks_for`)."""
    f = v.astype(np.float64).ravel() ** 2
    thr = np.partition(f, f.size - K)[f.size - K]
    m = f >= thr
    if m.sum() > K:
        on = np.where(m)[0]
        m[on[K:]] = False
    return m


def subsets(n: int, k: int, rng) -> list[tuple]:
    """Subsets of k of n cores: all of them where there are at most N_PAIRS, else N_PAIRS drawn."""
    if k >= n:
        return [tuple(range(n))]
    if k == 1:
        return [(i,) for i in range(n)]
    return [tuple(sorted(rng.choice(n, k, replace=False))) for _ in range(N_PAIRS)]


def read(c: str, store, ys2) -> dict:
    from profilebattery.profiles import resolve
    from experiments.compute_profiles import load_set, make
    z1 = resolve.profile(REF, "twin1", c, ("A_cores", "B_mean", "concept"))
    z2 = resolve.profile(REF, "twin2", c, ("concept",))
    _, rows, acc = load_set(REF, "twin2", c, "A", store, True)
    prof = make(None, rows, acc, ys2, c, "A")
    names = sorted(prof.core_means)
    a2 = np.stack([prof.core_means[k] for k in names]).astype(np.float32)
    return {"a1": z1["A_cores"], "b1": z1["B_mean"], "c1": z1["concept"],
            "a2": a2, "b2": a2.mean(axis=0) - z2["concept"], "c2": z2["concept"],
            "names2": names}


def one(c: str, store, ys2, ceiling: float) -> dict:
    fp = OUT / "per_construct" / f"{c}.json"
    if fp.exists():
        return json.loads(fp.read_text())
    d = read(c, store, ys2)
    a1, a2 = d["a1"].astype(np.float64), d["a2"].astype(np.float64)
    b1, b2 = d["b1"].astype(np.float64), d["b2"].astype(np.float64)
    n1, n2 = a1.shape[0], a2.shape[0]
    # seeded by the construct's name, not by `hash`, which differs between processes
    rng = np.random.default_rng([SEED] + [ord(ch) for ch in c])
    row = {"construct": c, "n_cores_twin1": n1, "n_cores_twin2": n2, "twin_ceiling": ceiling,
           # the released profile is the mean over cores to rounding: recorded, not assumed
           "max_abs_diff_twin1_full_vs_concept": float(np.abs(a1.mean(0) - b1 - d["c1"]).max())}
    for k in KS:
        if k >= max(n1, n2) or k == 8:
            m1, m2 = top(a1.mean(0) - b1), top(a2.mean(0) - b2)
            ov = [float((m1 & m2).sum() / K)]
            row["all_cores"] = ov[0]
        else:
            s1, s2 = subsets(n1, k, rng), subsets(n2, k, rng)
            masks1 = {s: top(a1[list(s)].mean(0) - b1) for s in set(s1)}
            masks2 = {s: top(a2[list(s)].mean(0) - b2) for s in set(s2)}
            pairs = (list(itertools.product(s1, s2)) if k == 1 else list(zip(s1, s2)))
            ov = [float((masks1[x] & masks2[y]).sum() / K) for x, y in pairs]
        row[f"k{k}_mean"] = float(np.mean(ov))
        row[f"k{k}_min"] = float(np.min(ov))
        row[f"k{k}_max"] = float(np.max(ov))
        row[f"k{k}_n_pairs"] = len(ov)
        row[f"k{k}_ratio"] = float(np.mean(ov) / ceiling)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(row))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from huggingface_hub import get_token
    from experiments.atlas import p1_set, provenance
    from profilebattery.record.remote import RecordStore, quiet_hub
    from profilebattery.profiles.yardstick import Yardstick
    quiet_hub()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ceil = json.loads((D / "validation/paper1/TWIN_CEILINGS.json").read_text())
    ceil = {c: v["product"] for c, v in ceil["per_reference"][REF].items()}
    names = sorted(p1_set())
    if a.limit:
        names = names[:a.limit]
    store = RecordStore(D / "record", REF, REPO, os.environ.get("HF_TOKEN") or get_token())
    store.upstream_sizes()
    ys2 = Yardstick.from_npz(str(store.path("twin2__C_cells.npz")))
    print(f"{len(names)} constructs at {REF}", flush=True)

    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, row in enumerate(ex.map(lambda c: one(c, store, ys2, ceil[c]), names)):
            rows.append(row)
            if (i + 1) % 10 == 0 or i + 1 == len(names):
                print(f"  {i+1:>3}/{len(names)}  {time.time()-t0:6.0f}s  {row['construct']}: "
                      f"k1 {row['k1_mean']:.3f}  k8 {row['all_cores']:.3f}", flush=True)

    bad = [(r["construct"], r["twin_ceiling"], r["all_cores"]) for r in rows
           if abs(r["twin_ceiling"] - r["all_cores"]) > TOL]
    for c, want, got in bad[:10]:
        print(f"  DISAGREES {c}: stored ceiling {want:.6f}, all cores {got:.6f}")
    if bad:
        raise SystemExit(f"core_curve: {len(bad)} of {len(rows)} do not reproduce the stored "
                         f"twin ceiling; no table written")
    print(f"  all {len(rows)} reproduce the stored twin ceiling at all cores", flush=True)

    cols = list(rows[0])
    with open(OUT / "CORE_CURVE.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def q(key):
        v = np.array([r[key] for r in rows])
        return {"median": float(np.median(v)), "q1": float(np.quantile(v, .25)),
                "q3": float(np.quantile(v, .75)), "min": float(v.min()), "max": float(v.max())}
    doc = {"what": "carrier-set overlap between a k-core profile of twin 1 and a k-core profile "
                   "of twin 2, k = 1, 2, 4, 8, at the final pretraining checkpoint",
           "reference": REF, "n_constructs": len(rows), "K": K, "seed": SEED,
           "pairs": {"k1": "all pairs of single cores", "k2,k4": f"{N_PAIRS} drawn pairs of "
                     "subsets", "k8": "all cores; equals the stored twin ceiling"},
           "profile": "mean over the k cores of set A, that twin's yardstick, minus the whole "
                      "of that twin's set B",
           "scale": {"random_sets": 0.05, "twin_ceiling": 1.0},
           "overlap": {f"k{k}": q(f"k{k}_mean") for k in KS},
           "ratio_to_twin_ceiling": {f"k{k}": q(f"k{k}_ratio") for k in KS},
           "constructs_with_other_than_8_cores": sorted(
               r["construct"] for r in rows
               if r["n_cores_twin1"] != 8 or r["n_cores_twin2"] != 8),
           "max_abs_diff_full_profile_vs_released": max(
               r["max_abs_diff_twin1_full_vs_concept"] for r in rows),
           "minutes": (time.time() - t0) / 60,
           "provenance": provenance([f"profiles/{REF}/twin1/<c>.npz :: A_cores, B_mean, concept",
                                     f"profiles/{REF}/twin2/<c>.npz :: concept",
                                     f"record/{REF}/twin2__<c>_A_acc.npz",
                                     f"record/{REF}/twin2__C_cells.npz",
                                     "validation/paper1/TWIN_CEILINGS.json"], REF)}
    (OUT / "CORE_CURVE.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("overlap", "ratio_to_twin_ceiling")}, indent=1))
    print(f"-> {OUT}  ({doc['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
