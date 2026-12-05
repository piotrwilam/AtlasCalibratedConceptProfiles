"""C7 (Paper 1 v4, decision D4): check 4 on the corrected second filling.

The second filling was rebuilt with every one of twin 1's eight cores and the less frequent half
of each vocabulary table (`build_alt_v2.py`) and recorded on Colab on 5 Dec 2026 at the final
reference (L4, Python 3.13; `paper1_v4/c7/COLAB_CELL.md`). The filling of record is Colab's
(`phase_battery_v4/`): under Python 3.12 four built-in sets (bool, frozenset, set, zip) draw
different padding and names, because the generator's reserved-name list is `dir(builtins)`.

Check 4 as in C5 (`c5_checks_on_profile.checks`): the profile with set A replaced by the second
filling, alt(A) - pi(B) of twin 1, against the profile pi(A) - pi(B) of twin 1, at layer 12, in
twin units of the same object and layer (relative distance; the chord beside it). The twin unit
is read from C5's output. C19 (D16, 5 Dec) adds the same over all 24 layers at once
(`*_flat`), the convention the paper uses for the resolution. D14: the twelve scope-varying constructs on their indented prompts.

Inputs: the new alt accumulators (local, copied from Drive), twin 1's A and B accumulators and
C cells (fetched from the private dataset, deleted after use). Nothing is uploaded. Output:
  $ATLAS_DATA/validation/paper1_v4/c7/per_construct.jsonl   (resumable)

    python experiments/v4/c7_check4.py [--prefetch 8] [--only For,len]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from experiments.v4.c5_checks_on_profile import TWELVE, build, chord, fetch  # noqa: E402
from profilebattery.profiles.yardstick import Yardstick  # noqa: E402
from profilebattery.validation.metrics import cosine, relative_distance  # noqa: E402
from profilebattery.paths import data_root

D = data_root()
OUT = D / "validation/paper1_v4/c7"
REC = OUT / "record"
MID = 12


def check4(c, a1, b1, aa, c5rec):
    full, pfull = a1.mean - b1.mean, aa.mean - b1.mean
    base, pa = full[MID], pfull[MID]
    unit = c5rec["twin_unit"]
    dist = relative_distance(base, pa)
    old = c5rec.get("4 second filling", {})
    dflat = relative_distance(full, pfull)
    return {"n_alt": aa.n, "cores_alt": len(aa.core_means),
            # C19 (D16): over all 24 layers at once, the convention of the resolution
            "cosine_flat": cosine(full.ravel(), pfull.ravel()),
            "relative_distance_flat": dflat,
            "twin_units_flat": dflat / unit["flat"],
            "chord_twin_units_flat": chord(full.ravel(), pfull.ravel()) / unit["chord_flat"],
            "cosine_layer12": cosine(base, pa),
            "relative_distance_layer12": dist,
            "twin_units_layer12": dist / unit["layer12"],
            "twin_units_vs_median_unit": dist / unit["median_over_layers"],
            "chord_twin_units_layer12": chord(base, pa) / unit["chord_layer12"],
            "piA_cosine_layer12": cosine(a1.mean[MID], aa.mean[MID]),
            "piA_relative_distance_layer12": relative_distance(a1.mean[MID], aa.mean[MID]),
            "old_twin_units_layer12": old.get("twin_units_layer12"),
            "old_cores_alt": old.get("cores_alt")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefetch", type=int, default=8)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    c5 = {}
    for line in (D / "validation/paper1_v4/c5/per_construct.jsonl").read_text().splitlines():
        r = json.loads(line)
        c5[r["construct"]] = r
    stems = sorted(p.name[len("alt__"):-len("_A_acc.npz")] for p in REC.glob("alt__*_A_acc.npz"))
    if args.only:
        stems = [s for s in stems if s in set(args.only.split(","))]
    done_path = OUT / "per_construct.jsonl"
    done = ({json.loads(l)["construct"] for l in done_path.read_text().splitlines() if l}
            if done_path.exists() else set())
    todo = [s for s in stems if s not in done]
    print(f"{len(stems)} constructs, {len(todo)} to do", flush=True)
    ys1 = Yardstick.from_npz(fetch("twin1__C_cells.npz"))
    pool = ThreadPoolExecutor(max_workers=args.prefetch)
    pre = {s: [pool.submit(fetch, f"twin1__{s}_{k}_acc.npz") for k in ("A", "B")] for s in todo}
    for s in todo:
        t0 = time.time()
        try:
            pa_, pb_ = (f.result() for f in pre[s])
            acc = {"t1A": np.load(pa_), "t1B": np.load(pb_), "altA": np.load(REC / f"alt__{s}_A_acc.npz")}
            rec = {"construct": s}
            forms = [("pooled", False)] + ([("indented", True)] if s in TWELVE else [])
            for form, ind in forms:
                a1 = build(acc["t1A"], ys1, s, "A", ind)
                b1 = build(acc["t1B"], ys1, s, "B", ind)
                aa = build(acc["altA"], ys1, s, "A", ind)
                rec[form] = check4(s, a1, b1, aa, c5[s][form])
            pa_.unlink(missing_ok=True)
            pb_.unlink(missing_ok=True)
        except Exception as e:                                # noqa: BLE001
            rec = {"construct": s, "error": f"{type(e).__name__}: {e}"}
        with open(done_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        r = rec.get("indented") or rec.get("pooled") or {}
        print(f"  {s:20} {time.time() - t0:5.1f}s  "
              + (rec.get("error") or f"cores {r['cores_alt']}  chk4 L12 {r['twin_units_layer12']:.2f} all {r['twin_units_flat']:.2f}"
                 f" (old {r['old_twin_units_layer12'] or float('nan'):.2f})"), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
