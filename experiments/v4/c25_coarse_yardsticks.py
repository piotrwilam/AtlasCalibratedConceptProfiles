"""C25 (Paper 1 v4, D20 item 4): the coarser yardsticks (Appendix C.6) against the v4 carrier sets.

`b10.py coarse` named the carrier sets again under three coarser yardsticks (one cell; the 5
position bands; the 4 token classes) and compared them with the 20-cell sets, at four references.
Its 20-cell sets are version 1's, so the twelve scope-varying constructs were on 720 prompts.
Here the twelve are redone on their 480 indented prompts (D14): profiles from the per-scope
accumulators (`scoped`, both A and B) under each pooled yardstick (`b10.pooled_yardstick`,
unchanged), compared with the `carriers_v4` sets. The 20-cell alternative must reproduce those
sets exactly (identity check). The other 157 constructs keep b10's stored rows.

Writes $ATLAS_DATA/validation/paper1_v4/c25/ (rows of the twelve, YARDSTICK_coarse_v4.json).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from experiments.b10 import REFS, carriers, pooled_yardstick  # noqa: E402
from profilebattery.profiles.scoped import INDENTED, scoped  # noqa: E402
from profilebattery.profiles.yardstick import Yardstick  # noqa: E402
from profilebattery.paths import data_root, dataset_repo

REPO = dataset_repo()
D = data_root()
OUT = D / "validation/paper1_v4/c25"
B10 = D / "validation/paper1/b10"
CAR = D / "validation/paper1_v4/carriers_v4"
TMP = pathlib.Path(os.environ.get("PB_SCRATCH", tempfile.gettempdir())) / "c25dl"
TWELVE = ("Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With")
HOWS = ("twenty", "one", "bands", "classes")
K = 7373


def fetch(ref, name):
    from huggingface_hub import hf_hub_download
    for i in range(6):
        try:
            return pathlib.Path(hf_hub_download(REPO, f"record/{ref}/{name}", repo_type="dataset",
                                                local_dir=str(TMP)))
        except Exception:                                    # noqa: BLE001
            if i == 5:
                raise
            time.sleep(5 * (i + 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(ref, f"{t}__{c}_{k}_acc.npz") for ref in REFS for c in TWELVE
            for t in ("twin1", "twin2") for k in "AB"]
    jobs += [(ref, f"{t}__C_cells.npz") for ref in REFS for t in ("twin1", "twin2")]
    pool = ThreadPoolExecutor(max_workers=6)
    fut = {j: pool.submit(fetch, *j) for j in jobs}
    for ref in REFS:
        (OUT / ref).mkdir(parents=True, exist_ok=True)
        ys = {t: Yardstick.from_npz(fut[(ref, f"{t}__C_cells.npz")].result()) for t in ("twin1", "twin2")}
        yp = {(t, h): pooled_yardstick(ys[t], h) for t in ys for h in HOWS}
        with np.load(CAR / f"{ref}.npz") as z:
            stored = {t: {c: np.sort(np.asarray(z[f"{t}/{c}|product"], np.int64)) for c in TWELVE}
                      for t in ("twin1", "twin2")}
        for c in TWELVE:
            t0 = time.time()
            prof = {}
            for t in ("twin1", "twin2"):
                paths = {k: fut[(ref, f"{t}__{c}_{k}_acc.npz")].result() for k in "AB"}
                acc = {k: np.load(p) for k, p in paths.items()}
                for h in HOWS:
                    prof[(t, h)] = (scoped(acc["A"], yp[(t, h)], c, "A", INDENTED).mean
                                    - scoped(acc["B"], yp[(t, h)], c, "B", INDENTED).mean)
                for p in paths.values():
                    p.unlink(missing_ok=True)
            row = {"construct": c, "reference": ref, "prompts": "indented 480", "alternatives": {}}
            for h in HOWS:
                c1, c2 = carriers(prof[("twin1", h)]), carriers(prof[("twin2", h)])
                e = {"twin_ceiling": float(np.intersect1d(c1, c2).size / K)}
                for t, cs in (("twin1", c1), ("twin2", c2)):
                    inter = int(np.intersect1d(cs, stored[t][c]).size)
                    e[f"overlap_with_stored_{t}"] = inter / K
                row["alternatives"][h] = e
            ref_ceiling = row["alternatives"]["twenty"]["twin_ceiling"]
            for h in HOWS:
                row["alternatives"][h]["below_its_own_ceiling"] = bool(
                    row["alternatives"][h]["overlap_with_stored_twin1"] < ref_ceiling)
            (OUT / ref / f"{c}.json").write_text(json.dumps(row, indent=1))
            idc = row["alternatives"]["twenty"]["overlap_with_stored_twin1"]
            print(f"  {ref[-8:]:>8} {c:11} identity {idc:.4f}  " + "  ".join(
                f"{h} {row['alternatives'][h]['overlap_with_stored_twin1']:.3f}" for h in HOWS[1:])
                + f"  {time.time() - t0:.0f}s", flush=True)

    # merge with b10's 157 other rows and summarise as b10.collect does
    summary, ident = {}, []
    for h in HOWS:
        per_ref = {}
        for ref in REFS:
            rows = {p.stem: json.loads(p.read_text()) for p in (B10 / ref).glob("*.json")}
            for c in TWELVE:
                rows[c] = json.loads((OUT / ref / f"{c}.json").read_text())
            v = [r["alternatives"][h]["overlap_with_stored_twin1"] for r in rows.values()
                 if "overlap_with_stored_twin1" in r["alternatives"][h]]
            below = sum(1 for r in rows.values() if r["alternatives"][h].get("below_its_own_ceiling"))
            per_ref[ref] = {"n": len(v), "median_overlap": float(np.median(v)),
                            "min": float(min(v)), "max": float(max(v)), "n_below_ceiling": below}
            if h == "twenty":
                ident += [rows[c]["alternatives"]["twenty"]["overlap_with_stored_twin1"] for c in TWELVE]
        summary[h] = per_ref
    (OUT / "YARDSTICK_coarse_v4.json").write_text(json.dumps({
        "what": "Appendix C.6's coarser yardsticks with the twelve on 480 indented prompts against "
                "carriers_v4; the other 157 rows are b10's",
        "identity_check_twelve": {"min": float(min(ident)), "passes_at_1.0": bool(min(ident) >= 0.9999)},
        "summary": summary, "script": "experiments/v4/c25_coarse_yardsticks.py"}, indent=1))
    for h in HOWS[1:]:
        for ref, e in summary[h].items():
            print(f"  {h:8} {ref:24} median {e['median_overlap']:.3f}  below ceiling {e['n_below_ceiling']}/{e['n']}")
    print(f"identity (twelve): min {min(ident):.4f}")


if __name__ == "__main__":
    main()
