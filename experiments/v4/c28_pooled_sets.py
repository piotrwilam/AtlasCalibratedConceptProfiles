"""C28 (Paper 1 v4, Table C.1): the one-pooled-cell carrier sets of the seven on 480 prompts.

Table C.1 compares the carrier sets named with the 20 cells and with one pooled cell in the
removal test. Its sets are version 1's (the twelve scope-varying constructs on 720 prompts). For
the seven of the 16 that are among the twelve (For, If, Import, ImportFrom, Try, While, With),
this names the one-pooled-cell set on their 480 indented prompts (D14): the per-scope accumulators
(`scoped`, A and B) under `b10.pooled_yardstick(.., "one")`, top 5% by squared value
(`b10.carriers`), as C25 does.

Two controls, both must hold exactly:
  * the 20-cell yardstick on the indented prompts reproduces `carriers_v4` (twin 1);
  * the pooled cell on the pooled stream (`from_accumulators(.., stream="h")`, version 1's route)
    reproduces version 1's stored pooled set (`validation/paper1/ablation_splits/<ref>__<c>__one.npy`).
    The 480-prompt sets must come from the per-scope stream ("hs"), the only one with scopes, as
    `carriers_v4` does. Merged over all scopes it equals the pooled stream to float rounding
    (at most 0.006), which can swap a neuron at the 5% boundary; that count is reported.

Writes $ATLAS_DATA/validation/paper1_v4/carriers_v4_one/<ref>.npz (keys
`twin1/<c>|product`, `twin2/<c>|product`, the format `ablation_full --carriers` reads) and
C28_POOLED_SETS.json.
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
from profilebattery.paths import data_root, dataset_repo  # noqa: E402
from experiments.b10 import carriers, pooled_yardstick  # noqa: E402
from profilebattery.profiles.profile import from_accumulators  # noqa: E402
from profilebattery.profiles.scoped import INDENTED, SCOPES, scoped  # noqa: E402
from profilebattery.profiles.yardstick import Yardstick  # noqa: E402

REPO = dataset_repo()
D = data_root()
OUT = D / "validation/paper1_v4/carriers_v4_one"
CAR = D / "validation/paper1_v4/carriers_v4"
SPLITS = D / "validation/paper1/ablation_splits"
TMP = pathlib.Path(os.environ.get("PB_SCRATCH", tempfile.gettempdir())) / "c28dl"
REFS = ("pretrain_iter_0001000", "pretrain_iter_0020000", "pretrain_iter_0484865")
SEVEN = ("For", "If", "Import", "ImportFrom", "Try", "While", "With")
TWINS = ("twin1", "twin2")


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
    # C30 (9 Dec): the same for other constructs (`--constructs`), at chosen references (`--refs`), to
    # another folder (`--out`). Where version 1 has no removal-split set (`ablation_splits`, the 16
    # of the removal test only), the control is version 1's one-cell set of `pooled_sets_169.py`.
    global OUT, REFS, SEVEN
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--constructs", nargs="+", default=list(SEVEN))
    ap.add_argument("--refs", nargs="+", default=list(REFS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    SEVEN, REFS = tuple(a.constructs), tuple(a.refs)
    if a.out:
        OUT = pathlib.Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(ref, f"{t}__{c}_{k}_acc.npz") for ref in REFS for c in SEVEN for t in TWINS for k in "AB"]
    jobs += [(ref, f"{t}__C_cells.npz") for ref in REFS for t in TWINS]
    pool = ThreadPoolExecutor(max_workers=6)
    fut = {j: pool.submit(fetch, *j) for j in jobs}
    report = {}
    for ref in REFS:
        ys = {t: Yardstick.from_npz(fut[(ref, f"{t}__C_cells.npz")].result()) for t in TWINS}
        y1 = {t: pooled_yardstick(ys[t], "one") for t in TWINS}
        with np.load(CAR / f"{ref}.npz") as z:
            v4 = {c: np.sort(np.asarray(z[f"twin1/{c}|product"], np.int64)) for c in SEVEN}
        save, rows = {}, {}
        for c in SEVEN:
            sets = {}
            for t in TWINS:
                paths = {k: fut[(ref, f"{t}__{c}_{k}_acc.npz")].result() for k in "AB"}
                acc = {k: np.load(p) for k, p in paths.items()}

                def prof(y, sc):
                    return scoped(acc["A"], y, c, "A", sc).mean - scoped(acc["B"], y, c, "B", sc).mean
                sets[(t, "one")] = carriers(prof(y1[t], INDENTED))
                if t == "twin1":
                    sets[(t, "twenty")] = carriers(prof(ys[t], INDENTED))
                    sets[(t, "one_all")] = carriers(prof(y1[t], SCOPES))
                    sets[(t, "one_h")] = carriers(
                        from_accumulators(acc["A"], y1[t], c, "A", stream="h").mean
                        - from_accumulators(acc["B"], y1[t], c, "B", stream="h").mean)
                for p in paths.values():
                    p.unlink(missing_ok=True)
            sp = SPLITS / f"{ref}__{c}__one.npy"
            v1_one = (np.load(sp) if sp.exists() else
                      np.load(SPLITS.parent / "pooled_sets" / f"{c}.npz")["twin1"])
            v1_one = np.sort(np.asarray(v1_one, np.int64))
            r = {"identity_twenty_vs_carriers_v4": bool(np.array_equal(sets[("twin1", "twenty")], v4[c])),
                 "identity_one_pooled_stream_vs_v1": bool(np.array_equal(sets[("twin1", "one_h")], v1_one)),
                 "n_swapped_one_all_scopes_per_scope_stream_vs_v1": int(np.setdiff1d(sets[("twin1", "one_all")], v1_one).size),
                 "overlap_one_480_vs_one_720": float(np.intersect1d(sets[("twin1", "one")], v1_one).size / v1_one.size),
                 "overlap_one_480_vs_twenty_480": float(np.intersect1d(sets[("twin1", "one")], v4[c]).size / v4[c].size),
                 "twin_ceiling_one_480": float(np.intersect1d(sets[("twin1", "one")], sets[("twin2", "one")]).size / v4[c].size)}
            rows[c] = r
            for t in TWINS:
                save[f"{t}/{c}|product"] = sets[(t, "one")]
            print(f"  {ref[-8:]} {c:11} id20 {r['identity_twenty_vs_carriers_v4']}  idv1 "
                  f"{r['identity_one_pooled_stream_vs_v1']} swap {r['n_swapped_one_all_scopes_per_scope_stream_vs_v1']}  one480~one720 {r['overlap_one_480_vs_one_720']:.3f}"
                  f"  one480~twenty480 {r['overlap_one_480_vs_twenty_480']:.3f}", flush=True)
        np.savez_compressed(OUT / f"{ref}.npz", **save)
        report[ref] = rows
    ok = all(v["identity_twenty_vs_carriers_v4"] and v["identity_one_pooled_stream_vs_v1"]
             for r in report.values() for v in r.values())
    (OUT / "C28_POOLED_SETS.json").write_text(json.dumps({
        "what": f"one-pooled-cell carrier sets of {', '.join(SEVEN)} on their 480 indented prompts",
        "controls_pass": ok, "rows": report, "script": "experiments/v4/c28_pooled_sets.py"}, indent=1))
    print("controls pass:", ok)
    if not ok:
        raise SystemExit("a control failed; the sets are not for use")


if __name__ == "__main__":
    main()
