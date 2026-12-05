"""C18 (Paper 1 v4, decision D14): the 12 scope-varying constructs of P1 on their indented profile.

For the twelve constructs of P1 whose construct token differs between module scope (`for`) and
the indented scopes (`▁for`), the released `concept` pools all 720 prompts and so pools two
token ids. Piotr decided (4 Dec 2026, D14) that their profile is the indented one, 480 prompts,
which `compute_profiles.py` already stores as `concept_indented` for both twins at every
reference. Nothing is re-recorded: this reads that array (and `concept`, to check the released
carrier sets are reproduced), and recomputes the carrier sets with `build_carriers.carriers`.

Writes, under $ATLAS_DATA/validation/paper1_v4/c18/ (local only):
  carriers/<ref>.npz     `<twin>/<c>|product` and `|layer` for the indented profile
  norms/<ref>.json       per-layer norms of `concept` and `concept_indented`, both twins
  C18_INDENTED.json      per construct and reference: the 480 twin ceiling, the 720 ceiling,
                         the 720-vs-480 overlap per twin; the verdict layers; checks

    python experiments/v4/c18_indented.py [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from experiments.build_carriers import carriers, verdict_layer  # noqa: E402
from profilebattery.paths import data_root, dataset_repo

REPO = dataset_repo()
D = data_root()
OUT = D / "validation/paper1_v4/c18"
CAR720 = D / "validation/carriers"
LAST = "pretrain_iter_0484865"
TWELVE = ["Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With"]
K = 7373


def refs() -> list[str]:
    return sorted(p.stem for p in CAR720.glob("*.npz"))


def read_members(fs, ref, twin, c, names, attempts=5):
    path = f"datasets/{REPO}/profiles/{ref}/{twin}/{c}.npz"
    for i in range(attempts):
        try:
            out = {}
            with fs.open(path, "rb", block_size=256 * 1024) as f:
                zf = zipfile.ZipFile(f)
                for n in names:
                    with zf.open(f"{n}.npy") as m:
                        out[n] = np.asarray(np.lib.format.read_array(m), dtype=np.float32)
            return out
        except Exception as e:                                # noqa: BLE001
            if i == attempts - 1:
                raise
            time.sleep(2 * (i + 1))


def ov(a, b) -> float:
    return float(np.intersect1d(a, b).size / K)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--refs", default=None, help="comma list; default all 61")
    args = ap.parse_args()
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    (OUT / "carriers").mkdir(parents=True, exist_ok=True)
    (OUT / "norms").mkdir(parents=True, exist_ok=True)
    rl = args.refs.split(",") if args.refs else refs()

    # the verdict layer of the indented profile, by build_carriers' rule (argmax of the norm at
    # the final reference, twin 1), computed first because every layer carrier set needs it
    z = read_members(fs, LAST, "twin1", TWELVE[0], ["concept_indented"])  # warm-up
    vl = {}
    for c in TWELVE:
        v = read_members(fs, LAST, "twin1", c, ["concept_indented", "concept"])
        vl[c] = {"indented": verdict_layer(v["concept_indented"]),
                 "pooled": verdict_layer(v["concept"])}
    released_vl = json.loads((CAR720 / "VERDICT_LAYERS.json").read_text())
    print("verdict layers:", vl, flush=True)

    summary = {}
    for ref in rl:
        if (OUT / "carriers" / f"{ref}.npz").exists():
            summary[ref] = json.loads((OUT / "norms" / f"{ref}.json").read_text())["summary"]
            print(f"{ref}: done before", flush=True)
            continue
        t0 = time.time()
        jobs = [(t, c) for t in ("twin1", "twin2") for c in TWELVE]
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            got = dict(zip(jobs, ex.map(
                lambda j: read_members(fs, ref, j[0], j[1], ["concept", "concept_indented"]),
                jobs)))
        with np.load(CAR720 / f"{ref}.npz") as zc:
            stored = {k: zc[k] for k in zc.files}
        arrays, norms, summ = {}, {}, {}
        for c in TWELVE:
            s = {}
            sets = {}
            for t in ("twin1", "twin2"):
                v = got[(t, c)]
                pi, _ = carriers(v["concept_indented"])
                pp, _ = carriers(v["concept"])
                li, _ = carriers(v["concept_indented"][vl[c]["indented"]])
                arrays[f"{t}/{c}|product"] = pi
                arrays[f"{t}/{c}|layer"] = li
                sets[t] = (pi, pp)
                key = f"{t}/{c}|product"
                s[f"{t}_720_reproduced"] = (bool(np.array_equal(np.sort(pp), np.sort(stored[key])))
                                            if key in stored else None)
                s[f"{t}_overlap_720_vs_480"] = ov(pp, pi)
                norms[f"{t}/{c}"] = {
                    "pooled": np.linalg.norm(v["concept"], axis=1).round(4).tolist(),
                    "indented": np.linalg.norm(v["concept_indented"], axis=1).round(4).tolist()}
            s["ceiling_480"] = ov(sets["twin1"][0], sets["twin2"][0])
            s["ceiling_720"] = ov(sets["twin1"][1], sets["twin2"][1])
            summ[c] = s
        np.savez_compressed(OUT / "carriers" / f"{ref}.npz", **arrays)
        (OUT / "norms" / f"{ref}.json").write_text(json.dumps(
            {"reference": ref, "norms": norms, "summary": summ}))
        summary[ref] = summ
        bad = [c for c in TWELVE for t in ("twin1", "twin2")
               if summ[c][f"{t}_720_reproduced"] is False]
        print(f"{ref}: {time.time() - t0:.0f}s  median ceiling 480 "
              f"{np.median([summ[c]['ceiling_480'] for c in TWELVE]):.3f} vs 720 "
              f"{np.median([summ[c]['ceiling_720'] for c in TWELVE]):.3f}"
              + (f"  NOT REPRODUCED: {bad}" if bad else ""), flush=True)

    (OUT / "C18_INDENTED.json").write_text(json.dumps({
        "what": "the 12 scope-varying constructs of P1 on concept_indented (480 prompts), "
                "decision D14 (Piotr, 4 Dec 2026)",
        "constructs": TWELVE, "K": K, "references": rl,
        "verdict_layer": vl, "released_verdict_layer": {c: released_vl.get(c) for c in TWELVE},
        "per_reference": summary,
        "script": "experiments/v4/c18_indented.py"}, indent=1))
    print("-> C18_INDENTED.json", flush=True)


if __name__ == "__main__":
    main()
