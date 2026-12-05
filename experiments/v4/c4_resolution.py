"""C4 (Paper 1 v4, decision D2): the resolution with both terms on the profile, at matched layers.

The released check 9 (`run_validation.py:411`, `checks.adjacent`) divides the step of the
concept profile between two neighbouring checkpoints, at the verdict layer, by the twin distance
of pi(A), the median over layers. Piotr decided (4 Dec 2026, D2) that the step and its unit use
the same object (the profile, A minus B) and the same layer, with the current formula, relative
distance; the chord sqrt(2(1 - cos)) is reported beside it.

Pairs: the five of `validation/paper1/FIGURES.json :: check9.pairs`, each with the checkpoint
before it. Three layer conventions, each with its own matched unit:
  check9  the released check 9's layer (v1 home layer in 1-22, else 12; `profiles/layers.py`)
  argmax  the carrier index's verdict layer (argmax of the concept norm at the final reference)
  flat    all 24 layers at once
The unit is the twin-1 / twin-2 relative distance of the profile at the earlier checkpoint
(and, reported beside, at the later one). D14: the twelve scope-varying constructs use
`concept_indented`; their pooled form is reported beside. Reads by ranged read; writes
$ATLAS_DATA/validation/paper1_v4/c4/C4_RESOLUTION.json (local only).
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
from profilebattery.profiles.layers import home_layers, verdict_layer  # noqa: E402
from profilebattery.validation.metrics import cosine, relative_distance  # noqa: E402
from profilebattery.paths import data_root, dataset_repo

REPO = dataset_repo()
D = data_root()
OUT = D / "validation/paper1_v4/c4"
CAR = D / "validation/carriers"
TWELVE = {"Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With"}
PAIRS = [("pretrain_iter_0002000", "pretrain_iter_0001000"),
         ("pretrain_iter_0019000", "pretrain_iter_0018000"),
         ("pretrain_iter_0020000", "pretrain_iter_0019000"),
         ("pretrain_iter_0484865", "pretrain_iter_0455000"),
         ("anneal_iter_0002000", "anneal_iter_0001000")]


def read(fs, ref, twin, c, names, attempts=6):
    path = f"datasets/{REPO}/profiles/{ref}/{twin}/{c}.npz"
    for i in range(attempts):
        try:
            out = {}
            with fs.open(path, "rb", block_size=256 * 1024) as f:
                zf = zipfile.ZipFile(f)
                have = set(zf.namelist())
                for n in names:
                    if f"{n}.npy" in have:
                        with zf.open(f"{n}.npy") as m:
                            out[n] = np.asarray(np.lib.format.read_array(m), dtype=np.float64)
            return out
        except Exception:                                    # noqa: BLE001
            if i == attempts - 1:
                raise
            time.sleep(3 * (i + 1))


def chord(a, b):
    return float(np.sqrt(max(0.0, 2 * (1 - cosine(a, b)))))


def measures(now, before, tw2_before, tw2_now, layer):
    """Step and matched units at `layer` (an int) or over all layers (None)."""
    sel = (lambda v: v.ravel()) if layer is None else (lambda v: v[layer])
    n, b, b2, n2 = sel(now), sel(before), sel(tw2_before), sel(tw2_now)
    step, unit, unit_now = relative_distance(n, b), relative_distance(b, b2), relative_distance(n, n2)
    cs, cu = chord(n, b), chord(b, b2)
    return {"step": step, "unit_before": unit, "unit_now": unit_now,
            "resolution": step / unit if unit else float("nan"),
            "resolution_unit_now": step / unit_now if unit_now else float("nan"),
            "chord_step": cs, "chord_unit": cu,
            "chord_resolution": cs / cu if cu else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((D / "validation/battery/SPLIT.json").read_text())["p1"]
    vl_argmax = json.loads((CAR / "VERDICT_LAYERS.json").read_text())["layer"]
    c18 = D / "validation/paper1_v4/c18/C18_INDENTED.json"
    vl_ind = (json.loads(c18.read_text())["verdict_layer"] if c18.exists() else {})
    homes = home_layers()
    # profile file names: the five case-colliding built-ins carry a `__builtin` stem
    have = {p.split("/")[-1][:-4] for p in fs.ls(f"datasets/{REPO}/profiles/pretrain_iter_0484865/twin1",
                                                  detail=False)}
    stem = {c: (c if c in have else f"{c}__builtin") for c in p1}
    missing = [c for c in p1 if stem[c] not in have]
    print(f"P1 {len(p1)}; no profile file for {missing}", flush=True)

    done_path = OUT / "per_pair.jsonl"
    done = set()
    if done_path.exists():
        done = {(r["pair"], r["construct"]) for r in map(json.loads, done_path.read_text().splitlines())}
    for now_ref, prev_ref in PAIRS:
        todo = [c for c in p1 if c not in missing and (now_ref, c) not in done]
        print(f"{now_ref} <- {prev_ref}: {len(todo)} to do", flush=True)

        def work(c):
            names = ["concept", "concept_indented"]
            g = {(r, t): read(fs, r, t, stem[c], names)
                 for r in (now_ref, prev_ref) for t in ("twin1", "twin2")}
            rec = {"pair": now_ref, "previous": prev_ref, "construct": c}
            forms = [("pooled", "concept")] + ([("indented", "concept_indented")] if c in TWELVE else [])
            for form, key in forms:
                a = {k: v[key] for k, v in g.items()}
                l9 = verdict_layer(c, homes)
                lam = vl_ind.get(c, {}).get("indented") if form == "indented" else vl_argmax.get(stem[c], vl_argmax.get(c))
                rec[form] = {"layer_check9": l9, "layer_argmax": lam,
                             "check9": measures(a[(now_ref, "twin1")], a[(prev_ref, "twin1")],
                                                a[(prev_ref, "twin2")], a[(now_ref, "twin2")], l9),
                             "argmax": (measures(a[(now_ref, "twin1")], a[(prev_ref, "twin1")],
                                                 a[(prev_ref, "twin2")], a[(now_ref, "twin2")], lam)
                                        if lam is not None else None),
                             "flat": measures(a[(now_ref, "twin1")], a[(prev_ref, "twin1")],
                                              a[(prev_ref, "twin2")], a[(now_ref, "twin2")], None)}
            return rec

        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            for rec in ex.map(work, todo):
                with open(done_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")

    recs = [json.loads(l) for l in done_path.read_text().splitlines()]
    summ = {}
    for now_ref, prev_ref in PAIRS:
        rs = [r for r in recs if r["pair"] == now_ref]
        s = {}
        for conv in ("check9", "argmax", "flat"):
            for meas in ("resolution", "resolution_unit_now", "chord_resolution"):
                v = {r["construct"]: (r.get("indented") or r["pooled"])[conv][meas]
                     for r in rs if (r.get("indented") or r["pooled"])[conv] is not None}
                arr = np.array(list(v.values()), dtype=float)
                if len(arr):
                    mn = min(v, key=v.get)
                    s[f"{conv}|{meas}"] = {"n": len(arr), "median": float(np.median(arr)),
                                           "min": float(arr.min()), "argmin": mn,
                                           "below_one": int((arr < 1).sum()),
                                           "q10": float(np.percentile(arr, 10))}
        summ[now_ref] = {"previous": prev_ref, **s}
    old = json.loads((D / "validation/paper1/FIGURES.json").read_text())["check9"]["pairs"]
    (OUT / "C4_RESOLUTION.json").write_text(json.dumps({
        "what": "the resolution, step and unit on the same object (the profile) at the same "
                "layer(s); D2, Piotr 4 Dec 2026. P1 constructs; the 12 scope-varying ones on "
                "concept_indented (D14).",
        "unit": "relative distance twin1 vs twin2 of the profile at the earlier checkpoint "
                "(`resolution`); at the later checkpoint (`resolution_unit_now`); chord form",
        "summary": summ, "released": old, "script": "experiments/v4/c4_resolution.py"},
        indent=1))
    for k, v in summ.items():
        print(k, {m: round(v[m]["median"], 2) for m in v if m != "previous"}, flush=True)


if __name__ == "__main__":
    main()
