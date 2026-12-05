"""C5 (Paper 1 v4, decisions D1 and D2): checks 1, 4, 5 and 8 on the profile, A minus B.

The released suite (`run_validation.py`) computes checks 1, 4, 5 (the paper's numbering; the
suite calls it 6 calibration) and 8 on the set-A response pi(A) alone, and the twin unit is the
pi(A) twin distance (median over layers). Piotr decided (4 Dec 2026):
  D1  recompute the checks on the profile, pi(A) - pi(B), the object the paper reads;
  D2  the twin unit and every quantity divided by it on the same object and the same layers,
      with the current formula (relative distance, ||a-b|| / mean(||a||, ||b||)); the chord
      sqrt(2(1-cos)) is reported beside it.
D14: the twelve scope-varying constructs of P1 are read on their indented prompts (480);
their pooled (720) form is reported beside.

Final reference `pretrain_iter_0484865`, the reference of the released licence tables. Inputs
are the per-core accumulators (whole set B, D3) and the C cells, fetched per construct and
deleted after use. Nothing is uploaded. Output:
  $ATLAS_DATA/validation/paper1_v4/c5/C5_CHECKS.json  (+ per-construct jsonl, resumable)

    python experiments/v4/c5_checks_on_profile.py [--jobs 8] [--only For,len]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from profilebattery.profiles.profile import core_bootstrap, from_accumulators  # noqa: E402
from profilebattery.profiles.scoped import INDENTED, scoped  # noqa: E402
from profilebattery.profiles.yardstick import DEFAULT_EPS, EPS_GRID, Yardstick  # noqa: E402
from profilebattery.validation.metrics import (cosine, disattenuated,  # noqa: E402
                                                relative_distance)
from profilebattery.paths import data_root, dataset_repo

REPO = dataset_repo()
REF = "pretrain_iter_0484865"
D = data_root()
OUT = D / "validation/paper1_v4/c5"
#: where fetched record files are kept while in use; deleted after use
TMP = pathlib.Path(os.environ.get("PB_SCRATCH", tempfile.gettempdir())) / "c5dl"
TWELVE = {"Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With"}
MID = 12


def chord(a, b) -> float:
    return float(np.sqrt(max(0.0, 2 * (1 - cosine(a, b)))))


def fetch(name: str) -> pathlib.Path:
    from huggingface_hub import hf_hub_download
    for i in range(5):
        try:
            return pathlib.Path(hf_hub_download(REPO, f"record/{REF}/{name}", repo_type="dataset",
                                                local_dir=str(TMP)))
        except Exception:                                    # noqa: BLE001
            if i == 4:
                raise
            time.sleep(3 * (i + 1))


class Prof:
    """A profile, A minus B, with its core-level SE and a core bootstrap SE."""

    def __init__(self, a, b, n_boot=200):
        self.mean = a.mean - b.mean
        self.se = np.sqrt(a.se ** 2 + b.se ** 2)
        self.a, self.b = a, b
        self.n_boot = n_boot
        self._boot = None

    @property
    def boot(self):
        if self._boot is None:
            self._boot = np.sqrt(core_bootstrap(self.a, self.n_boot) ** 2
                                 + core_bootstrap(self.b, self.n_boot) ** 2)
        return self._boot


class Filtered:
    """An accumulator file with some cores left out (C8: set B without the second role)."""

    def __init__(self, acc, drop: str):
        self._acc = acc
        self.files = [k for k in acc.files if drop not in k.split("|")[1]]

    def __getitem__(self, k):
        return self._acc[k]


def build(acc, ys, c, kind, indented, drop=None):
    if drop:
        acc = Filtered(acc, drop)
    if indented:
        return scoped(acc, ys, c, kind, INDENTED)
    return from_accumulators(acc, ys, c, kind, stream="h")


def reweighted(acc, ys, c, target_share: dict, indented):
    """C13: set B's mean with each core's cells re-weighted to set A's cell shares.

    `from_accumulators` weights each cell inside a core by its own count. Here the weights are
    A's overall share of each cell (renormalised over the cells the core has), so B's read
    sites count in the proportions A's do; the cores are then averaged as before.
    """
    stream = "hs" if indented else "h"
    src = acc
    if indented:
        from profilebattery.profiles.scoped import ScopeView
        src = ScopeView(acc, INDENTED)
    tree = {}
    for k in src.files:
        if not (k.startswith(f"{stream}|") and k.endswith("|n")):
            continue
        base = k[:-2]
        _, core, site, layer, cell = base.split("|")
        if site != "token":
            continue
        tree.setdefault(core, {}).setdefault(int(layer[1:]), {})[cell] = (
            int(src[base + "|n"][0]), np.asarray(src[base + "|mean"], dtype=np.float64))
    cores = []
    for core, per_layer in tree.items():
        rows = []
        for li in sorted(per_layer):
            cells = {cc: v for cc, v in per_layer[li].items() if ys.has(li, cc)}
            w = {cc: target_share.get(cc, 0.0) for cc in cells}
            tot = sum(w.values())
            if tot <= 0:                       # a core with no cell A uses: count weights
                w = {cc: float(n) for cc, (n, _) in cells.items()}
                tot = sum(w.values())
            rows.append(sum((w[cc] / tot) * (m - ys.mu(li, cc)) / ys.sigma(li, cc)
                            for cc, (n, m) in cells.items()))
        cores.append(np.stack(rows))
    return np.stack(cores).mean(axis=0)


def a_cell_share(acc, indented) -> dict:
    stream = "hs" if indented else "h"
    src = acc
    if indented:
        from profilebattery.profiles.scoped import ScopeView
        src = ScopeView(acc, INDENTED)
    n = {}
    for k in src.files:
        if k.startswith(f"{stream}|") and k.endswith("|n") and "|L0|" in k and "|token|" in k:
            cell = k[:-2].split("|")[4]
            n[cell] = n.get(cell, 0) + int(src[k][0])
    tot = sum(n.values()) or 1
    return {c: v / tot for c, v in n.items()}


TWO_ROLE = {"For", "ListComp", "GeneratorExp", "SetComp", "DictComp", "AsyncFor", "If", "IfExp"}


def carriers_flat(v, k=7373):
    f = np.abs(np.asarray(v, dtype=np.float64)).ravel() ** 2
    return np.sort(np.argsort(-f, kind="stable")[:k]).astype(np.int64)


def checks(c, acc, ys1, ys2, indented) -> dict:
    a1 = build(acc["t1A"], ys1, c, "A", indented)
    b1 = build(acc["t1B"], ys1, c, "B", indented)
    a2 = build(acc["t2A"], ys2, c, "A", indented)
    b2 = build(acc["t2B"], ys2, c, "B", indented)
    p1, p2 = Prof(a1, b1), Prof(a2, b2)
    L = p1.mean.shape[0]

    # check 1 and the twin unit, per layer and over all layers at once
    per = []
    for l in range(L):
        d = disattenuated(p1.mean[l], p1.se[l], p2.mean[l], p2.se[l])
        per.append({"cosine": d["cosine"], "disattenuated": d["disattenuated"],
                    "distance": relative_distance(p1.mean[l], p2.mean[l]),
                    "chord": chord(p1.mean[l], p2.mean[l])})
    unit = {"median_over_layers": float(np.median([p["distance"] for p in per])),
            "layer12": per[MID]["distance"],
            "flat": relative_distance(p1.mean, p2.mean),
            "chord_median_over_layers": float(np.median([p["chord"] for p in per])),
            "chord_layer12": per[MID]["chord"],
            "chord_flat": chord(p1.mean.ravel(), p2.mean.ravel())}
    out = {"construct": c, "prompts": "indented 480" if indented else "all 720",
           "n_a": a1.n, "n_b": b1.n, "cores_a": len(a1.core_means), "cores_b": len(b1.core_means),
           "1 twins": {"median_cosine": float(np.median([p["cosine"] for p in per])),
                       "median_disattenuated": float(np.median([p["disattenuated"] for p in per])),
                       "flat_cosine": cosine(p1.mean.ravel(), p2.mean.ravel()),
                       "layer12_cosine": per[MID]["cosine"],
                       "per_layer_cosine": [round(p["cosine"], 5) for p in per]},
           "twin_unit": unit,
           "norm_layer12": float(np.linalg.norm(p1.mean[MID]))}

    # check 5 (suite's 6): do the stated uncertainties cover the twin difference?
    diff = p1.mean - p2.mean
    se = np.sqrt(p1.se ** 2 + p2.se ** 2)
    bse = np.sqrt(p1.boot ** 2 + p2.boot ** 2)
    out["5 calibration"] = {
        "prompt_se_coverage": float((np.abs(diff) <= 1.96 * se).mean()),
        "core_se_inflation": float(np.median(np.abs(diff) / np.maximum(se, 1e-12)) / 0.6745),
        "bootstrap_coverage": float((np.abs(diff) <= 1.96 * bse).mean()),
        "bootstrap_inflation": float(np.median(np.abs(diff) / np.maximum(bse, 1e-12)) / 0.6745)}

    # check 8: the smooth floor's eps, profile rebuilt at each floor, over all layers at once
    base = p1.mean
    e8 = {}
    for e in EPS_GRID:
        if e == DEFAULT_EPS:
            continue
        ya = Yardstick(ys1.cells, eps=e)
        pe = build(acc["t1A"], ya, c, "A", indented).mean - build(acc["t1B"], ya, c, "B",
                                                                    indented).mean
        dist = relative_distance(base, pe)
        e8[str(e)] = {"relative_distance": dist,
                      "twin_units_flat": dist / unit["flat"],
                      "twin_units_median_layer": dist / unit["median_over_layers"],
                      "chord_flat": chord(base.ravel(), pe.ravel()),
                      "chord_twin_units": chord(base.ravel(), pe.ravel()) / unit["chord_flat"]}
    out["8 eps"] = {"vs_default": e8,
                    "worst_twin_units_flat": max(v["twin_units_flat"] for v in e8.values()),
                    "worst_chord_twin_units": max(v["chord_twin_units"] for v in e8.values())}

    # check 4: the second filling (alt, twin 1's A cores) minus twin 1's B, at layer 12
    if acc.get("altA") is not None:
        aa = build(acc["altA"], ys1, c, "A", indented)
        pa = aa.mean - b1.mean
        dist = relative_distance(base[MID], pa[MID])
        out["4 second filling"] = {
            "n_alt": aa.n, "cores_alt": len(aa.core_means),
            "cosine_layer12": cosine(base[MID], pa[MID]),
            "relative_distance_layer12": dist,
            "twin_units_layer12": dist / unit["layer12"],
            "twin_units_vs_median_unit": dist / unit["median_over_layers"],
            "chord_twin_units_layer12": chord(base[MID], pa[MID]) / unit["chord_layer12"],
            # the released (pi(A)) form, for the comparison table
            "piA_cosine_layer12": cosine(a1.mean[MID], aa.mean[MID]),
            "piA_relative_distance_layer12": relative_distance(a1.mean[MID], aa.mean[MID])}

    # C13: set B re-weighted to set A's cell shares, twin 1 (a sensitivity, D5b)
    share = a_cell_share(acc["t1A"], indented)
    brw = reweighted(acc["t1B"], ys1, c, share, indented)
    prw = a1.mean - brw
    out["13 B reweighted"] = {
        "relative_distance_flat": relative_distance(base, prw),
        "twin_units_flat": relative_distance(base, prw) / unit["flat"],
        "cosine_flat": cosine(base.ravel(), prw.ravel()),
        "carrier_overlap": float(np.intersect1d(carriers_flat(base), carriers_flat(prw)).size / 7373)}

    # C8: the two-role constructs with set B free of the second role (both twins); the carrier
    # sets are stored so the cross-construct overlaps can be taken once all eight are done
    if c in TWO_ROLE:
        sf = {}
        for t, (ka, kb, yy) in {"twin1": ("t1A", "t1B", ys1), "twin2": ("t2A", "t2B", ys2)}.items():
            aa_ = build(acc[ka], yy, c, "A", indented)
            bb_ = build(acc[kb], yy, c, "B", indented, drop=":sibling:")
            sf[t] = (aa_.mean - bb_.mean)
        np.savez_compressed(OUT / f"siblingfree_{c}{'_indented' if indented else ''}.npz",
                            twin1=carriers_flat(sf["twin1"]), twin2=carriers_flat(sf["twin2"]),
                            twin1_whole=carriers_flat(base), twin2_whole=carriers_flat(p2.mean))
        out["8x sibling-free B"] = {
            "cores_b_sibling_free": len(build(acc["t1B"], ys1, c, "B", indented,
                                             drop=":sibling:").core_means),
            "overlap_with_whole_B_profile": float(np.intersect1d(
                carriers_flat(sf["twin1"]), carriers_flat(base)).size / 7373),
            "ceiling_sibling_free": float(np.intersect1d(
                carriers_flat(sf["twin1"]), carriers_flat(sf["twin2"])).size / 7373)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    from huggingface_hub import HfApi
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    files = {f.split("/")[-1] for f in HfApi().list_repo_files(REPO, repo_type="dataset")
             if f.startswith(f"record/{REF}/")}
    stems = sorted({n.split("__", 1)[1][:-len("_A_acc.npz")] for n in files
                    if n.startswith("twin1__") and n.endswith("_A_acc.npz")})
    if args.only:
        stems = [s for s in stems if s in set(args.only.split(","))]
    ys1 = Yardstick.from_npz(fetch("twin1__C_cells.npz"))
    ys2 = Yardstick.from_npz(fetch("twin2__C_cells.npz"))
    done_path = OUT / "per_construct.jsonl"
    done = set()
    if done_path.exists():
        done = {json.loads(l)["construct"] for l in done_path.read_text().splitlines() if l}
    todo = [s for s in stems if s not in done]
    print(f"{len(stems)} constructs, {len(todo)} to do", flush=True)

    def names(s):
        return {"t1A": f"twin1__{s}_A_acc.npz", "t1B": f"twin1__{s}_B_acc.npz",
                "t2A": f"twin2__{s}_A_acc.npz", "t2B": f"twin2__{s}_B_acc.npz",
                "altA": f"alt__{s}_A_acc.npz"}

    def get(s):
        return s, {k: (fetch(n) if n in files else None) for k, n in names(s).items()}

    with ThreadPoolExecutor(max_workers=max(1, args.jobs // 4)) as ex:
        for s, paths in ex.map(get, todo):
            t0 = time.time()
            acc = {k: (np.load(p) if p is not None else None) for k, p in paths.items()}
            rec = {"construct": s, "pooled": checks(s, acc, ys1, ys2, False)}
            if s in TWELVE:
                rec["indented"] = checks(s, acc, ys1, ys2, True)
            with open(done_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            for p in paths.values():
                if p is not None:
                    p.unlink(missing_ok=True)
            r = rec.get("indented", rec["pooled"])
            print(f"  {s:20} {time.time() - t0:5.1f}s  twin cos {r['1 twins']['median_cosine']:.3f}"
                  f"  unit L12 {r['twin_unit']['layer12']:.3f}"
                  f"  chk4 {r.get('4 second filling', {}).get('twin_units_layer12', float('nan')):.2f}"
                  f"  chk5 {r['5 calibration']['bootstrap_inflation']:.2f}"
                  f"  chk8 {r['8 eps']['worst_twin_units_flat']:.4f}", flush=True)
    shutil.rmtree(TMP / "record", ignore_errors=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
