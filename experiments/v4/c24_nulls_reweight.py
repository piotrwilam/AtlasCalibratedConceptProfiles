"""C24 (Paper 1 v4, D20 items 2 and 3): the two nulls with 100 draws, and check 6's re-weighting
over all layers, with the twelve scope-varying constructs on their indented prompts.

**Item 2, checks 7a and 7b.** The released suite ran them with 8 draws each (not 20), on all 720
prompts, and Table B.1 quotes the ratio of the layer-12 norm of the profile to the null's 95th
percentile (`NULL_RATIOS.json`). Here, for the 31 constructs with per-prompt arrays, at the final
reference, twin 1, with 100 draws and the twelve on their 480 indented prompts:
  7a       pool A and B, relabel at random keeping the sizes, A-mean minus B-mean
           (`checks.null_scrambled`'s definition; it is already a null for the profile);
  7b       on the profile: A and B each split in half by core, and the profile of one half
           against the profile of the other, ||(A1 - B1) - (A2 - B2)||;
  7b_piA   the released 7b, one A set split in half by core (`checks.null_split_half`),
           kept for continuity;
  ratio    the layer-12 norm of the profile over the null's 95th percentile at layer 12; the
           smallest ratio over the 24 layers is reported beside it.
The means are computed once on the standardised prompts and then averaged over index subsets:
`profile.build`'s mean is the plain mean of its usable prompts, so this is the same arithmetic,
and the random draws are those of the released functions (same seed, same calls). The script
checks this against `checks.null_scrambled` and `checks.null_split_half` on its first construct.

**Item 3, check 6's re-weighting** (`check6_reweight.py`) for For, If, While and With: set B
re-weighted to A's companion shares (maximum-entropy weights, both twins pooled, twin 1's
yardstick, as released), on the indented prompts of both sets, and the shift over all 24 layers
and at layer 12 in the twin unit of v4 (C5, indented form).

Inputs: per-prompt arrays from the private dataset (fetched, deleted after use). Nothing uploaded.
Writes $ATLAS_DATA/validation/paper1_v4/c24/{nulls.jsonl, REWEIGHT.json}.

    python experiments/v4/c24_nulls_reweight.py [--part nulls|reweight|both] [--n-rep 100]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from profilebattery.profiles.profile import cell_of, recorder_order  # noqa: E402
from profilebattery.profiles.scoped import INDENTED  # noqa: E402
from profilebattery.profiles.yardstick import Yardstick  # noqa: E402
from profilebattery.validation.metrics import relative_distance  # noqa: E402
from profilebattery.paths import data_root, dataset_repo

REPO = dataset_repo()
REF = "pretrain_iter_0484865"
D = data_root()
BATT = D / "phase_battery"
OUT = D / "validation/paper1_v4/c24"
TMP = pathlib.Path(os.environ.get("PB_SCRATCH", tempfile.gettempdir())) / "c24dl"
TWELVE = {"Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With"}
MID = 12


def fetch(name):
    from huggingface_hub import hf_hub_download
    for i in range(6):
        try:
            return pathlib.Path(hf_hub_download(REPO, f"record/{REF}/{name}", repo_type="dataset",
                                                local_dir=str(TMP)))
        except Exception:                                    # noqa: BLE001
            if i == 5:
                raise
            time.sleep(5 * (i + 1))


def load(stem, twin, kind, indented):
    """Rows and primary [n, 24, 6144] (float32), the rows in recorder order, optionally indented."""
    rows = recorder_order([json.loads(l) for l in gzip.open(BATT / twin / f"{stem}_{kind}.jsonl.gz", "rt")])
    p = fetch(f"{twin}__{stem}_{kind}.npz")
    with np.load(p) as z:
        prim = np.asarray(z["primary"], dtype=np.float32)
    rows = rows[:prim.shape[0]]
    if indented:
        keep = [i for i, r in enumerate(rows) if r.get("scope") in INDENTED]
        rows, prim = [rows[i] for i in keep], prim[keep]
    return rows, prim, p


def standardise(prim, rows, ys):
    """z of the usable prompts (build's filter), float32, and the usable rows."""
    L = prim.shape[1]
    keep = [(i, cell_of(r)) for i, r in enumerate(rows) if all(ys.has(l, cell_of(r)) for l in range(L))]
    cache = {}
    z = np.empty((len(keep), L, prim.shape[2]), np.float32)
    for j, (i, c) in enumerate(keep):
        if c not in cache:
            cache[c] = (np.stack([ys.mu(l, c) for l in range(L)]).astype(np.float32),
                        np.stack([ys.sigma(l, c) for l in range(L)]).astype(np.float32))
        z[j] = (prim[i] - cache[c][0]) / cache[c][1]
    return z, [rows[i] for i, _ in keep]


def by_core(rows):
    out = {}
    for i, r in enumerate(rows):
        out.setdefault(r.get("core_id", "?"), []).append(i)
    return out


def halves(rng, groups):
    left, right = [], []
    for idx in groups.values():
        perm = rng.permutation(idx)
        left.extend(perm[: len(perm) // 2].tolist())
        right.extend(perm[len(perm) // 2:].tolist())
    return left, right


def summary(arr):
    return {"median_by_layer": np.median(arr, axis=0).tolist(),
            "p95_by_layer": np.percentile(arr, 95, axis=0).tolist(),
            "p95_layer12": float(np.percentile(arr[:, MID], 95))}


def nulls(za, ra, zb, rb, n_rep, seed=0):
    real = np.linalg.norm(za.mean(0) - zb.mean(0), axis=1)            # per layer
    out = {"real_norm_by_layer": real.tolist(), "real_norm_layer12": float(real[MID]),
           "n_a": len(za), "n_b": len(zb), "n_rep": n_rep}
    # 7a: released null_scrambled's draws (pool A then B, permute, first n_a are "A")
    rng = np.random.default_rng(seed)
    pool = np.concatenate([za, zb])
    s = []
    for _ in range(n_rep):
        perm = rng.permutation(len(pool))
        s.append(np.linalg.norm(pool[perm[:len(za)]].mean(0) - pool[perm[len(za):]].mean(0), axis=1))
    out["7a"] = summary(np.stack(s))
    # 7b on pi(A): released null_split_half's draws
    rng = np.random.default_rng(seed)
    ga, s = by_core(ra), []
    for _ in range(n_rep):
        l, r = halves(rng, ga)
        s.append(np.linalg.norm(za[l].mean(0) - za[r].mean(0), axis=1))
    out["7b_piA"] = summary(np.stack(s))
    # 7b on the profile: A and B each split in half by core
    rng = np.random.default_rng(seed)
    gb, s = by_core(rb), []
    for _ in range(n_rep):
        la, ra_ = halves(rng, ga)
        lb, rb_ = halves(rng, gb)
        s.append(np.linalg.norm((za[la].mean(0) - zb[lb].mean(0)) - (za[ra_].mean(0) - zb[rb_].mean(0)), axis=1))
    out["7b"] = summary(np.stack(s))
    for k in ("7a", "7b", "7b_piA"):
        p95 = np.array(out[k]["p95_by_layer"])
        out[k]["ratio_layer12"] = float(real[MID] / p95[MID])
        out[k]["ratio_min_over_layers"] = float((real / p95).min())
        out[k]["layer_of_min_ratio"] = int((real / p95).argmin())
    return out


def control(stem, ys):
    """The fast path against the released functions, 3 draws, first construct."""
    from profilebattery.validation.checks import null_scrambled, null_split_half
    ra, pa, _ = load(stem, "twin1", "A", False)
    rb, pb, _ = load(stem, "twin1", "B", False)
    za, ua = standardise(pa, ra, ys)
    zb, ub = standardise(pb, rb, ys)
    mine = nulls(za, ua, zb, ub, 3)
    ref7a = null_scrambled(pa, ra, pb, rb, ys, stem, n_rep=3)
    ref7b = null_split_half(pa, ra, ys, stem, n_rep=3)
    d = max(abs(a - b) for a, b in zip(mine["7a"]["p95_by_layer"], ref7a["p95_by_layer"]))
    e = max(abs(a - b) for a, b in zip(mine["7b_piA"]["p95_by_layer"], ref7b["p95_by_layer"]))
    print(f"control on {stem}: |7a p95 diff| {d:.2e}, |7b p95 diff| {e:.2e}", flush=True)
    if d > 1e-3 or e > 1e-3:
        raise SystemExit("the fast path does not reproduce the released nulls")
    return {"construct": stem, "max_abs_diff_7a_p95": d, "max_abs_diff_7b_p95": e}


def part_nulls(ys, n_rep, prefetch):
    sub = json.loads((D / "validation/battery/PER_PROMPT_SUBSET.json").read_text())["subset"]
    stems = {c: (c if (BATT / "twin1" / f"{c}_A.jsonl.gz").exists() else f"{c}__builtin") for c in sub}
    todo = sorted(c for c in sub if c != "tuple")          # tuple has no per-prompt arrays
    done_path = OUT / "nulls.jsonl"
    done = {json.loads(l)["construct"] for l in done_path.read_text().splitlines()} if done_path.exists() else set()
    if not (OUT / "CONTROL.json").exists():
        (OUT / "CONTROL.json").write_text(json.dumps(control("For", ys), indent=1))
    todo = [c for c in todo if c not in done]
    pool = ThreadPoolExecutor(max_workers=prefetch)
    pre = {c: [pool.submit(fetch, f"twin1__{stems[c]}_{k}.npz") for k in "AB"] for c in todo}
    for c in todo:
        t0 = time.time()
        for f in pre[c]:
            f.result()
        try:
            ind = c in TWELVE
            ra, pa, fa = load(stems[c], "twin1", "A", ind)
            rb, pb, fb = load(stems[c], "twin1", "B", ind)
            za, ua = standardise(pa, ra, ys)
            zb, ub = standardise(pb, rb, ys)
            rec = {"construct": c, "prompts": "indented 480" if ind else "all 720", **nulls(za, ua, zb, ub, n_rep)}
            fa.unlink(missing_ok=True)
            fb.unlink(missing_ok=True)
        except Exception as e:                                # noqa: BLE001
            rec = {"construct": c, "error": f"{type(e).__name__}: {e}"}
        with open(done_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"  {c:24} {time.time() - t0:5.0f}s  " + (rec.get("error") or
              f"7a {rec['7a']['ratio_layer12']:.1f}  7b {rec['7b']['ratio_layer12']:.1f}  "
              f"7b(piA) {rec['7b_piA']['ratio_layer12']:.1f}"), flush=True)


def part_reweight(ys):
    import experiments.check6_reweight as RW
    from profilebattery.generate.audit import COMPONENTS, present
    inv = json.loads((D / "inventory/inventory_v2.json").read_text())["constructs"]
    c5 = {json.loads(l)["construct"]: json.loads(l) for l in
          (D / "validation/paper1_v4/c5/per_construct.jsonl").read_text().splitlines()}
    doc = {"what": "check 6's re-weighting (check6_reweight.py) on the indented prompts, shift over "
                   "all layers and at layer 12, in the v4 twin unit (C5, indented form)",
           "per_construct": {}}
    for c in ("For", "If", "While", "With"):
        rows, prim = {}, {}
        for k in "AB":
            parts = [load(c, t, k, True) for t in ("twin1", "twin2")]
            rows[k] = [r for rs, _, _ in parts for r in rs]
            prim[k] = np.concatenate([p for _, p, _ in parts])
            for _, _, f in parts:
                f.unlink(missing_ok=True)
        z = {k: standardise(prim[k], rows[k], ys) for k in "AB"}
        rs = {k: z[k][1] for k in "AB"}
        seen = {k: [present(r["text"], c, 1) for r in rs[k]] for k in "AB"}
        comps = sorted({x for k in seen for st in seen[k] for x in st})
        sh = {k: {x: float(np.mean([x in st for st in seen[k]])) for x in comps} for k in "AB"}
        ex = set(COMPONENTS.get(c, ())) | set(inv.get(c, {}).get("components") or ())
        names = [x for x in comps if x not in ex and abs(sh["A"][x] - sh["B"][x]) > RW.CAP]
        X = np.array([[x in st for st in seen["B"]] for x in names], float).T
        t = np.array([sh["A"][x] for x in names])
        w, info = RW.solve(X, t)
        e = {"n_a": len(rs["A"]), "n_b": len(rs["B"]), "n_targets": len(names),
             **{k: v for k, v in info.items() if k != "unreachable"}}
        if w is None:
            e["outcome"] = "IMPOSSIBLE"
            doc["per_construct"][c] = e
            print(f"  {c:6} IMPOSSIBLE ({info.get('total_moment_violation', float('nan')):.3f})", flush=True)
            continue
        a = z["A"][0].mean(0).astype(np.float64)
        b = z["B"][0].mean(0).astype(np.float64)
        brw = np.tensordot(w / w.sum(), z["B"][0].astype(np.float64), axes=(0, 0))
        base, rw = a - b, a - brw
        unit = c5[c]["indented"]["twin_unit"]
        e.update({"outcome": "run",
                  "relative_distance_flat": relative_distance(base, rw),
                  "twin_units_flat": relative_distance(base, rw) / unit["flat"],
                  "relative_distance_layer12": relative_distance(base[MID], rw[MID]),
                  "twin_units_layer12": relative_distance(base[MID], rw[MID]) / unit["layer12"],
                  "cosine_flat": float(base.ravel() @ rw.ravel() / (np.linalg.norm(base) * np.linalg.norm(rw)))})
        doc["per_construct"][c] = e
        print(f"  {c:6} all layers {e['twin_units_flat']:.2f}  layer 12 {e['twin_units_layer12']:.2f} twin units", flush=True)
    (OUT / "REWEIGHT.json").write_text(json.dumps(doc, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="both")
    ap.add_argument("--n-rep", type=int, default=100)
    ap.add_argument("--prefetch", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    ys = Yardstick.from_npz(fetch("twin1__C_cells.npz"))
    if a.part in ("reweight", "both"):
        part_reweight(ys)
    if a.part in ("nulls", "both"):
        part_nulls(ys, a.n_rep, a.prefetch)
    print("done", flush=True)


if __name__ == "__main__":
    main()
