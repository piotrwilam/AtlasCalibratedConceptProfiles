"""C6 (Paper 1 v4, decision D1): checks 2 and 3 on the profile, A minus B, for the 31 constructs.

The released checks 2 (number of prompts) and 3 (length) are computed on pi(A) alone
(`checks.convergence`, `checks.length_sensitivity`), and check 2 compares a subsample with the
full set that contains it. Here, at the final reference and layer 12 as released:
  check 2  a subsample of A (k per core, k = 1, 3, 7, 15, 22: 8 ... 176 prompts) and the same
           fraction of B per B core give a profile; it is compared (a) with the full profile, as
           released, and (b) with the profile of the held-out rest, which shares no prompt;
           8 draws, seed 0; the n at which the mean cosine first reaches 0.99 is reported
  check 3  a profile per padding level (A and B at that level); per neuron, the spread across
           levels over the mean core-level SE; flagged above 3
D14: the scope-varying constructs among the 31 use their indented prompts only.
The per-prompt arrays (31 constructs, twin 1) are fetched per construct and deleted.
Writes $ATLAS_DATA/validation/paper1_v4/c6/ (local only).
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

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from profilebattery.profiles.profile import cell_of, recorder_order  # noqa: E402
from profilebattery.profiles.scoped import INDENTED  # noqa: E402
from profilebattery.profiles.yardstick import Yardstick  # noqa: E402
from profilebattery.validation.metrics import cosine, disattenuated  # noqa: E402
from profilebattery.paths import data_root, dataset_repo

REPO = dataset_repo()
REF = "pretrain_iter_0484865"
D = data_root()
BATT = D / "phase_battery"
OUT = D / "validation/paper1_v4/c6"
#: where fetched record files are kept while in use; deleted after use
TMP = pathlib.Path(os.environ.get("PB_SCRATCH", tempfile.gettempdir())) / "c6dl"
TWELVE = {"Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With"}
MID = 12
KS = (1, 3, 7, 15, 22)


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


def standardised(stem, kind, ys, indented):
    """z at layer MID and over all layers' norms are not needed: layer MID only, float64."""
    rows = recorder_order([json.loads(l) for l in gzip.open(BATT / "twin1" / f"{stem}_{kind}.jsonl.gz", "rt")])
    p = fetch(f"twin1__{stem}_{kind}.npz")
    with np.load(p) as z:
        prim = np.asarray(z["primary"][:, MID, :], dtype=np.float64)
    p.unlink(missing_ok=True)
    keep, cells = [], []
    for i, r in enumerate(rows[:prim.shape[0]]):
        if indented and r.get("scope") not in INDENTED:
            continue
        c = cell_of(r)
        if not ys.has(MID, c):
            continue
        keep.append(i)
        cells.append(c)
    x = prim[keep]
    for c in set(cells):
        idx = [j for j, cc in enumerate(cells) if cc == c]
        x[idx] = (x[idx] - ys.mu(MID, c)) / ys.sigma(MID, c)
    meta = [rows[i] for i in keep]
    return x, meta


def core_profile(x, meta, idx):
    """Mean over prompts (as `build`), and the core-level SE (as `core_se`)."""
    sub = x[idx]
    by = {}
    for j, i in enumerate(idx):
        by.setdefault(meta[i].get("core_id", "?"), []).append(j)
    cm = np.stack([sub[v].mean(axis=0) for v in by.values()])
    se = cm.std(axis=0, ddof=1) / np.sqrt(len(cm)) if len(cm) > 1 else np.zeros(sub.shape[1])
    return sub.mean(axis=0), se


def by_core(meta):
    out = {}
    for i, r in enumerate(meta):
        out.setdefault(r.get("core_id", "?"), []).append(i)
    return out


def check2(xa, ma, xb, mb, seed=0, reps=8):
    rng = np.random.default_rng(seed)
    full = core_profile(xa, ma, list(range(len(xa))))[0] - core_profile(xb, mb, list(range(len(xb))))[0]
    ca, cb = by_core(ma), by_core(mb)
    curve = []
    for k in KS:
        frac = k / np.mean([len(v) for v in ca.values()])
        cf, ch, dh = [], [], []
        for _ in range(reps):
            pa = [i for v in ca.values() for i in rng.choice(v, size=min(k, len(v)), replace=False)]
            pb = [i for v in cb.values()
                  for i in rng.choice(v, size=max(1, min(len(v), int(round(frac * len(v))))), replace=False)]
            ra = sorted(set(range(len(xa))) - set(pa))
            rb = sorted(set(range(len(xb))) - set(pb))
            sa, sea = core_profile(xa, ma, pa)
            sb, seb = core_profile(xb, mb, pb)
            ha, hea = core_profile(xa, ma, ra)
            hb, heb = core_profile(xb, mb, rb)
            sub, held = sa - sb, ha - hb
            cf.append(cosine(sub, full))
            ch.append(cosine(sub, held))
            dh.append(disattenuated(sub, np.sqrt(sea ** 2 + seb ** 2), held,
                                    np.sqrt(hea ** 2 + heb ** 2))["disattenuated"])
        curve.append({"k_per_core": k, "n_a": len(pa), "n_b": len(pb),
                      "cos_vs_full": float(np.mean(cf)), "cos_vs_heldout": float(np.mean(ch)),
                      "disatt_vs_heldout": float(np.nanmean(dh))})

    def first(key):
        for p in curve:
            if p[key] >= 0.99:
                return p["n_a"]
        return None
    return {"curve": curve, "n_for_0.99_vs_full": first("cos_vs_full"),
            "n_for_0.99_vs_heldout": first("cos_vs_heldout"),
            "n_for_0.99_disatt_vs_heldout": first("disatt_vs_heldout")}


def check3(xa, ma, xb, mb):
    pads = sorted({int(r.get("padding", 0)) for r in ma})
    profs, ses = [], []
    for pd in pads:
        ia = [i for i, r in enumerate(ma) if int(r.get("padding", 0)) == pd]
        ib = [i for i, r in enumerate(mb) if int(r.get("padding", 0)) == pd]
        if len(ia) < 8 or len(ib) < 8:
            continue
        a, sea = core_profile(xa, ma, ia)
        b, seb = core_profile(xb, mb, ib)
        profs.append(a - b)
        ses.append(np.sqrt(sea ** 2 + seb ** 2))
    stack, se = np.stack(profs), np.stack(ses).mean(axis=0)
    index = stack.std(axis=0, ddof=1) / np.maximum(se, 1e-12)
    return {"levels": pads, "index_median": float(np.median(index)),
            "flagged_units": int((index > 3).sum()), "flagged_share": float((index > 3).mean()),
            "pairs_cosine": [cosine(stack[i], stack[i + 1]) for i in range(len(stack) - 1)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--prefetch", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    sub = json.loads((D / "validation/battery/PER_PROMPT_SUBSET.json").read_text())["subset"]
    stems = {c: (c if (BATT / "twin1" / f"{c}_A.jsonl.gz").exists() else f"{c}__builtin") for c in sub}
    todo = [c for c in sorted(sub) if (BATT / "twin1" / f"{stems[c]}_A.jsonl.gz").exists()]
    if args.only:
        todo = [c for c in todo if c in args.only.split(",")]
    ys = Yardstick.from_npz(fetch("twin1__C_cells.npz"))
    done_path = OUT / "per_construct.jsonl"
    done = {json.loads(l)["construct"] for l in done_path.read_text().splitlines()} if done_path.exists() else set()
    print(f"{len(todo)} constructs ({len(sub)} in the subset)", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    todo = [c for c in todo if c not in done]
    pool = ThreadPoolExecutor(max_workers=args.prefetch)
    pre = {c: [pool.submit(fetch, f"twin1__{stems[c]}_{k}.npz") for k in ("A", "B")] for c in todo}
    for c in todo:
        for fu in pre[c]:
            try:
                fu.result()
            except Exception:                                  # noqa: BLE001
                pass
        t0 = time.time()
        try:
            rec = {"construct": c}
            forms = [("pooled", False)] + ([("indented", True)] if c in TWELVE else [])
            xa0, ma0 = standardised(stems[c], "A", ys, False)
            xb0, mb0 = standardised(stems[c], "B", ys, False)
            for form, ind in forms:
                if ind:
                    ka = [i for i, r in enumerate(ma0) if r.get("scope") in INDENTED]
                    kb = [i for i, r in enumerate(mb0) if r.get("scope") in INDENTED]
                    xa, ma, xb, mb = xa0[ka], [ma0[i] for i in ka], xb0[kb], [mb0[i] for i in kb]
                else:
                    xa, ma, xb, mb = xa0, ma0, xb0, mb0
                rec[form] = {"n_a": len(xa), "n_b": len(xb),
                             "2 prompts": check2(xa, ma, xb, mb), "3 length": check3(xa, ma, xb, mb)}
        except Exception as e:                                # noqa: BLE001
            rec = {"construct": c, "error": f"{type(e).__name__}: {e}"}
        with open(done_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        r = rec.get("indented") or rec.get("pooled") or {}
        print(f"  {c:18} {time.time() - t0:5.0f}s  "
              + (rec.get("error") or f"n0.99 full {r['2 prompts']['n_for_0.99_vs_full']} held "
                 f"{r['2 prompts']['n_for_0.99_vs_heldout']}  len idx {r['3 length']['index_median']:.2f}"
                 f" flagged {r['3 length']['flagged_share']:.3f}"), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
