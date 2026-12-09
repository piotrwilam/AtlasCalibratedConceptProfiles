"""C29 (Paper 1 v4): check 6's turnover on the 480 indented prompts, for For and With.

`check6_turnover.py` (version 1, CHECK6_TURNOVER.json) read the carrier sets of For and With at
the four references with per-prompt arrays, as recorded and with set B re-weighted to set A's
companion shares, on all 720 prompts. The paper quotes three things from it (B.3, F.1 row 8,
E.1 item 5): the overlap before against after at the final reference with the two conditions'
twin ceilings; how much lower the re-weighted ceiling is; and the largest change, under
re-weighting, of the overlap of carrier sets between pairs of references.

Here the same on the 480 indented prompts (D14), with three changes:
  * the scope filter of C24 (`load`: rows in recorder order, cut to the array, then INDENTED);
  * each twin standardised with its own yardstick, as the v4 profiles are (version 1 used twin
    1's for both);
  * a control: the as-recorded carrier sets against C18's v4 sets (`c18/carriers/<ref>.npz`,
    `<twin>/<c>|product`), which are built from per-core means; here the mean is over prompts,
    as the re-weighting needs, so the control reports the overlap rather than requiring 1.
Everything else is `check6_turnover.py`: the target list selected on both twins pooled and
applied to each twin; maximum-entropy weights solved once per twin on the prompts usable at all
four references; the carrier set the top 7,373 by squared value.

Downloads 32 per-prompt shards (9.3 GB) and 8 C_cells files to PB_SCRATCH, deleting each shard
after use. Nothing is uploaded. Writes $ATLAS_DATA/validation/paper1_v4/c29/C29_TURNOVER.json.
"""
from __future__ import annotations

import gzip
import itertools
import json
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from profilebattery.paths import data_root, dataset_repo  # noqa: E402
from experiments.check6_reweight import solve, targets, usable, weighted_mean  # noqa: E402
from experiments.check6_reweight import standardise as standardise_keep  # noqa: E402
from experiments.atlas import K, REFS4, _carriers  # noqa: E402
from profilebattery.profiles.profile import recorder_order  # noqa: E402
from profilebattery.profiles.scoped import INDENTED  # noqa: E402
from profilebattery.profiles.yardstick import Yardstick  # noqa: E402

REPO = dataset_repo()
D = data_root()
BATT = D / "phase_battery"
OUT = D / "validation/paper1_v4/c29"
C18 = D / "validation/paper1_v4/c18/carriers"
TMP = pathlib.Path(os.environ.get("PB_SCRATCH", tempfile.gettempdir())) / "c29dl"
PAIR = ("For", "With")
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


def overlap(a, b):
    inter = int(np.intersect1d(a, b).size)
    return {"intersection": inter, "overlap": inter / K, "jaccard": inter / (a.size + b.size - inter)}


def rows_indented(c, t, k, n):
    rows = recorder_order([json.loads(l) for l in gzip.open(BATT / t / f"{c}_{k}.jsonl.gz", "rt")])
    rows = rows[:n]
    idx = [i for i, r in enumerate(rows) if r.get("scope") in INDENTED]
    return idx, [rows[i] for i in idx]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    inv = json.loads((D / "inventory/inventory_v2.json").read_text())["constructs"]
    ys = {(ref, t): Yardstick.from_npz(fetch(ref, f"{t}__C_cells.npz")) for ref in REFS4 for t in TWINS}
    doc = {"what": "check 6's turnover (check6_turnover.py) on the 480 indented prompts, each twin "
                   "on its own yardstick; For and With at the four references with per-prompt arrays",
           "references": list(REFS4), "per_construct": {}}

    for c in PAIR:
        # rows need the array length; read it from the first reference's shard header lazily
        shards = {}

        def prim(ref, t, k):
            p = fetch(ref, f"{t}__{c}_{k}.npz")
            with np.load(p) as z:
                a = np.asarray(z["primary"])
            p.unlink(missing_ok=True)
            return a

        # the indented rows, and the prompts usable at all four references, per twin and set
        first = {(t, k): prim(REFS4[0], t, k) for t in TWINS for k in "AB"}
        sel = {}
        for t in TWINS:
            for k in "AB":
                idx, rs = rows_indented(c, t, k, first[(t, k)].shape[0])
                per = [set(i for i, _ in usable(rs, ys[(ref, t)], c)) for ref in REFS4]
                both = sorted(set.intersection(*per))
                sel[(t, k)] = {"idx": idx, "rows": rs, "keep": [(i, None) for i in both]}
        # the cell of each kept row is needed by standardise; recompute with usable on the subset
        for (t, k), s in sel.items():
            sub = [s["rows"][i] for i, _ in s["keep"]]
            ku = usable(sub, ys[(REFS4[0], t)], c)
            assert len(ku) == len(sub)
            s["keep"] = [(s["keep"][j][0], cell) for j, cell in ku]

        pooled = {k: [sel[(t, k)]["rows"][i] for t in TWINS for i, _ in sel[(t, k)]["keep"]] for k in "AB"}
        shared, _, _ = targets(c, pooled, inv)
        entry = {"n_prompts": {f"{t}/{k}": len(sel[(t, k)]["keep"]) for t in TWINS for k in "AB"},
                 "target_list": shared, "weights": {}, "per_reference": {}, "pairs": {},
                 "control_vs_c18": {}}
        w = {}
        for t in TWINS:
            rs = {k: [sel[(t, k)]["rows"][i] for i, _ in sel[(t, k)]["keep"]] for k in "AB"}
            names, tgt, X = targets(c, rs, inv, names=shared)
            w[t], info = solve(X, tgt)
            if w[t] is None:
                raise SystemExit(f"REFUSED: {c}/{t}: re-weighting infeasible on the indented prompts ({info})")
            entry["weights"][t] = {"n_targets": len(names), **{k: info[k] for k in
                                   ("ess", "ess_fraction", "max_moment_error")}}

        car = {"as_recorded": {}, "reweighted": {}}
        for ref in REFS4:
            for t in TWINS:
                z = {}
                for k in "AB":
                    a = first.pop((t, k)) if ref == REFS4[0] else prim(ref, t, k)
                    a = a[sel[(t, k)]["idx"]]
                    z[k] = standardise_keep(a, sel[(t, k)]["keep"], ys[(ref, t)])
                    del a
                ma = weighted_mean(z["A"], np.ones(len(z["A"])))
                car["as_recorded"][(ref, t)] = _carriers(ma - weighted_mean(z["B"], np.ones(len(z["B"]))))
                car["reweighted"][(ref, t)] = _carriers(ma - weighted_mean(z["B"], w[t]))
                del z
                with np.load(C18 / f"{ref}.npz") as cz:
                    ref_set = np.sort(np.asarray(cz[f"{t}/{c}|product"], np.int64))
                entry["control_vs_c18"][f"{ref}/{t}"] = overlap(car["as_recorded"][(ref, t)], ref_set)["overlap"]
            e = {cond: {"ceiling": overlap(car[cond][(ref, "twin1")], car[cond][(ref, "twin2")])} for cond in car}
            with np.load(C18 / f"{ref}.npz") as cz:
                e["c18_ceiling"] = overlap(np.asarray(cz[f"twin1/{c}|product"], np.int64),
                                           np.asarray(cz[f"twin2/{c}|product"], np.int64))["overlap"]
            for t in TWINS:
                e[f"as_recorded_vs_reweighted_{t}"] = overlap(car["as_recorded"][(ref, t)], car["reweighted"][(ref, t)])
            entry["per_reference"][ref] = e
            print(f"  {c:<5s} {ref:<22s} ceiling {e['as_recorded']['ceiling']['overlap']:.4f} "
                  f"(C18 {e['c18_ceiling']:.4f}) -> re-weighted {e['reweighted']['ceiling']['overlap']:.4f}; "
                  f"before vs after, twin1 {e['as_recorded_vs_reweighted_twin1']['overlap']:.4f}; "
                  f"control {entry['control_vs_c18'][f'{ref}/twin1']:.4f}  {time.time() - t0:.0f}s", flush=True)

        for r1, r2 in itertools.combinations(REFS4, 2):
            p = {cond: {"overlap": overlap(car[cond][(r1, "twin1")], car[cond][(r2, "twin1")])["overlap"],
                        "overlap_twin2": overlap(car[cond][(r1, "twin2")], car[cond][(r2, "twin2")])["overlap"]}
                 for cond in car}
            p["change_in_overlap"] = p["reweighted"]["overlap"] - p["as_recorded"]["overlap"]
            p["change_in_overlap_twin2"] = p["reweighted"]["overlap_twin2"] - p["as_recorded"]["overlap_twin2"]
            entry["pairs"][f"{r1}|{r2}"] = p
        pr = entry["per_reference"]
        entry["summary"] = {
            "final_before_vs_after_twin1": pr[REFS4[-1]]["as_recorded_vs_reweighted_twin1"]["overlap"],
            "final_before_vs_after_twin2": pr[REFS4[-1]]["as_recorded_vs_reweighted_twin2"]["overlap"],
            "final_ceilings": {cond: pr[REFS4[-1]][cond]["ceiling"]["overlap"] for cond in car},
            "ceiling_drop": {r: pr[r]["as_recorded"]["ceiling"]["overlap"] - pr[r]["reweighted"]["ceiling"]["overlap"]
                             for r in REFS4},
            "max_abs_change_in_overlap_twin1": max(abs(p["change_in_overlap"]) for p in entry["pairs"].values()),
            "max_abs_change_in_overlap_twin2": max(abs(p["change_in_overlap_twin2"]) for p in entry["pairs"].values()),
            "control_min_vs_c18": min(entry["control_vs_c18"].values())}
        doc["per_construct"][c] = entry
        (OUT / "C29_TURNOVER.json").write_text(json.dumps(doc, indent=1, default=float))

    doc["minutes"] = (time.time() - t0) / 60
    doc["script"] = "experiments/v4/c29_check6_turnover.py"
    (OUT / "C29_TURNOVER.json").write_text(json.dumps(doc, indent=1, default=float))
    for c, v in doc["per_construct"].items():
        s = v["summary"]
        print(f"\n{c}: final before vs after {s['final_before_vs_after_twin1']:.3f} (twin2 "
              f"{s['final_before_vs_after_twin2']:.3f}); ceilings {s['final_ceilings']}")
        print("  ceiling drop " + ", ".join(f"{r[-7:]} {d:+.3f}" for r, d in s["ceiling_drop"].items()))
        print(f"  largest change of between-reference overlap: twin1 {s['max_abs_change_in_overlap_twin1']:.4f}, "
              f"twin2 {s['max_abs_change_in_overlap_twin2']:.4f}; control vs C18 min {s['control_min_vs_c18']:.4f}")
    print(f"{doc['minutes']:.1f} min -> {OUT / 'C29_TURNOVER.json'}")


if __name__ == "__main__":
    main()
