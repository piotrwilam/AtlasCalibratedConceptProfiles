r"""C11 (Paper 1 v4) -- what "concentrated" (gate P2, Appendix A.6) is as computed.

Audit item 19 (NOTES §14.3). `validation/p2/P2_GATE_S15.json` has no writer in any repository
(grep over ~/Code, git history of ProfileBattery_private, ~/Ideas; the MAP file also lists it as
"not found"). Its inputs are `validation/p2/P2_INPUTS.json` (also writer-less; the run left
`$ATLAS_DATA/p2_run.log` and `p2fix.log`, 12 Oct 19:20-19:23). This script

1. re-derives every number of P2_GATE_S15.json from P2_INPUTS.json (the rule, reproduced);
2. counts P2 under each twin agreement definition and each reading of the noise unit;
3. reads the profiles' own TWINS.json (HF, ~105 KB each) to name check 1's agreement exactly;
4. optionally (--verify C ...) recomputes sparsity and cosine from the stored S15 profiles
   (`profiles/<ref>/twin{1,2}/<c>.npz`, array `concept`) for named constructs;
5. reads set B's composition from the phase battery to say whether B is sibling-free.

Writes only validation/paper1_v4/c11/.

    .venv/bin/python -m experiments.v4.c11_concentrated [--verify For Break ...]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib
import shutil
import tempfile

import numpy as np

from experiments.atlas import D, p1_set
from profilebattery.paths import dataset_repo

OUTD = D / "validation/paper1_v4/c11"
P2 = D / "validation/p2"
REPO = dataset_repo()
A, U = "pretrain_iter_0001000", "untrained"
UNITS, GAIN = 3.0, 0.20


def sparsity(v, k=0.05):
    f = np.abs(np.asarray(v, np.float64)).ravel() ** 2
    kk = int(round(k * f.size))
    return float(np.sort(f)[::-1][:kk].sum() / f.sum())


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def gate(inp, c, unit="max", agree="concept_cosine", twins=None):
    a, u = inp[c][A], inp[c][U]
    sp_a = (a["sparsity"] + a["sparsity_twin2"]) / 2
    sp_u = (u["sparsity"] + u["sparsity_twin2"]) / 2
    ua, uu = abs(a["sparsity"] - a["sparsity_twin2"]), abs(u["sparsity"] - u["sparsity_twin2"])
    w = {"max": max(ua, uu), "trained": ua, "untrained": uu, "mean": (ua + uu) / 2}[unit]
    if agree == "concept_cosine":
        ca, cu = a["agreement_recomputed"], u["agreement_recomputed"]
    elif agree == "check1_pooled":
        ca, cu = a["agreement"], u["agreement"]
    else:                                    # check 1 on the indented object where it exists
        ta, tu = twins[A][c], twins[U][c]
        ca = ta.get("indented", {}).get("twin_agreement", ta["twin_agreement"])
        cu = tu.get("indented", {}).get("twin_agreement", tu["twin_agreement"])
    d_sp, d_cos = sp_a - sp_u, ca - cu
    return {"d_sparsity": d_sp, "unit": w, "units": d_sp / w if w else float("inf"),
            "d_cosine": d_cos, "pass_sparsity": bool(w and d_sp > UNITS * w),
            "pass_agreement": bool(d_cos >= GAIN),
            "in": bool(w and d_sp > UNITS * w and d_cos >= GAIN)}


def fetch(path, into):
    from huggingface_hub import hf_hub_download
    return pathlib.Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=into))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", nargs="*", default=[])
    a = ap.parse_args()
    OUTD.mkdir(parents=True, exist_ok=True)
    inp = json.loads((P2 / "P2_INPUTS.json").read_text())
    old = json.loads((P2 / "P2_GATE_S15.json").read_text())
    cons = sorted(inp)
    p1 = p1_set()
    from profilebattery.profiles.names import resolve
    p1_in_tree, missing = resolve(sorted(p1), set(cons))
    assert not missing, missing
    p1_tree = set(p1_in_tree)

    # 1. reproduce P2_GATE_S15.json
    rep = {c: gate(inp, c) for c in cons}
    mism = [c for c in cons if abs(rep[c]["units"] - old["per_construct"][c]["units"]) > 1e-9
            or abs(rep[c]["d_cosine"] - old["per_construct"][c]["d_cosine"]) > 1e-12]
    p2 = sorted(c for c in cons if rep[c]["in"])
    assert p2 == sorted(old["p2"]), "P2 not reproduced"
    alt = sorted(c for c in cons if gate(inp, c, agree="check1_pooled")["in"])
    assert alt == sorted(old["p2_twins_json_agreement"]), "179 not reproduced"

    # 3. TWINS.json (the profile tree's partner-twin scalars) -- what `agreement` is
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="c11_"))
    twins = {}
    try:
        for ref in (A, U):
            t = json.loads(fetch(f"profiles/{ref}/TWINS.json", tmp).read_text())
            twins[ref] = t["constructs"]
        tj_match = max(abs(twins[r][c]["twin_agreement"] - inp[c][r]["agreement"])
                       for r in (A, U) for c in cons if c in twins[r])
        tu_match = max(abs(twins[r][c]["twin_unit"] - inp[c][r]["twin_unit"])
                       for r in (A, U) for c in cons if c in twins[r])
        n_indented = sum("indented" in twins[A][c] for c in cons if c in twins[A])

        # 4. recompute from the stored profiles for named constructs
        verify = {}
        for c in a.verify:
            row = {}
            for ref in (A, U):
                v = {}
                for tw in ("twin1", "twin2"):
                    p = fetch(f"profiles/{ref}/{tw}/{c}.npz", tmp)
                    with np.load(p) as z:
                        v[tw] = np.asarray(z["concept"], np.float64)
                        v[tw + "_has_indented"] = "concept_indented" in z.files
                    p.unlink()
                row[ref] = {"sparsity_twin1": sparsity(v["twin1"]),
                            "sparsity_twin2": sparsity(v["twin2"]),
                            "cosine": cosine(v["twin1"], v["twin2"]),
                            "shape": list(v["twin1"].shape),
                            "twin2_has_concept_indented": v["twin2_has_indented"],
                            "inputs_sparsity": inp[c][ref]["sparsity"],
                            "inputs_sparsity_twin2": inp[c][ref]["sparsity_twin2"],
                            "inputs_agreement_recomputed": inp[c][ref]["agreement_recomputed"]}
                r = row[ref]
                r["max_abs_diff"] = max(abs(r["sparsity_twin1"] - r["inputs_sparsity"]),
                                        abs(r["sparsity_twin2"] - r["inputs_sparsity_twin2"]),
                                        abs(r["cosine"] - r["inputs_agreement_recomputed"]))
            verify[c] = row
            print(f"  verified {c}: max |diff| "
                  f"{max(row[r]['max_abs_diff'] for r in row):.2e}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 2. counts under each definition
    counts = {}
    for agree in ("concept_cosine", "check1_pooled", "check1_indented_where_primary"):
        for unit in ("max", "trained", "untrained", "mean"):
            s = {c for c in cons if gate(inp, c, unit, agree, twins)["in"]}
            counts[f"{agree} | unit={unit}"] = {
                "n_188": len(s), "n_P1": len(s & p1_tree),
                "fail": sorted(set(cons) - s)}
    # the gate's agreement criterion alone, both definitions, and the margins
    marg = {c: {"d_cos_concept": rep[c]["d_cosine"],
                "d_cos_check1": gate(inp, c, agree="check1_pooled")["d_cosine"],
                "units": rep[c]["units"]} for c in cons}
    diffs = [abs(marg[c]["d_cos_concept"] - marg[c]["d_cos_check1"]) for c in cons]
    flips = sorted(set(p2) ^ set(alt))

    # 5. is B sibling-free?  Read the battery that was recorded.
    sib = {}
    for c in cons:
        f = D / "phase_battery/twin1" / f"{c}_B.jsonl.gz"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in gzip.open(f, "rt")]
        k = sum("sibling" in r.get("subtype", "") for r in rows)
        if k:
            sib[c] = {"sibling_prompts_twin1": k, "of": len(rows)}

    out = {
        "what": "gate P2 ('concentrated', Paper 1 A.6) as computed for the phase battery",
        "writer_of_P2_GATE_S15": "none found: no script in ~/Code (incl. git history of "
                                 "ProfileBattery_private), ~/Ideas or notebooks writes it or "
                                 "P2_INPUTS.json; only logs p2_run.log / p2fix.log (12 Oct). "
                                 "Readers: r0b_gates.py, step5_frequency.py, step6_token.py, "
                                 "step7.py, raw_norm_reread.py. This script reproduces it exactly "
                                 "from P2_INPUTS.json.",
        "rule_string_in_file": old["rule"],
        "reproduced": {"p2_count": len(p2), "p2_count_check1_agreement": len(alt),
                       "per_construct_mismatches": mism},
        "rule_as_computed": {
            "checkpoints": f"{U} against {A} (4.19 B tokens)",
            "space": "product space: all 24 x 6,144 = 147,456 entries of the concept profile",
            "profile": "`concept` of the S15 profile tree = pi(A) - pi(B), each the mean over "
                       "cores of the cell-standardised (20-cell yardstick) set means; the pooled-"
                       "over-scope profile, not `concept_indented`, also for the 24 scope-varying "
                       "constructs",
            "sparsity": "share of the squared norm in the top 5% of entries, per twin; the gate "
                        "uses the mean of twin 1 and twin 2",
            "noise_unit": "|sparsity(twin1) - sparsity(twin2)|, the larger of its values at the "
                          "two checkpoints (one draw; NOT the core-bootstrap SE that contract "
                          "C0.9 adopted by amendment E1 on the pilot)",
            "sparsity_criterion": "mean sparsity(4.19B) - mean sparsity(untrained) > 3 units",
            "twin_agreement": "cosine between twin 1's and twin 2's full product-space concept "
                              "profiles pi(A) - pi(B) (P2_INPUTS `agreement_recomputed`)",
            "agreement_criterion": "agreement(4.19B) - agreement(untrained) >= 0.20",
            "set_B": "all of set B as recorded, including the `other_role:sibling` prompts "
                     "(compute_profiles.py builds B with from_accumulators over every B core; no "
                     "drop). The pilot gate (p2_gate_spaces.py, Kernel.contrast) used a "
                     "sibling-free B.",
        },
        "check1_agreement": "TWINS.json `twin_agreement` = checks.twins(A, A2)['median_cosine']: "
                            "per layer, the cosine between the two twins' set-A means pi(A), "
                            "then the median over the 24 layers; pooled over scope "
                            f"(P2_INPUTS `agreement` equals it to {tj_match:.1e}; twin_unit to "
                            f"{tu_match:.1e}). {n_indented} constructs also carry an indented "
                            "variant.",
        "counts": counts,
        "agreement_definitions_differ": {
            "max_abs_diff_in_gain": max(diffs), "median_abs_diff_in_gain": float(np.median(diffs)),
            "constructs_that_change_membership": flips,
            "detail": {c: marg[c] for c in flips}},
        "set_B_sibling_prompts": {"n_constructs_with_siblings": len(sib), "detail": sib,
                                  "of_which_in_P2": sorted(set(sib) & set(p2)),
                                  "of_which_fail_P2": sorted(set(sib) - set(p2))},
        "P1": {"n": len(p1_tree), "P2_and_P1": len(set(p2) & p1_tree),
               "P2check1_and_P1": len(set(alt) & p1_tree),
               "P1_failing_P2": sorted(p1_tree - set(p2)),
               "P1_failing_P2_check1": sorted(p1_tree - set(alt))},
        "verify_from_profiles": verify,
        "fail_lists": {"concept_cosine": sorted(set(cons) - set(p2)),
                       "check1_pooled": sorted(set(cons) - set(alt))},
        "near_threshold": sorted(
            [{"construct": c, "units": rep[c]["units"], "d_cosine": rep[c]["d_cosine"]}
             for c in cons if rep[c]["units"] < 6 or rep[c]["d_cosine"] < 0.30],
            key=lambda r: r["construct"]),
    }
    (OUTD / "C11_CONCENTRATED.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v["n_188"] for k, v in counts.items()}, indent=1))
    print("flips:", flips, "| sibling constructs:", len(sib), "->", OUTD / "C11_CONCENTRATED.json")


if __name__ == "__main__":
    main()
