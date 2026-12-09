"""R4 (Paper 1 v4): the per-construct values behind Appendix B and the twin ceilings, from the
version-4 outputs, so that each released number has the script that writes it.

Inputs (all local, written by the v4 scripts named in each column's source):
  c5/per_construct.jsonl   checks 1, 5, 8, C13 and the twin unit  (c5_checks_on_profile.py)
  c7/per_construct.jsonl   check 4, all layers                    (c7_check4.py)
  c6/per_construct.jsonl   checks 2 and 3                         (c6_checks_per_prompt.py)
  c24/nulls.jsonl          checks 7a and 7b, 100 draws            (c24_nulls_reweight.py)
  paper1/GATE_SHARES.json  the read-site gate (unchanged in v4)   (licence_tables.py)
  carriers_v4/<ref>.npz    the v4 carrier index, 61 references    (c18_indented.py, c18_merge.py)
The twelve constructs of D14 take their indented form wherever a row has one.

Writes $ATLAS_DATA/validation/paper1_v4/release/:
  CHECKS_ALL_CONSTRUCTS_v4.csv    188 rows: the gate and checks 1, 4, 5, 8 (+ C13, twin unit, ceiling)
  CHECKS_PER_PROMPT_v4.csv        the constructs with per-prompt arrays: checks 2, 3, 7a, 7b
The names carry no table number: both feed Table B.1 and B.2's list, and the tables of Appendix B
were renumbered in draft 0.80 (until 7 Dec these files were TABLE_B1_v4.csv and TABLE_B2_v4.csv).
  TWIN_CEILINGS_v4.json           every construct at all 61 references, from carriers_v4
  R4_CONTROLS.json                the medians against the paper's printed values
"""
from __future__ import annotations

import csv
import json
import os
import pathlib

import numpy as np

from profilebattery.paths import data_root

D = data_root() / "validation"
V4 = D / "paper1_v4"
OUT = V4 / "release"
K = 7373
FINAL = "pretrain_iter_0484865"


def base(c: str) -> str:
    return c[:-len("__builtin")] if c.endswith("__builtin") else c


def jl(p):
    return {base(json.loads(l)["construct"]): json.loads(l) for l in open(p)}


def form(r):
    return ("indented", r["indented"]) if "indented" in r else ("pooled", r["pooled"])


def ceilings():
    out, per_ref = {}, {}
    for f in sorted((V4 / "carriers_v4").glob("*.npz")):
        with np.load(f) as z:
            names = sorted({k.split("/", 1)[1].split("|")[0] for k in z.files if k.startswith("twin1/")})
            row = {}
            for c in names:
                a, b = z.get(f"twin1/{c}|product"), z.get(f"twin2/{c}|product")
                if a is not None and b is not None:
                    row[base(c)] = int(np.intersect1d(a, b).size) / K
        out[f.stem] = row
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads((D / "battery/SPLIT.json").read_text())
    p1 = set(split["p1"])
    gate = json.loads((D / "paper1/GATE_SHARES.json").read_text())["per_construct"]
    c5, c7, c6 = jl(V4 / "c5/per_construct.jsonl"), jl(V4 / "c7/per_construct.jsonl"), jl(V4 / "c6/per_construct.jsonl")
    # `tuple` has no per-prompt arrays (A.5: stored under another name and not found); its row is an error
    c6 = {c: r for c, r in c6.items() if "error" not in r}
    nulls = {base(json.loads(l)["construct"]): json.loads(l) for l in open(V4 / "c24/nulls.jsonl")}
    ceil = ceilings()
    (OUT / "TWIN_CEILINGS_v4.json").write_text(json.dumps({
        "what": "twin ceiling (|twin1 ∩ twin2| / 7,373) of every construct at every reference, from "
                "the v4 carrier index (the twelve of D14 on their 480 indented prompts)",
        "per_reference": ceil, "script": "experiments/v4/r4_tables_v4.py"}, indent=1))

    b1 = []
    for c in sorted(c5):
        f5, x = form(c5[c])
        f7 = c7[c].get("indented", c7[c]["pooled"])
        cal = x["5 calibration"]
        b1.append({
            "construct": c, "read": c in p1, "prompts": "indented 480" if f5 == "indented" else "all 720",
            "gate_min_share": (gate.get(c) or gate[c + "__builtin"])["min"],
            "check1_median_cosine": x["1 twins"]["median_cosine"],
            "check4_twin_units": f7["twin_units_flat"],
            "check5_inflation": cal["core_se_inflation"],
            "check5_coverage_1.96": cal["prompt_se_coverage"],
            "check5_bootstrap_inflation": cal["bootstrap_inflation"],
            "check5_bootstrap_coverage": cal["bootstrap_coverage"],
            "check8_worst_twin_units": x["8 eps"]["worst_twin_units_flat"],
            "c13_B_cells_reweighted_twin_units": x["13 B reweighted"]["twin_units_flat"],
            "c13_B_cells_reweighted_overlap": x["13 B reweighted"]["carrier_overlap"],
            "twin_unit": x["twin_unit"]["flat"],
            "cores_a": x["cores_a"], "cores_b": x["cores_b"],
            "twin_ceiling_final": ceil[FINAL].get(c)})
    with open(OUT / "CHECKS_ALL_CONSTRUCTS_v4.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(b1[0]))
        w.writeheader()
        w.writerows(b1)

    b2 = []
    for c in sorted(set(c6) | set(nulls)):
        r6 = c6.get(c)
        x6 = (r6.get("indented") or r6["pooled"]) if r6 else None
        n = nulls.get(c)
        b2.append({
            "construct": c, "prompts": (n or {}).get("prompts", ""),
            "check2_n_for_0.99_vs_full": x6["2 prompts"]["n_for_0.99_vs_full"] if x6 else None,
            "check2_n_for_0.99_vs_heldout": x6["2 prompts"]["n_for_0.99_vs_heldout"] if x6 else None,
            "check3_index_median": x6["3 length"]["index_median"] if x6 else None,
            "check3_flagged_share": x6["3 length"]["flagged_share"] if x6 else None,
            "check7a_ratio_layer12": n["7a"]["ratio_layer12"] if n else None,
            "check7a_min_over_layers": n["7a"]["ratio_min_over_layers"] if n else None,
            "check7a_layer_of_min": n["7a"]["layer_of_min_ratio"] if n else None,
            "check7b_ratio_layer12": n["7b"]["ratio_layer12"] if n else None,
            "check7b_min_over_layers": n["7b"]["ratio_min_over_layers"] if n else None,
            "check7b_layer_of_min": n["7b"]["layer_of_min_ratio"] if n else None,
            "in_nulls": n is not None})
    with open(OUT / "CHECKS_PER_PROMPT_v4.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(b2[0]))
        w.writeheader()
        w.writerows(b2)

    def med(rows, k, only=None):
        v = [r[k] for r in rows if r[k] is not None and (only is None or only(r))]
        return float(np.median(v)) if v else None
    readp = lambda r: r["read"]                                    # noqa: E731
    innull = lambda r: r["in_nulls"]                               # noqa: E731
    ctl = {
        "all constructs n": len(b1), "all constructs read": sum(r["read"] for r in b1),
        "check1 median 188 (paper 0.973)": med(b1, "check1_median_cosine"),
        "check1 median 169 (paper 0.974)": med(b1, "check1_median_cosine", readp),
        "check4 median 188 (paper 0.58)": med(b1, "check4_twin_units"),
        "check4 median 169 (paper 0.58)": med(b1, "check4_twin_units", readp),
        "check4 above 1, of 169 (paper 5)": sum(r["check4_twin_units"] > 1 for r in b1 if r["read"]),
        "check5 median 188 (paper 0.55)": med(b1, "check5_inflation"),
        "check5 median 169 (paper 0.52)": med(b1, "check5_inflation", readp),
        "check8 median 188 (paper 0.0031)": med(b1, "check8_worst_twin_units"),
        "twin unit median 169 (paper 0.23)": med(b1, "twin_unit", readp),
        "twin ceiling final median 169 (paper 0.850)": med(b1, "twin_ceiling_final", readp),
        "per-prompt rows": len(b2), "per-prompt rows in nulls (paper 31)": sum(r["in_nulls"] for r in b2),
        "check2 median vs full (paper 120)": med(b2, "check2_n_for_0.99_vs_full", innull),
        "check2 not reaching 0.99 held out at 176 (paper 11 of 31)":
            sum(r["check2_n_for_0.99_vs_heldout"] is None for r in b2 if r["in_nulls"]),
        "check3 index median (paper 0.50)": med(b2, "check3_index_median", innull),
        "check3 share median (paper 0.0008)": med(b2, "check3_flagged_share", innull),
        "check7a median layer 12 (paper 10.3)": med(b2, "check7a_ratio_layer12", innull),
        "check7b median layer 12 (paper 8.3)": med(b2, "check7b_ratio_layer12", innull),
        "C18 medians reproduced": {
            r: {"p1": float(np.median([v for c, v in ceil[r].items() if c in p1]))}
            for r in ("untrained", "pretrain_iter_0001000", FINAL)}}
    (OUT / "R4_CONTROLS.json").write_text(json.dumps(ctl, indent=1))
    for k, v in ctl.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
