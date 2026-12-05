"""C15 -- small confirmations for Paper 1 v4, assembled from their sources. Read-only.

Needs `c15_shared_cores.py` run first (it writes C15_shared_cores.json beside the output).

    .venv/bin/python -I experiments/v4/c15_confirm.py
"""

import gzip
import json
import os
import pathlib
import statistics as st
from profilebattery.paths import data_root

D = data_root()
PB = D / "phase_battery"
OUT = D / "validation/paper1_v4/c15"


def main():
    out = {}

    # (1) shared cores
    sc = json.loads((OUT / "C15_shared_cores.json").read_text())
    out["1_shared_cores"] = {
        "source": str(OUT / "C15_shared_cores.json"),
        "keyings": sc["keyings"],
        "difference": sc["constructs_where_keyings_differ"],
        "verdict": "112 share none / 76 share some (mean 0.41) when a core is keyed by its "
                   "nominal axes -- the paper's definition (A.2 step 1: 'a core is one option "
                   "from each list'). 111/77 arises only if self_attribute is folded into "
                   "attribute, which merges two distinct ClassDef cores of twin 1 (c4 and c7) and "
                   "makes one ClassDef core look shared. Keyed by core_id every construct "
                   "'shares' 8/8, because core_id is a per-twin index c0..c7, not an identity.",
    }

    # (2) storage
    rs = json.loads((D / "validation/paper1/RECORD_SIZE.json").read_text())
    per = rs["per_reference_GB"]
    pp_refs = [r for r, v in per.items() if v > 50]
    non_pp = [v for r, v in per.items() if r not in pp_refs]
    out["2_storage"] = {
        "source": str(D / "validation/paper1/RECORD_SIZE.json"),
        "accumulators_GB_per_reference": round(rs["accumulators_gb_per_reference"], 3),
        "full_per_reference_GB_median_all61": round(rs["median_gb_per_reference"], 2),
        "full_per_reference_GB_median_57_without_per_prompt": round(st.median(non_pp), 2),
        "full_per_reference_GB_range_57_without_per_prompt": [round(min(non_pp), 2),
                                                               round(max(non_pp), 2)],
        "per_prompt_references": {r: round(per[r], 2) for r in pp_refs},
        "total_GB_with_per_prompt": round(rs["total_GB"], 2),
        "per_prompt_GB_all": round(rs["by_kind_GB"]["per-prompt primary"], 2),
        "total_GB_without_per_prompt": round(rs["total_GB"]
                                             - rs["by_kind_GB"]["per-prompt primary"], 2),
        "accumulators_GB_total": round(rs["by_kind_GB"]["accumulators"], 2),
        "C_cells_GB_total": round(rs["by_kind_GB"]["C cells"], 2),
        "E_step5_per_prompt_GB_per_reference": {
            "neurons": round(rs["per_prompt_split_per_reference_GB"]
                             ["neurons (the per-prompt subset)"], 2),
            "residual": round(rs["per_prompt_split_per_reference_GB"]
                              ["residual stream (the rest)"], 2),
            "sum": round(rs["per_prompt_split_per_reference_GB"]["neurons (the per-prompt subset)"]
                         + rs["per_prompt_split_per_reference_GB"]["residual stream (the rest)"],
                         2)},
        "per_prompt_neurons_GB_4_refs": round(rs["per_prompt_split_GB"]
                                              ["neurons (the per-prompt subset)"], 2),
    }

    # (3) Figure A.1 prompts
    want = {("For/c3", "ecommerce", "module", 0): None, ("For/c3", "ecommerce", "module", 1): None,
            ("For/c2", "biology", "module", 0): None, ("For/c2", "biology", "module", 1): None}
    for line in gzip.open(PB / "twin1/For_A.jsonl.gz", "rt"):
        r = json.loads(line)
        k = (r["core_id"], r["domain"], r["scope"], r["draw"])
        if k in want and r["padding"] == 0:
            want[k] = {"text": r["text"], "draw_field": r["draw"], "padding": r["padding"],
                       "prompt_id": r["prompt_id"], "seed": r["seed"], "axes": r["axes"],
                       "n_tokens": r["n_tokens"]}
    out["3_figure_A1"] = {
        "source": str(PB / "twin1/For_A.jsonl.gz"),
        "note": "`draw` is 0 or 1 in the record. The figure's 'draw 1' prompt (requirement_val) "
                "is draw=1, its 'draw 2' prompt (coupon_redemption_val) is draw=0; read 1-based, "
                "the labels are swapped. The biology prompt is draw=0. All three are padding 0.",
        "prompts": {f"{k[0]} {k[2]} {k[1]} draw={k[3]}": v for k, v in want.items()},
    }

    # (5) depth
    fe = json.loads((D / "validation/paper1/FOR_EXAMPLE.json").read_text())
    out["5_depth"] = {
        "code": "experiments/atlas.py:_com (lines 430-433); same as r2_bootstrap.centre_of_mass "
                "(DEPTH_LAYERS = slice(1, 23))",
        "definition": "depth = the centre of mass over layers of the profile's per-layer L2 norm: "
                      "sum_l l*||v_l|| / sum_l ||v_l|| over layers l = 1..22 (0-indexed, so the "
                      "first and last of the 24 layers are excluded), on the standardised twin-1 "
                      "concept profile pi(A) - pi(B) at the token site",
        "For_values": {r: round(v["centre_of_mass_layers_1_22"], 2)
                       for r, v in fe["references"].items()},
    }

    # TBC extras
    gate = json.loads((D / "record_GATE_111.json").read_text())
    walls = {r: float(v["wall"].rstrip("m")) for r, v in gate["references"].items()
             if v.get("wall")}
    ps = json.loads((D / "validation/paper1/POOLED_SETS_45.json").read_text())
    per_cut = {c: sum(len(x) for x in v["categories"].values()) for c, v in ps["per_cut"].items()}
    out["TBC_support"] = {
        "compute_wall_minutes_per_reference": {
            "source": str(D / "record_GATE_111.json"),
            "n": len(walls), "median": st.median(walls.values()),
            "min": min(walls.values()), "max": max(walls.values()),
            "final_checkpoint": walls.get("pretrain_iter_0484865")},
        "purity_tests": {"source": str(D / "validation/paper1/POOLED_SETS_45.json"),
                         "n_tests": ps["multiplicity"]["n_tests"], "cuts": ps["cuts"],
                         "tests_per_cut": per_cut,
                         "categories": list(next(iter(ps["per_cut"].values()))["categories"]),
                         "significant_after_holm": ps["multiplicity"]["n_significant_after_holm"]},
    }
    out["4_bootstrap"] = {
        "code": ["profilebattery/profiles/profile.py:core_bootstrap (143-154)",
                 "experiments/p8_bootstrap.py:draw_indices + main",
                 "experiments/r2_bootstrap.py:draw_indices"],
        "sentence": "The core bootstrap does not match cores between the twins by identity: it "
                    "draws one vector of core *positions* (indices into the sorted core_ids "
                    "c0..c7) per draw and applies it to set A of both twins, so twin 1's c3 is "
                    "paired with twin 2's c3 although they are different cores in 188 of 188 "
                    "constructs; set B is resampled per twin with its own indices; and in "
                    "p8_bootstrap the draw is re-seeded per (construct, reference), so the "
                    "resampled cores are not held fixed across checkpoints either.",
        "details": [
            "profile.core_bootstrap resamples one profile's per-core means (SE only); it never "
            "sees the other twin.",
            "p8_bootstrap.draw_indices docstring: 'The A sets of the two twins share all eight "
            "cores, so index 3 names the same core in both' -- false for the phase battery (C15 "
            "item 1: 112 constructs share no core by axes; core_ids match only as labels).",
            "p8_bootstrap seed_c = SEED + abs(hash((c, ref))) % 10_000_019 -- Python's salted "
            "str hash, so the draws are not reproducible across processes unless "
            "PYTHONHASHSEED was fixed.",
            "r2_bootstrap.draw_indices draws with a fixed SEED, so the same index set is reused "
            "at every reference, but its quantities are twin-1 only (no cross-twin matching).",
            "r2_twin2 (intervals on twin ceiling and twin agreement): one index set per draw, "
            "fixed SEED, applied to both twins at every reference by position in sorted core_id "
            "order, on the stated premise 'the two twins share all eight A cores on this "
            "battery' (false). B is drawn over max(nB_twin1, nB_twin2) and wrapped with `% n` "
            "for the smaller twin, so that twin resamples max(n1,n2) items and over-weights its "
            "first cores.",
            "Across checkpoints the A cores are the same prompts at every reference, so matching "
            "by position across references IS matching by identity within a twin; B's core "
            "partition varies between references (For: 21 vs 25 token-site cores, "
            "p8_bootstrap docstring), so B indices are not identities across references.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "C15_CONFIRM.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "3_figure_A1"}, indent=1))


if __name__ == "__main__":
    main()
