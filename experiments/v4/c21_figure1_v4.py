"""C21 (Paper 1 v4): Figure 1 and Figure C.1 from the v4 carrier index.

C10 redrew the figures with the degree over the other 168 sets, but on the released carrier
index, where the twelve scope-varying constructs (and `For` itself) are on 720 prompts. Under
D14 they are on their 480 indented prompts. This redraws both figures from `carriers_v4/` (the
released index with the twelve replaced, `c18_merge.py`):

  * `For`'s carriers: `twin1/For|product` of `carriers_v4`, the indented set;
  * the image: `For`'s indented profile (twin 1, the per-scope accumulators, as
    `figure1.load_map` reads it), whose carriers must equal that set (checked);
  * degree: the number of the **other** 168 P1 sets of `carriers_v4` holding the neuron;
    within each layer the neurons are ordered by it, descending, ties by index (C10's layout);
  * the module / indented categories of Figure C.1's panel: as `figure1.load_map`.

Writes $ATLAS_DATA/validation/paper1_v4/c21/ (figures and C21_FIGURE1_V4.json).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from experiments.figure1 import load_map  # noqa: E402
from experiments.atlas import K, LAST, _carriers, p1_set  # noqa: E402
from experiments.v4.c10_degree_noself import fig1, figc1, layout, metrics  # noqa: E402
from profilebattery.paths import data_root

D = data_root()
OUT = D / "validation/paper1_v4/c21"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    M = load_map()
    order_old = M["order"].ravel()
    if M["cats"] is None or "indented" not in M["scoped"]:
        raise SystemExit(f"the per-scope profiles of For are missing: {M['missing']}")
    # back to index order
    cats_raw = np.zeros(24 * 6144, np.int8)
    cats_raw[order_old] = M["cats"].ravel()
    prof_ind = np.empty(24 * 6144)
    prof_ind[order_old] = np.asarray(M["scoped"]["indented"]).ravel()

    idx = np.load(D / "validation/paper1_v4/carriers_v4" / f"{LAST}.npz")
    p1 = sorted(p1_set())
    sets = {c: np.sort(np.asarray(idx[f"twin1/{c}|product"], np.int64))
            for c in p1 if f"twin1/{c}|product" in idx.files}
    assert len(sets) == 169, len(sets)
    car_for = sets["For"]
    same = bool(np.array_equal(np.sort(_carriers(prof_ind.reshape(24, 6144))), car_for))
    print(f"For's indented profile gives the carriers_v4 set: {same}")
    if not same:
        raise SystemExit("the indented profile does not reproduce carriers_v4's For set")

    deg = np.zeros(24 * 6144, np.int32)
    for c, s in sets.items():
        if c != "For":
            deg[s] += 1
    order = layout(deg)
    mask_raw = np.zeros(24 * 6144, bool)
    mask_raw[car_for] = True
    m = metrics(deg, order, mask_raw)

    msk_n = mask_raw[order]
    assert int(msk_n.sum()) == K
    fig1(msk_n, OUT / "FIG1_carriers_in_place_v4")
    figc1(prof_ind[order], msk_n, cats_raw[order], OUT / "FIGC1_neuron_map_v4")
    m["per_degree_value_n_neurons_n_carriers"] = {
        str(k): v for k, v in m["per_degree_value_n_neurons_n_carriers"].items()}
    (OUT / "C21_FIGURE1_V4.json").write_text(json.dumps({
        "task": "C21, Paper 1 v4: Figures 1 and C.1 from carriers_v4, degree over the other 168",
        "reference": LAST, "twin": "twin1", "K": K,
        "for_carriers": "carriers_v4 twin1/For|product (480 indented prompts, D14)",
        "for_indented_profile_reproduces_set": same,
        "degree": "number of the other 168 P1 sets of carriers_v4 holding the neuron",
        "metrics": m, "script": "experiments/v4/c21_figure1_v4.py"}, indent=1, default=float))
    b = m["by_degree_rank_96_bins"]
    print(f"top bin {b['share_in_the_top_bin']:.4f} ({b['ratio_top_bin_to_even']:.3f}x even); "
          f"lowest bin {b['share_in_the_last_bin']:.4f}; degree 0: {m['degree_zero']}; "
          f"ranks with no carrier {m['n_degree_ranks_with_no_carrier']}; inset {m['inset_300']}")
    for x in m["by_degree_value_bands"]:
        print("   ", x)


if __name__ == "__main__":
    main()
