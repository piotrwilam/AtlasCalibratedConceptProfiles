r"""C10 (Paper 1 v4): the degree of a neuron WITHOUT the construct's own set.

`paper1._degree_layout` counts, for every neuron, how many of P1's 169 twin-1 carrier sets
(product space, K = 7,373, at pretrain_iter_0484865) contain it. Read against one construct's
carriers, that count includes the construct's own set, so a `for` carrier can never have
degree 0 (audit items 15, 28, 29, notes section 14).

Here the degree is the number of OTHER constructs' carrier sets that contain the neuron:
    deg_noself(n) = deg(n) - [n in the carrier set of For]
The order within each layer is then by deg_noself descending, ties by index ascending (the
same rule as `_degree_layout`). Everything else -- the population, twin, reference, the For
profile, its carriers, the scope panels -- is taken from `figure1.load_map()` unchanged.

Writes ONLY under validation/paper1_v4/c10/. Existing scripts and data are not touched.

A preview, not the figure: the 12 scope-varying constructs (B4_CONSTRUCTS, incl. For) are to
switch to the indented-prompt profile (`concept_indented`). That switch is NOT implemented
here; the effect on the headline numbers is estimated at the end, clearly labelled.

    .venv/bin/python -m experiments.v4.c10_degree_noself
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from experiments.figure1 import load_map
from experiments.atlas import (B4_CONSTRUCTS, CARRIERS, K, LAST, _carriers, _tree, p1_set,
                                provenance)
from experiments.r1_turnover import load_index
from profilebattery.paths import data_root

OUT = data_root() / "validation/paper1_v4/c10"
BINS = 96
INSET_COLS = 300
CAT_COLOURS = ["0.72", "#1b7837", "#762a83", "#b35806"]
CAT_LABELS = ["neither", "module scope only", "indented scope only", "both"]
BANDS = ((0, 0, "0"), (1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 24, "10-24"),
         (25, 49, "25-49"), (50, 169, "50+"))


def layout(deg: np.ndarray) -> np.ndarray:
    order = np.empty((24, 6144), np.int64)
    for L in range(24):
        row = deg[L * 6144:(L + 1) * 6144]
        order[L] = L * 6144 + np.lexsort((np.arange(6144), -row))
    return order


def metrics(deg: np.ndarray, order: np.ndarray, mask_raw: np.ndarray) -> dict:
    """Every number the paper reads off Figure 1 / C.1, for one degree and its layout."""
    msk = mask_raw[order]                                   # (24, 6144) layout order
    even = K / msk.size
    edges = np.linspace(0, 6144, BINS + 1).astype(int)
    dens = np.array([msk[:, edges[i]:edges[i + 1]].mean() for i in range(BINS)])
    dv, mv = deg[order].ravel(), msk.ravel()
    bands = []
    for lo, hi, lab in BANDS:
        sel = (dv >= lo) & (dv <= hi)
        if sel.any():
            s = float(mv[sel].mean())
            bands.append({"degree": lab, "n_neurons": int(sel.sum()),
                          "n_carriers": int(mv[sel].sum()), "share": s,
                          "ratio_to_even": s / even})
    # per degree VALUE (not rank): the full curve, to state "concentrates"/"thins out" exactly
    vals = np.unique(dv)
    per_val = {int(v): [int(((dv == v)).sum()), int(mv[dv == v].sum())] for v in vals}
    head = msk[:, :INSET_COLS]
    col_has = msk.sum(axis=0) > 0
    return {
        "even_spread_share": even,
        "by_degree_rank_96_bins": {
            "share_in_the_top_bin": float(dens[0]), "ratio_top_bin_to_even": float(dens[0] / even),
            "max_share": float(dens.max()), "argmax_bin": int(dens.argmax()),
            "ratio_max_bin_to_even": float(dens.max() / even),
            "min_share": float(dens.min()), "share_in_the_last_bin": float(dens[-1]),
            "ratio_last_bin_to_even": float(dens[-1] / even),
            "n_bins_with_no_carrier": int((dens == 0).sum()),
            "shares": dens.tolist()},
        "by_degree_value_bands": bands,
        "bands_monotone_increasing": all(bands[i]["share"] <= bands[i + 1]["share"]
                                         for i in range(len(bands) - 1)),
        "degree_zero": {"n_neurons": int((dv == 0).sum()), "n_carriers": int(mv[dv == 0].sum()),
                        "share_of_for_carriers": float(mv[dv == 0].sum() / K),
                        "share": float(mv[dv == 0].mean()) if (dv == 0).any() else None,
                        "ratio_to_even": (float(mv[dv == 0].mean() / even)
                                          if (dv == 0).any() else None)},
        "per_degree_value_n_neurons_n_carriers": per_val,
        "n_degree_ranks_with_no_carrier": int((~col_has).sum()),
        "n_degree_ranks": 6144,
        "highest_rank_with_a_carrier": int(np.nonzero(col_has)[0].max()),
        "lowest_rank_with_no_carrier": (int(np.nonzero(~col_has)[0].min())
                                        if (~col_has).any() else None),
        "n_rightmost_ranks_with_no_carrier": int(6144 - 1 - np.nonzero(col_has)[0].max()),
        "inset_300": {"n_neurons": int(head.size), "n_carriers": int(head.sum()),
                      "share": float(head.mean()), "ratio_to_even": float(head.mean() / even),
                      "share_of_all_carriers": float(head.sum() / K)},
        "degree_summary": {"max": int(deg.max()), "mean": float(deg.mean()),
                           "share_zero": float((deg == 0).mean()),
                           "max_over_for_carriers": int(deg[mask_raw.ravel()].max()),
                           "min_over_for_carriers": int(deg[mask_raw.ravel()].min()),
                           "median_over_for_carriers": float(np.median(deg[mask_raw.ravel()])),
                           "median_over_all": float(np.median(deg))},
        "by_layer_counts": msk.sum(axis=1).astype(int).tolist(),
    }


def fig1(msk: np.ndarray, path_stub: pathlib.Path) -> None:
    """Figure 1, as `figure1_small.py` draws it, on the given layout."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_layers, width = msk.shape
    even = K / msk.size
    edges = np.linspace(0, width, BINS + 1).astype(int)
    dens = np.array([msk[:, edges[i]:edges[i + 1]].mean() for i in range(BINS)])
    xs = (edges[:-1] + edges[1:]) / 2
    per_layer = msk.mean(axis=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 1.8),
                               gridspec_kw={"wspace": 0.30, "left": 0.095, "right": 0.985,
                                            "top": 0.99, "bottom": 0.30})
    a.fill_between(xs, 0, dens * 100, step="mid", color="#444444", linewidth=0)
    a.axhline(even * 100, color="#b35806", lw=0.9, ls="--")
    a.set_ylim(0, max(dens.max(), even) * 100 * 1.25)
    a.set_xlim(0, width)
    a.set_xlabel("neuron within a layer, by degree in the other 168 sets (most shared at the left)",
                 fontsize=7.0)
    a.set_ylabel("carriers\n(% of neurons)", fontsize=7.8)
    a.tick_params(labelsize=6.6)
    a.text(0.985, 0.90, "(a)", transform=a.transAxes, ha="right", va="top",
           fontsize=9, fontweight="bold")
    a.text(0.985, 0.62, "even spread", transform=a.transAxes, ha="right", va="top",
           fontsize=6.5, color="#b35806")
    b.bar(np.arange(n_layers), per_layer * 100, color="#1b4f72", width=0.82, linewidth=0)
    b.axhline(even * 100, color="#b35806", lw=0.9, ls="--")
    b.set_xlim(-0.7, n_layers - 0.3)
    b.set_ylim(0, max(per_layer.max(), even) * 100 * 1.25)
    b.set_xticks([0, 5, 10, 15, 20, 23])
    b.set_xlabel("layer", fontsize=7.8)
    b.set_ylabel("carriers\n(% of neurons)", fontsize=7.8)
    b.tick_params(labelsize=6.6)
    b.text(0.985, 0.90, "(b)", transform=b.transAxes, ha="right", va="top",
           fontsize=9, fontweight="bold")
    for ext in ("png", "svg"):
        fig.savefig(f"{path_stub}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def figc1(img: np.ndarray, msk: np.ndarray, cats: np.ndarray, path_stub: pathlib.Path) -> None:
    """Figure C.1, as `figure_c1.py` draws it, on the given layout (labels say 'other sets')."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch, Rectangle
    n_layers, width = msk.shape
    lim = float(np.quantile(np.abs(img[msk]), 0.99))
    shown = np.ma.masked_array(img, mask=~msk)
    cmap_b = ListedColormap(CAT_COLOURS)
    fig = plt.figure(figsize=(11.2, 7.6))
    gs = GridSpec(4, 1, height_ratios=[3.0, 1.15, 3.0, 1.15], hspace=0.40, figure=fig,
                  left=0.055, right=0.90, top=0.965, bottom=0.095)
    a0, i0, a1, i1 = (fig.add_subplot(gs[r]) for r in range(4))

    def draw_a(ax):
        ax.set_facecolor(CAT_COLOURS[0])
        return ax.imshow(shown, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                         interpolation="nearest")

    def draw_b(ax):
        ax.set_facecolor(CAT_COLOURS[0])
        return ax.imshow(cats, aspect="auto", cmap=cmap_b, vmin=0, vmax=3,
                         interpolation="nearest")

    def style_map(ax, letter):
        ax.set_ylabel("layer", fontsize=9)
        ax.set_yticks([0, 5, 10, 15, 20, 23])
        ax.tick_params(labelsize=8)
        ax.text(-0.048, 1.03, letter, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=12, fontweight="bold")
        ax.add_patch(Rectangle((-0.5, -0.5), INSET_COLS, n_layers, fill=False,
                               edgecolor="#111111", linewidth=1.3, zorder=5))

    def style_inset(ax):
        ax.set_xlim(-0.5, INSET_COLS - 0.5)
        ax.set_ylim(n_layers - 0.5, -0.5)
        ax.set_xticks([0, 100, 200, 300])
        ax.set_yticks([0, 11, 23])
        ax.tick_params(labelsize=7, length=2)
        ax.set_ylabel("layer", fontsize=7.5)
        for sp in ax.spines.values():
            sp.set_linewidth(1.3)
            sp.set_edgecolor("#111111")
        ax.set_title(f"the {INSET_COLS} highest-degree neurons of each layer (the outlined "
                     f"strip above), enlarged", fontsize=8, pad=3)

    im = draw_a(a0)
    style_map(a0, "(a)")
    draw_a(i0)
    style_inset(i0)
    draw_b(a1)
    style_map(a1, "(b)")
    draw_b(i1)
    style_inset(i1)
    for ax in (a0, i0, a1):
        ax.set_xticklabels([])
    a0.set_xlim(a1.get_xlim())
    i1.set_xlabel("neuron within layer, ordered by degree (the 300 most shared)", fontsize=8)
    a1.set_xlabel("neuron within layer, ordered by degree: how many of the other 168 carrier "
                  "sets of P1 hold it (high degree at the left)", fontsize=9)
    cax = fig.add_axes([0.915, gs[0].get_position(fig).y0, 0.012,
                        gs[0].get_position(fig).height])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("profile entry\n(units of sigma0)", fontsize=7.5, pad=6)
    cb.ax.tick_params(labelsize=7)
    i1.legend(handles=[Patch(color=CAT_COLOURS[i], label=CAT_LABELS[i]) for i in (1, 2, 3, 0)],
              loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=4, fontsize=9,
              frameon=False)
    for ext in ("png", "svg"):
        fig.savefig(f"{path_stub}.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    M = load_map()
    deg_old, order_old = M["deg"], M["order"]

    # the same sets load_map used, to subtract For's own membership
    p1 = sorted(p1_set())
    idx = load_index(CARRIERS, [LAST])[LAST]
    sets = {c: np.sort(np.asarray(idx[f"twin1/{c}|product"], np.int64))
            for c in p1 if f"twin1/{c}|product" in idx}
    assert len(sets) == 169, len(sets)
    chk = np.zeros(24 * 6144, np.int32)
    for c in sets:
        chk[sets[c]] += 1
    assert np.array_equal(chk, deg_old), "degree does not reproduce _degree_layout"

    # back to index order: layout arrays -> raw arrays
    o = order_old.ravel()
    prof_raw = np.empty(24 * 6144)
    prof_raw[o] = M["img"].ravel()
    mask_raw = np.zeros(24 * 6144, bool)
    mask_raw[o] = M["msk"].ravel()
    cats_raw = np.zeros(24 * 6144, np.int8)
    cats_raw[o] = M["cats"].ravel()
    stored_for = sets["For"]
    car_prof = np.nonzero(mask_raw)[0]
    same = bool(np.array_equal(car_prof, stored_for))
    print(f"For carriers from the profile == stored twin1/For|product set: {same} "
          f"(common {np.intersect1d(car_prof, stored_for).size} of {K})")

    in_for = np.zeros(24 * 6144, np.int32)
    in_for[stored_for] = 1
    deg_new = deg_old - in_for                       # the other 168 sets
    order_new = layout(deg_new)

    old = metrics(deg_old, order_old, mask_raw)
    new = metrics(deg_new, order_new, mask_raw)
    # sanity: the old numbers in FIG1_carriers_in_place.json / FIGC1_neuron_map.json
    f1 = json.loads((OUT.parent.parent / "paper1/FIG1_carriers_in_place.json").read_text())
    assert abs(old["by_degree_rank_96_bins"]["ratio_top_bin_to_even"]
               - f1["by_degree"]["ratio_top_bin_to_even"]) < 1e-9
    assert old["n_degree_ranks_with_no_carrier"] == \
        f1["by_degree_value"]["n_degree_ranks_with_no_carrier"]

    np.savez_compressed(OUT / "LAYOUT_neurons_noself_For.npz", order=order_new, degree=deg_new,
                        note=np.array(["degree = number of the OTHER 168 P1 twin-1 product "
                                       "carrier sets at " + LAST + " holding the neuron (For's "
                                       "own set excluded); within each layer ordered by it "
                                       "descending, ties by index ascending"]))

    img_n = prof_raw[order_new]
    msk_n = mask_raw[order_new]
    cats_n = cats_raw[order_new]
    assert int(msk_n.sum()) == K
    fig1(msk_n, OUT / "FIG1_carriers_in_place_noself")
    figc1(img_n, msk_n, cats_n, OUT / "FIGC1_neuron_map_noself")
    # module/indented in panel (b) on the new layout
    head_b = cats_n[:, :INSET_COLS]

    # ---- preview (NOT the switch): the 12 scope-varying constructs on concept_indented -----
    preview = {"what": "the 12 scope-varying constructs (B4_CONSTRUCTS) replaced by the carrier "
                       "sets of their `concept_indented` profile (twin1, " + LAST + "); "
                       "preview only, the switch itself is not implemented here"}
    try:
        sets_ind = dict(sets)
        swapped, failed = [], {}
        for c in B4_CONSTRUCTS:
            v = _tree(LAST, "twin1", c, ("concept_indented",)).get("concept_indented")
            if v is None:
                failed[c] = "no concept_indented"
                continue
            sets_ind[c] = _carriers(np.asarray(v, np.float64))
            swapped.append(c)
        for_ind = sets_ind["For"]
        mask_ind = np.zeros(24 * 6144, bool)
        mask_ind[for_ind] = True
        deg_ind = np.zeros(24 * 6144, np.int32)
        for c in sets_ind:
            if c != "For":
                deg_ind[sets_ind[c]] += 1
        m_ind = metrics(deg_ind, layout(deg_ind), mask_ind)
        # and For alone switched, others as now
        m_for_only = metrics(deg_new, order_new, mask_ind)
        ov = np.intersect1d(for_ind, stored_for).size / K
        preview.update({
            "swapped": swapped, "failed": failed,
            "for_indented_vs_current_for_overlap_share_of_K": ov,
            "all_12_switched": {k: m_ind[k] for k in (
                "by_degree_rank_96_bins", "degree_zero", "n_degree_ranks_with_no_carrier",
                "inset_300", "by_degree_value_bands", "bands_monotone_increasing")},
            "only_For_switched": {k: m_for_only[k] for k in (
                "by_degree_rank_96_bins", "degree_zero", "n_degree_ranks_with_no_carrier",
                "inset_300")}})
        for d in (preview["all_12_switched"], preview["only_For_switched"]):
            d["by_degree_rank_96_bins"] = {k: v for k, v in d["by_degree_rank_96_bins"].items()
                                           if k != "shares"}
    except Exception as exc:                                     # noqa: BLE001
        preview["error"] = f"{type(exc).__name__}: {exc}"

    for d in (old, new):
        d["per_degree_value_n_neurons_n_carriers"] = {
            str(k): v for k, v in d["per_degree_value_n_neurons_n_carriers"].items()}
    out = {
        "task": "C10, Paper 1 v4: neuron degree without the self-count",
        "reference": LAST, "twin": "twin1", "space": "product", "K": K,
        "population": "P1, 169 constructs (SPLIT.json p1), twin-1 product carrier sets",
        "construct": "For",
        "definition_old": "degree = number of the 169 P1 carrier sets holding the neuron "
                          "(For's own set included) -- paper1._degree_layout",
        "definition_new": "degree = number of the other 168 P1 carrier sets holding the "
                          "neuron (For's own set excluded); layout re-sorted by it",
        "for_carriers_from_profile_equal_stored_set": same,
        "old": old, "new": new,
        "panel_b_inset_300_new": {c: int((head_b == i).sum()) for i, c in enumerate(CAT_LABELS)},
        "preview_concept_indented": preview,
        "files": [str(OUT / f"{s}.{e}") for s in ("FIG1_carriers_in_place_noself",
                                                    "FIGC1_neuron_map_noself")
                  for e in ("png", "svg")],
        "script": "experiments/v4/c10_degree_noself.py",
        "provenance": provenance([f"profiles/{LAST}/twin1/For.npz",
                                  f"validation/carriers/{LAST}",
                                  f"record/{LAST}/twin1__For_{{A,B}}_acc.npz"], reference=LAST)}
    (OUT / "C10_DEGREE_NOSELF.json").write_text(json.dumps(out, indent=1, default=float))
    for lab, d in (("old", old), ("new", new)):
        b = d["by_degree_rank_96_bins"]
        print(f"{lab}: top bin {b['share_in_the_top_bin']:.4f} ({b['ratio_top_bin_to_even']:.3f}x), "
              f"max bin {b['ratio_max_bin_to_even']:.3f}x @ {b['argmax_bin']}, last bin "
              f"{b['share_in_the_last_bin']:.4f}; deg0 {d['degree_zero']}; ranks with none "
              f"{d['n_degree_ranks_with_no_carrier']}; inset {d['inset_300']}")
        for x in d["by_degree_value_bands"]:
            print("   ", x)
    print(json.dumps(preview, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
