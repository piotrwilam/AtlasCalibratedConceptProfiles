r"""C9 (Paper 1 v4) -- Appendix C.4 "Shared neurons by category", recomputed with the audit's fixes.

Audit items 12, 13, 14, 30, 31 (NOTES §14). Same population (P1, 169), same reference (LAST),
same carrier sets (twin 1, product space, 20-cell yardstick from the carriers index; and the
one-pooled-cell sets of `pooled_sets_169.py`), same matrix (raw Jaccard), same linkage
(average on 1 - Jaccard), same cuts (2, 4, 5, 6, 8, 16, 32) and same category partitions
(`paper1._b6_categories`). What changes:

1. p = (1 + k) / (1 + n) with n = 10,000 shuffles (minimum attainable p = 1/10,001).
2. Labels with identical membership (e.g. member_kind=builtin, a_family=builtin,
   frame_class='builtin reference') are one test, not three.
3. Purity is scored two ways:
     * "code"  -- the share of the category's members in its most common cluster
                  (what `paper1._purity` computed);
     * "text"  -- the share of a cluster's members that belong to the category, for the cluster
                  that holds most of the category (ties: the purer cluster) -- what C.4 L637 says.
4. Null: the partition's label vector is shuffled over all 169 constructs. For one label this
   makes the category a uniform random n-subset, i.e. the same distribution as the old draw of
   n random constructs; the old draw is also run (10,000 draws) for comparison. A second,
   conditional null (shuffle only among the constructs the partition labels) is reported for
   multi-valued partitions as a supplement; it is outside the Holm family. A within-kind null
   (draw from the category's own member_kind only: grammar or builtin) is a second supplement,
   with its own Holm: it asks whether a category clusters beyond the grammar/builtin split.
5. Holm over the de-duplicated tests, separately for each yardstick x purity definition.
6. The old run is reproduced exactly (same seed, `paper1._purity`, 1,000 draws) to tie old->new.

Writes only to validation/paper1_v4/c9/.

    .venv/bin/python -m experiments.v4.c9_categories [--n-perm N --seed S --tag T]
"""
from __future__ import annotations

import collections
import json
import pathlib
import time

import numpy as np

from experiments.atlas import (B6_CUTS, CARRIERS, D, K, LAST, _b6_categories, _purity,
                                inventory, p1_set)
from experiments.pooled_sets_169 import holm

OUTD = D / "validation/paper1_v4/c9"
POOLED = D / "validation/paper1/pooled_sets"
N_PERM = 10_000
SEED = 20261204


def load_sets(kind):
    if kind == "cells20":
        from experiments.r1_turnover import load_index
        idx = load_index(CARRIERS, [LAST])
        return {c: np.sort(np.asarray(idx[LAST][f"twin1/{c}|product"], np.int64))
                for c in sorted(p1_set()) if f"twin1/{c}|product" in idx[LAST]}
    return {p.stem: np.asarray(np.load(p)["twin1"], np.int64) for p in sorted(POOLED.glob("*.npz"))}


def matrices(sets):
    names = sorted(sets)
    n = len(names)
    I = np.zeros((n, n), np.int64)
    for i in range(n):
        for j in range(i, n):
            I[i, j] = I[j, i] = np.intersect1d(sets[names[i]], sets[names[j]]).size
    sz = np.array([len(sets[c]) for c in names])
    J = I / (sz[:, None] + sz[None, :] - I)
    return names, I, J


def cluster(J):
    import scipy.cluster.hierarchy as H
    from scipy.spatial.distance import squareform
    Dm = 1.0 - J
    np.fill_diagonal(Dm, 0.0)
    return H.linkage(squareform(Dm, checks=False), method="average")


def reproduce_old(names, Z, cats, cuts):
    """The old pass, byte for byte: one rng(20261018) consumed in the old order."""
    import scipy.cluster.hierarchy as H
    rng = np.random.default_rng(20261018)
    out = {}
    for k in cuts:
        cl = H.fcluster(Z, t=k, criterion="maxclust")
        for name, c in cats.items():
            for lab, d in _purity([c[x] for x in names], cl, rng).items():
                out[(k, name, lab)] = d
    return out


def scores(mask, onehot, csize):
    """mask (N, n) bool -> code purity, text purity, modal-cluster index (each length N)."""
    cnt = mask.astype(np.float32) @ onehot                      # (N, n_clusters)
    nmem = mask.sum(1)
    prec = cnt / csize[None, :]
    pick = np.argmax(cnt + 0.5 * prec, axis=1)                  # most members; ties -> purer
    r = np.arange(len(pick))
    return cnt[r, pick] / nmem, prec[r, pick], pick


def analyse(kind):
    import scipy.cluster.hierarchy as H
    t0 = time.time()
    sets = load_sets(kind)
    names, I, J = matrices(sets)
    n = len(names)
    Z = cluster(J)
    catinfo = _b6_categories(names, inventory())
    cats = catinfo["categories"]
    cuts = sorted({*B6_CUTS, *(len({v for v in c.values() if v is not None})
                               for c in cats.values())} - {0, 1})
    old = reproduce_old(names, Z, cats, cuts)

    # de-duplicate labels by membership (n >= 2 only, as `_purity` skips n < 2)
    groups = collections.OrderedDict()
    for name, c in cats.items():
        vals = collections.Counter(v for v in c.values() if v is not None)
        if sum(vals.values()) < 2:
            continue
        for val in sorted(vals):
            mem = frozenset(x for x in names if c[x] == val)
            if len(mem) < 2:
                continue
            groups.setdefault(mem, []).append((name, str(val)))
    canon = {aliases[0]: {"members": mem, "aliases": aliases[1:]}
             for mem, aliases in groups.items()}

    rng = np.random.default_rng(SEED)
    rows = []
    for k in cuts:
        cl = H.fcluster(Z, t=k, criterion="maxclust")
        ids = sorted(set(cl.tolist()))
        onehot = np.zeros((n, len(ids)), np.float32)
        onehot[np.arange(n), [ids.index(x) for x in cl]] = 1
        csize = onehot.sum(0)
        for name, c in cats.items():
            labs = np.array([c[x] if c[x] is not None else "\0none" for x in names], object)
            mine = [(nm, lab) for (nm, lab) in canon if nm == name]
            if not mine:
                continue
            perm = np.argsort(rng.random((N_PERM, n)), axis=1)
            shuf = labs[perm]                                   # full-vector shuffle
            labelled = np.flatnonzero(labs != "\0none")
            nvals = len({c[x] for x in names if c[x] is not None})
            if nvals >= 2:                                      # conditional: within labelled
                cp = np.argsort(rng.random((N_PERM, len(labelled))), axis=1)
                cond = np.tile(labs, (N_PERM, 1))
                cond[:, labelled] = labs[labelled][cp]
            for (nm, lab) in mine:
                mem = canon[(nm, lab)]["members"]
                obs_mask = (labs == lab)[None, :]
                oc, ot, opk = scores(obs_mask, onehot, csize)
                nc, nt, _ = scores(shuf == lab, onehot, csize)
                # the old null, re-drawn independently: n random constructs of all 169
                draw = np.argsort(rng.random((N_PERM, n)), axis=1)[:, :len(mem)]
                om = np.zeros((N_PERM, n), bool)
                np.put_along_axis(om, draw, True, axis=1)
                dc, dt, _ = scores(om, onehot, csize)
                modal = ids[int(opk[0])]
                row = {"cut": k, "n_clusters": len(ids), "category": nm, "label": lab,
                       "aliases": [f"{a}={b}" for a, b in canon[(nm, lab)]["aliases"]],
                       "n": len(mem),
                       "modal_cluster_size": int(csize[int(opk[0])]),
                       "members_in_modal_cluster": int(round(float(oc[0]) * len(mem))),
                       "purity_code": float(oc[0]), "purity_text": float(ot[0]),
                       "p_code": (1 + int((nc >= oc[0] - 1e-12).sum())) / (1 + N_PERM),
                       "p_text": (1 + int((nt >= ot[0] - 1e-12).sum())) / (1 + N_PERM),
                       "p_code_oldnull_10k": (1 + int((dc >= oc[0] - 1e-12).sum())) / (1 + N_PERM),
                       "p_text_oldnull_10k": (1 + int((dt >= ot[0] - 1e-12).sum())) / (1 + N_PERM),
                       "null_mean_code": float(nc.mean()), "null_mean_text": float(nt.mean())}
                if nvals >= 2:
                    cc, ct, _ = scores(cond == lab, onehot, csize)
                    row["p_code_conditional"] = (1 + int((cc >= oc[0] - 1e-12).sum())) / (1 + N_PERM)
                    row["p_text_conditional"] = (1 + int((ct >= ot[0] - 1e-12).sum())) / (1 + N_PERM)
                kinds = {cats["member_kind"][x] for x in mem}
                if nm != "member_kind" and len(kinds) == 1:
                    pool = np.flatnonzero(np.array([cats["member_kind"][x] == next(iter(kinds))
                                                    for x in names]))
                    wd = pool[np.argsort(rng.random((N_PERM, len(pool))), axis=1)[:, :len(mem)]]
                    wm = np.zeros((N_PERM, n), bool)
                    np.put_along_axis(wm, wd, True, axis=1)
                    wc, wt, _ = scores(wm, onehot, csize)
                    row["within_kind"] = next(iter(kinds))
                    row["p_code_within_kind"] = (1 + int((wc >= oc[0] - 1e-12).sum())) / (1 + N_PERM)
                    row["p_text_within_kind"] = (1 + int((wt >= ot[0] - 1e-12).sum())) / (1 + N_PERM)
                o = old.get((k, nm, lab))
                if o:
                    row["old"] = {"purity": o["purity"], "p_as_computed": o["p"]}
                    row["old_aliases"] = {f"{a}={b}": {"purity": old[(k, a, b)]["purity"],
                                                       "p_as_computed": old[(k, a, b)]["p"]}
                                          for a, b in canon[(nm, lab)]["aliases"]
                                          if (k, a, b) in old}
                rows.append(row)
    m = len(rows)
    for key in ("code", "text"):
        adj = holm([r[f"p_{key}"] for r in rows])
        for r, q in zip(rows, adj):
            r[f"p_{key}_holm"] = float(q)
    wk = [r for r in rows if "within_kind" in r]
    for key in ("code", "text"):
        adj = holm([r[f"p_{key}_within_kind"] for r in wk])
        for r, q in zip(wk, adj):
            r[f"p_{key}_within_kind_holm"] = float(q)
    old_m = len(old)
    old_adj = holm([d["p"] for d in old.values()])
    old_sig = sum(q < 0.05 for q in old_adj)
    res = {
        "carrier_sets": kind, "n_constructs": n, "cuts": cuts,
        "n_tests_old": old_m, "n_tests_dedup": m,
        "duplicate_groups": [[f"{a}={b}" for a, b in al] for al in groups.values() if len(al) > 1],
        "old_n_significant_holm_as_computed": int(old_sig),
        "old_n_significant_raw_as_computed": int(sum(d["p"] < 0.05 for d in old.values())),
        "old_min_attainable_p_honest": 1 / 1001,
        "old_holm_first_threshold": 0.05 / old_m,
        "min_attainable_p": 1 / (1 + N_PERM),
        "holm_first_threshold": 0.05 / m,
        "n_significant_holm": {key: int(sum(r[f"p_{key}_holm"] < 0.05 for r in rows))
                               for key in ("code", "text")},
        "n_significant_raw": {key: int(sum(r[f"p_{key}"] < 0.05 for r in rows))
                              for key in ("code", "text")},
        "n_tests_within_kind": len(wk),
        "n_significant_holm_within_kind": {key: int(sum(r[f"p_{key}_within_kind_holm"] < 0.05
                                                        for r in wk)) for key in ("code", "text")},
        "tests": rows,
        "minutes": (time.time() - t0) / 60,
    }
    return res, names, I, J, cats, catinfo


def pairs_block(names, I, J, cats):
    n = len(names)
    mk = cats["member_kind"]
    shared = np.zeros((n, n), bool)
    for c in cats.values():
        lab = [c[x] for x in names]
        for i in range(n):
            for j in range(i + 1, n):
                if lab[i] is not None and lab[i] == lab[j]:
                    shared[i, j] = shared[j, i] = True
    allp = [(I[i, j], i, j) for i in range(n) for j in range(i + 1, n)]
    allp.sort(reverse=True)
    def rec(i, j):
        return {"a": names[i], "b": names[j], "intersection": int(I[i, j]),
                "overlap_over_K": float(I[i, j] / K), "jaccard": float(J[i, j]),
                "a_kind": mk[names[i]], "b_kind": mk[names[j]]}
    cross = [rec(i, j) for _, i, j in allp if mk[names[i]] != mk[names[j]]][:20]
    noshare = [rec(i, j) for _, i, j in allp if not shared[i, j]][:20]
    named = {}
    for a, b in [("Delete", "delattr"), ("Global", "globals"), ("Import", "ImportWarning")]:
        i, j = names.index(a), names.index(b)
        r = rec(i, j)
        r["rank_among_cross_kind"] = 1 + [x["a"] + x["b"] for x in
                                          [rec(p, q) for _, p, q in allp
                                           if mk[names[p]] != mk[names[q]]]].index(
            names[min(i, j)] + names[max(i, j)])
        named[f"{a}/{b}"] = r
    # descriptive: among the top pairs, the share that share a category label
    top = {}
    for frac in (0.001, 0.01, 0.05):
        t = allp[:max(1, int(round(frac * len(allp))))]
        top[str(frac)] = {
            "n_pairs": len(t),
            "share_same_member_kind": float(np.mean([mk[names[i]] == mk[names[j]] for _, i, j in t])),
            "share_same_builtin_kind": float(np.mean([
                cats["builtin_kind"][names[i]] is not None
                and cats["builtin_kind"][names[i]] == cats["builtin_kind"][names[j]] for _, i, j in t])),
            "share_sharing_any_tested_label": float(np.mean([shared[i, j] for _, i, j in t])),
        }
    base = {"share_same_member_kind": float(np.mean([mk[names[i]] == mk[names[j]] for _, i, j in allp])),
            "share_sharing_any_tested_label": float(np.mean([shared[i, j] for _, i, j in allp]))}
    return {"convention": "overlap_over_K = |A n B| / K with K = 7,373 (every set has K members);"
                          " jaccard = |A n B| / |A u B|; overlap_over_K = 2J / (1 + J)",
            "top_cross_kind_pairs (ast-node x builtin)": cross,
            "top_pairs_sharing_no_tested_label (the old code's list)": noshare,
            "named_pairs": named,
            "top_pairs_same_category_share": top, "all_pairs_baseline": base,
            "median_pair_overlap_over_K": float(np.median([I[i, j] / K for _, i, j in allp])),
            "median_pair_jaccard": float(np.median([J[i, j] for _, i, j in allp]))}


def main():
    global N_PERM, SEED, CARRIERS, POOLED
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default="", help="suffix for a stability run's output file")
    # C30 (9 Dec): the carrier index and the folder of one-cell sets to read. The defaults are
    # version 1's (the twelve on 720 prompts); C30 runs on `paper1_v4/carriers_v4` and
    # `paper1_v4/c30/pooled_sets_v4` (the twelve on 480), with `--tag v4carriers`.
    ap.add_argument("--carriers", default=None, help="carrier index folder (<ref>.npz)")
    ap.add_argument("--pooled", default=None, help="folder of one-cell sets (<c>.npz, twin1)")
    a = ap.parse_args()
    N_PERM, SEED = a.n_perm, a.seed
    if a.carriers:
        CARRIERS = pathlib.Path(a.carriers)
    if a.pooled:
        POOLED = pathlib.Path(a.pooled)
    OUTD.mkdir(parents=True, exist_ok=True)
    out = {"what": "C.4 shared neurons by category, recomputed (audit items 12, 13, 14, 30, 31)",
           "reference": LAST, "n_perm": N_PERM, "seed": SEED,
           "carriers": str(CARRIERS.relative_to(D)) if CARRIERS.is_relative_to(D) else str(CARRIERS),
           "pooled": str(POOLED.relative_to(D)) if POOLED.is_relative_to(D) else str(POOLED),
           "p_formula": "(1 + k) / (1 + n), k = shuffles at or above the observed purity",
           "purity_code": "share of the category's members in its most common cluster "
                          "(paper1._purity; what C.4/Table C.3 numbers are)",
           "purity_text": "share of the modal cluster's members that belong to the category "
                          "(C.4 L637 wording); modal = cluster with most of the category, ties to "
                          "the purer",
           "null": "the partition's label vector permuted over all 169 constructs (primary); "
                   "old null = n random constructs of 169, re-drawn 10,000x (comparison); "
                   "conditional = permuted among the partition's labelled constructs only "
                   "(supplement, multi-valued partitions, outside Holm)",
           "holm": "over the de-duplicated tests, separately per carrier-set kind and per purity "
                   "definition"}
    for kind in ("cells20", "pooled1"):
        res, names, I, J, cats, catinfo = analyse(kind)
        if kind == "cells20":
            res["pairs"] = pairs_block(names, I, J, cats)
            out["category_membership"] = {k: {c: v for c, v in d.items() if v is not None}
                                          for k, d in cats.items()}
        out[kind] = res
        print(f"{kind}: {res['n_tests_old']} old tests -> {res['n_tests_dedup']} dedup; "
              f"old Holm-sig {res['old_n_significant_holm_as_computed']}; new Holm-sig "
              f"{res['n_significant_holm']} ({res['minutes']:.1f} min)", flush=True)
    fn = OUTD / f"C9_CATEGORIES{('_' + a.tag) if a.tag else ''}.json"
    fn.write_text(json.dumps(out, indent=1, default=float))
    print("->", fn)


if __name__ == "__main__":
    main()
