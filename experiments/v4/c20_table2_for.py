"""C20 (Paper 1 v4, decision D18): the core curve (Table 2 of draft 0.21; its by-kind form is
Table B.3, written by `c20b_table_b3_by_kind.py` from this output) and `for` at four references
(Table C.4, in Appendix C.2), with the twelve on indented prompts.

D14 moved the twelve scope-varying constructs of P1 to their 480 indented prompts. Two readings
still used 720:

  Table 2   the twin overlap from k cores (`experiments/core_curve.py`, `CORE_CURVE.json`). For
            the twelve, the k-core profiles are rebuilt from the per-scope accumulators of both
            twins at the final reference (`scoped`, indented scopes, set A and set B alike), with
            core_curve's own cut, subsets and seed; the other 157 keep their stored rows. The
            k = 8 overlap must equal the v4 twin ceiling (`carriers_v4/`), or the script stops.
  Table C.2 `for` at the four references of `paper1.b3` (untrained, 4.19 B, 83.9 B, the end),
            with b3's definitions (raw norm of A_raw - B_raw of twin 1, over all layers;
            standardised norm; sparsity; twin cosine; plug-in twin ceiling; depth = centre of
            mass of the per-layer norms over layers 1-22), on the indented prompts. The pooled
            form is recomputed beside it from the same accumulators, as a control on b3.

Inputs: the record's accumulators (fetched by `c5_checks_on_profile.fetch`). Nothing uploaded.
Output: $ATLAS_DATA/validation/paper1_v4/c20/{TABLE2_v4.json, TABLE_C2_v4.json}

    python experiments/v4/c20_table2_for.py
"""
from __future__ import annotations

import itertools
import json
import os
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from experiments.core_curve import K, KS, N_PAIRS, SEED, subsets, top  # noqa: E402
from experiments.atlas import _carriers, _com, _sparsity  # noqa: E402
from experiments.v4.c5_checks_on_profile import TWELVE, fetch as fetch_final  # noqa: E402
from profilebattery.profiles.profile import from_accumulators  # noqa: E402
from profilebattery.profiles.scoped import INDENTED, scoped  # noqa: E402
from profilebattery.profiles.yardstick import Yardstick  # noqa: E402
from profilebattery.paths import data_root, dataset_repo

D = data_root()
OUT = D / "validation/paper1_v4/c20"
FINAL = "pretrain_iter_0484865"
REFS4 = ("untrained", "pretrain_iter_0001000", "pretrain_iter_0020000", FINAL)
#: where fetched record files are kept while in use; deleted after use
TMP = pathlib.Path(os.environ.get("PB_SCRATCH", tempfile.gettempdir())) / "c5dl"


def fetch(ref, name):
    if ref == FINAL:
        return fetch_final(name)
    from huggingface_hub import hf_hub_download
    return pathlib.Path(hf_hub_download(dataset_repo(), f"record/{ref}/{name}",
                                        repo_type="dataset", local_dir=str(TMP)))


def build(acc, ys, c, kind, indented):
    return scoped(acc, ys, c, kind, INDENTED) if indented else from_accumulators(acc, ys, c, kind, stream="h")


def table2_row(c, ys, ceiling):
    prof = {}
    for t in ("twin1", "twin2"):
        a = build(np.load(fetch(FINAL, f"{t}__{c}_A_acc.npz")), ys[t], c, "A", True)
        b = build(np.load(fetch(FINAL, f"{t}__{c}_B_acc.npz")), ys[t], c, "B", True)
        prof[t] = (np.stack([a.core_means[k] for k in sorted(a.core_means)]).astype(np.float64),
                   b.mean.astype(np.float64))
    (a1, b1), (a2, b2) = prof["twin1"], prof["twin2"]
    n1, n2 = a1.shape[0], a2.shape[0]
    rng = np.random.default_rng([SEED] + [ord(ch) for ch in c])     # core_curve's seed rule
    row = {"construct": c, "prompts": "indented 480", "n_cores_twin1": n1, "n_cores_twin2": n2,
           "twin_ceiling": ceiling}
    for k in KS:
        if k >= max(n1, n2) or k == 8:
            ov = [float((top(a1.mean(0) - b1) & top(a2.mean(0) - b2)).sum() / K)]
            row["all_cores"] = ov[0]
        else:
            s1, s2 = subsets(n1, k, rng), subsets(n2, k, rng)
            m1 = {s: top(a1[list(s)].mean(0) - b1) for s in set(s1)}
            m2 = {s: top(a2[list(s)].mean(0) - b2) for s in set(s2)}
            pairs = list(itertools.product(s1, s2)) if k == 1 else list(zip(s1, s2))
            ov = [float((m1[x] & m2[y]).sum() / K) for x, y in pairs]
        row[f"k{k}_mean"] = float(np.mean(ov))
        row[f"k{k}_n_pairs"] = len(ov)
        row[f"k{k}_ratio"] = float(np.mean(ov) / ceiling)
    return row


def table_c2(ref, indented):
    ys = {t: Yardstick.from_npz(fetch(ref, f"{t}__C_cells.npz")) for t in ("twin1", "twin2")}
    p = {}
    for t in ("twin1", "twin2"):
        a = build(np.load(fetch(ref, f"{t}__For_A_acc.npz")), ys[t], "For", "A", indented)
        b = build(np.load(fetch(ref, f"{t}__For_B_acc.npz")), ys[t], "For", "B", indented)
        p[t] = (a.mean - b.mean, a.raw_mean - b.raw_mean)
    std, raw = p["twin1"]
    std2 = p["twin2"][0]
    x, y = std.ravel(), std2.ravel()
    return {"norm_raw": float(np.linalg.norm(raw)), "norm_standardised": float(np.linalg.norm(std)),
            "sparsity_standardised": _sparsity(std), "sparsity_raw": _sparsity(raw),
            "twin_agreement_cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
            "twin_ceiling_plug_in": float(np.intersect1d(_carriers(std), _carriers(std2)).size / K),
            "centre_of_mass_layers_1_22": _com(std)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Table 2
    car = np.load(D / "validation/paper1_v4/carriers_v4" / f"{FINAL}.npz")
    ceil = {c: float(np.intersect1d(car[f"twin1/{c}|product"], car[f"twin2/{c}|product"]).size / K)
            for c in TWELVE}
    ys = {t: Yardstick.from_npz(fetch(FINAL, f"{t}__C_cells.npz")) for t in ("twin1", "twin2")}
    new = {}
    for c in sorted(TWELVE):
        new[c] = table2_row(c, ys, ceil[c])
        print(f"  {c:12} k1 {new[c]['k1_mean']:.3f}  k8 {new[c]['all_cores']:.4f}  ceiling {ceil[c]:.4f}",
              flush=True)
    bad = [c for c, r in new.items() if abs(r["all_cores"] - r["twin_ceiling"]) > 1e-9]
    if bad:
        raise SystemExit(f"k = 8 does not reproduce the v4 ceiling for {bad}")
    old_dir = D / "validation/paper1/core_curve/per_construct"
    rows = {p.stem: json.loads(p.read_text()) for p in old_dir.glob("*.json")}
    old_rows = dict(rows)
    rows.update(new)

    def q(rs, key):
        v = np.array([r[key] for r in rs.values()])
        return {"median": float(np.median(v)), "q1": float(np.quantile(v, .25)),
                "q3": float(np.quantile(v, .75))}
    t2 = {"what": "Table 2 (core curve) with the twelve scope-varying constructs on their indented "
                  "prompts (D14); the other 157 rows are core_curve.py's stored rows",
          "reference": FINAL, "n_constructs": len(rows), "K": K, "seed": SEED, "n_pairs": N_PAIRS,
          "v4": {"overlap": {f"k{k}": q(rows, f"k{k}_mean") for k in KS},
                 "ratio_to_twin_ceiling": {f"k{k}": q(rows, f"k{k}_ratio") for k in KS}},
          "released": {"overlap": {f"k{k}": q(old_rows, f"k{k}_mean") for k in KS},
                       "ratio_to_twin_ceiling": {f"k{k}": q(old_rows, f"k{k}_ratio") for k in KS}},
          "twelve": {c: {"old": {k: old_rows[c][k] for k in old_rows[c] if k.endswith("_mean")
                                 or k.endswith("_ratio") or k in ("all_cores", "twin_ceiling")},
                         "new": new[c]} for c in sorted(TWELVE)},
          "script": "experiments/v4/c20_table2_for.py"}
    (OUT / "TABLE2_v4.json").write_text(json.dumps(t2, indent=1))
    print(json.dumps({"v4": t2["v4"]["overlap"], "released": t2["released"]["overlap"]}, indent=0))

    # Table C.2
    released = json.loads((D / "validation/paper1/FOR_EXAMPLE.json").read_text())["references"]
    c2 = {}
    for ref in REFS4:
        c2[ref] = {"indented": table_c2(ref, True), "pooled_recomputed": table_c2(ref, False),
                   "released_pooled": {k: v for k, v in released[ref].items()
                                       if not isinstance(v, (list, dict))}}
        e = c2[ref]
        print(f"  {ref:24} raw {e['released_pooled']['norm_raw']:.1f} -> pooled "
              f"{e['pooled_recomputed']['norm_raw']:.1f}, indented {e['indented']['norm_raw']:.1f}; "
              f"std {e['indented']['norm_standardised']:.1f}  ceiling "
              f"{e['indented']['twin_ceiling_plug_in']:.3f}", flush=True)
    first, last = c2["pretrain_iter_0001000"]["indented"], c2[FINAL]["indented"]
    (OUT / "TABLE_C2_v4.json").write_text(json.dumps({
        "what": "Table C.2, `for` at four references, paper1.b3's definitions, on the 480 indented "
                "prompts (D14); the pooled form recomputed from the accumulators beside the released",
        "references": c2,
        "raw_norm_end_over_first_checkpoint_indented": last["norm_raw"] / first["norm_raw"],
        "script": "experiments/v4/c20_table2_for.py"}, indent=1))
    print(f"raw norm end / 4.19 B (indented): {last['norm_raw'] / first['norm_raw']:.3f}")


if __name__ == "__main__":
    main()
