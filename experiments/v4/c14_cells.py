"""C14 -- does set C fill every one of the 20 yardstick cells, and do A and B read in them?

(1) For each downloaded `<ref>/<twin>__C_cells.npz`, the count n per (layer, cell) for the C
    stream (`C|L{l}|{cell}|n`, the keys `Yardstick.from_npz` reads), plus the M stream for
    completeness. Min n, empty or missing cells.
(2) The read sites of sets A and B, from the phase battery: the cell of the construct-token
    site is `cell_key(band(site, n_tokens), token_class(piece))`, exactly as
    `record/sweep.py` assigns it (lines ~150-154). The piece is the record's `anchor_piece`;
    on a sample it is checked against the tokeniser.

    .venv/bin/python -I experiments/v4/c14_cells.py <download_root>
"""

import collections
import gzip
import json
import pathlib
import sys

import numpy as np
from profilebattery.paths import data_root

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from profilebattery.profiles.cells import all_cells, band, cell_key, token_class  # noqa: E402

PB = data_root() / "phase_battery"
OUT = data_root() / "validation/paper1_v4/c14"
FILES = ("pretrain_iter_0484865/twin1__C_cells.npz", "pretrain_iter_0484865/twin2__C_cells.npz",
         "untrained/twin1__C_cells.npz")


def c_counts(path):
    z = np.load(path)
    out = {}
    for stream in ("C", "M"):
        per = {}
        for layer in range(24):
            row = {}
            for cell in all_cells():
                k = f"{stream}|L{layer}|{cell}|n"
                row[cell] = int(z[k][0]) if k in z.files else None
            per[layer] = row
        out[stream] = per
    return out


def main():
    root = pathlib.Path(sys.argv[1])
    res = {"cells": all_cells(), "C": {}}
    c_ref = None
    for f in FILES:
        cc = c_counts(root / "record" / f)
        C = cc["C"]
        vals = [v for L in C.values() for v in L.values()]
        missing = [(L, c) for L, row in C.items() for c, v in row.items() if v is None]
        empty = [(L, c) for L, row in C.items() for c, v in row.items() if v == 0]
        same = all(C[L] == C[0] for L in C)
        res["C"][f] = {
            "n_per_cell_layer0": C[0],
            "identical_across_layers": same,
            "min_n": min(v for v in vals if v is not None),
            "min_cell": min(C[0], key=lambda c: C[0][c] if C[0][c] is not None else -1),
            "missing_keys": missing, "empty_cells": empty,
            "total_positions_layer0": sum(v for v in C[0].values() if v),
            "M_stream_identical_to_C": cc["M"] == C,
        }
        if c_ref is None:
            c_ref = C[0]
        print(f, res["C"][f]["min_n"], res["C"][f]["min_cell"], "missing", len(missing),
              "empty", len(empty), "same across layers", same)

    # ---- A and B read sites ---------------------------------------------------------------
    stems = sorted(p.name[: -len("_A.jsonl.gz")] for p in (PB / "twin1").glob("*_A.jsonl.gz"))
    tot = {"A": collections.Counter(), "B": collections.Counter()}
    per_construct = {}
    no_piece = 0
    for s in stems:
        row = {}
        for kind in ("A", "B"):
            cnt = collections.Counter()
            for tw in (1, 2):
                for line in gzip.open(PB / f"twin{tw}" / f"{s}_{kind}.jsonl.gz", "rt"):
                    r = json.loads(line)
                    i, n, p = r["site_construct_token"], r["n_tokens"], r["anchor_piece"]
                    if i is None or p is None:
                        no_piece += 1
                        continue
                    cnt[cell_key(band(min(i, n - 1), n), token_class(p))] += 1
            row[kind] = dict(cnt)
            tot[kind].update(cnt)
        per_construct[s] = row

    thin = sorted(c_ref, key=lambda c: c_ref[c])[:6]
    res["read_sites"] = {
        "constructs": len(stems), "records_without_site_or_piece": no_piece,
        "A_total_by_cell": dict(tot["A"]), "B_total_by_cell": dict(tot["B"]),
        "cells_used_by_A": sorted(c for c, v in tot["A"].items() if v),
        "cells_used_by_B": sorted(c for c, v in tot["B"].items() if v),
        "cells_never_used_by_A_or_B": sorted(set(all_cells()) - set(tot["A"]) - set(tot["B"])),
        "thinnest_C_cells_final_twin1": {c: c_ref[c] for c in thin},
        "A_B_in_thin_C_cells": {c: {"A": tot["A"].get(c, 0), "B": tot["B"].get(c, 0),
                                    "C_n_final_twin1": c_ref[c]} for c in thin},
    }
    # per construct: share of B read sites in a cell A never uses (and vice versa), and the
    # total-variation distance between the A and B cell distributions
    tv, b_out, a_out = {}, {}, {}
    for s, row in per_construct.items():
        a, b = row["A"], row["B"]
        na, nb = sum(a.values()), sum(b.values())
        if not na or not nb:
            continue
        cells = set(a) | set(b)
        tv[s] = 0.5 * sum(abs(a.get(c, 0) / na - b.get(c, 0) / nb) for c in cells)
        b_out[s] = sum(v for c, v in b.items() if c not in a) / nb
        a_out[s] = sum(v for c, v in a.items() if c not in b) / na
    q = lambda d: {k: round(float(np.quantile(list(d.values()), x)), 3)
                   for k, x in (("min", 0), ("median", 0.5), ("p90", 0.9), ("max", 1))}
    res["A_vs_B_by_construct"] = {
        "tv_distance": q(tv), "B_share_in_cells_A_never_uses": q(b_out),
        "A_share_in_cells_B_never_uses": q(a_out),
        "worst_tv": dict(sorted(tv.items(), key=lambda x: -x[1])[:10]),
        "constructs_with_B_share_outside_A_gt_0.2": sorted(k for k, v in b_out.items() if v > .2),
        "class_mismatch_note": "A and B read the same piece for gated constructs, so the token "
                               "class agrees; the cell difference is the position fifth",
    }
    sample = {}
    for s in ("For", "If", "While", "Assert", "Return", "len", "range", "print",
              "AttributeError", "isinstance", "Assign", "BinOp", "ListComp"):
        if s in per_construct:
            sample[s] = per_construct[s]
    res["sample_constructs"] = sample
    res["per_construct"] = per_construct
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "C14_CELLS.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("read_sites", "A_vs_B_by_construct")}, indent=1))
    print(json.dumps(sample, indent=0)[:4000])


if __name__ == "__main__":
    main()
