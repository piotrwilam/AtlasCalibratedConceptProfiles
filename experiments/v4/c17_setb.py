"""C17 -- set B facts for Paper 1 v4, Appendix A.3. Read-only on the phase battery.

(1) The set-B candidate pool before `match_offsets`: read from MANIFEST.json (`surplus`, written
    by build_battery.py as len(b_surplus)), and for `For` twin1 regenerated on CPU with the
    build's own functions and seeds, to check that the manifest figure is the pool and that the
    matching reproduces the persisted B set. Nothing is written into phase_battery.
(2) `match_offsets` bins on offset_from_start only: A vs B offset_from_end (and _start)
    quantiles for every construct, from the persisted sets.
(3) B subtypes for built-in names: `DROPPED_SUBTYPES` recomputed by calling `build_b_cores`
    as the build did, plus subtype counts from the persisted B sets.
(4) `_b_target`: what it passes (corpus_profile) -- recorded as text in the report.

    .venv/bin/python experiments/v4/c17_setb.py
"""

import collections
import gzip
import json
import pathlib
import statistics as st
import sys

import numpy as np
from profilebattery.paths import data_root

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

PB = data_root() / "phase_battery"
OUT = data_root() / "validation/paper1_v4/c17"
Q = (0.1, 0.25, 0.5, 0.75, 0.9)


def load(path):
    return [json.loads(l) for l in gzip.open(path, "rt")]


def quant(xs):
    return [float(np.quantile(xs, q)) for q in Q]


def main():
    import build_battery as BB
    from profilebattery.generate import bpool
    from profilebattery.generate.bpool import build_b_cores, applicable_subtypes, is_name_token
    from profilebattery.generate.families import sibling_b_cores

    man = json.loads((PB / "MANIFEST.json").read_text())
    inv = json.loads(BB.INV.read_text())
    subset = man["subset"]
    out = {"source": {"manifest": str(PB / "MANIFEST.json"), "battery": str(PB)}}

    # ---- (1) pool size from the manifest -------------------------------------------------
    pool = {}
    for tw in (1, 2):
        rows = {c: man["sets"][f"twin{tw}/{c}/B"] for c in subset}
        sur = {c: v["surplus"] for c, v in rows.items()}
        ratios = [s / v["n"] for s, v in zip(sur.values(), rows.values())]
        pool[f"twin{tw}"] = {
            "n_constructs": len(sur),
            "For_surplus": sur.get("For"), "For_ratio": sur.get("For") / 720,
            "median_surplus": st.median(sur.values()),
            "median_ratio": st.median(ratios),
            "min": min(sur.values()), "max": max(sur.values()),
            "p10": float(np.quantile(list(sur.values()), 0.1)),
            "p90": float(np.quantile(list(sur.values()), 0.9)),
            "histogram": dict(sorted(collections.Counter(sur.values()).items())),
            "ratio_1_0_no_selection": [c for c, s in sur.items() if s <= 720],
            "below_1_2": [c for c, s in sur.items() if s / 720 < 1.2],
            "offset_residual_median": st.median(v["offset_residual"] for v in rows.values()),
            "For_offset_residual": rows["For"]["offset_residual"],
        }
    out["pool_from_manifest"] = pool
    out["SURPLUS_constant"] = {"value": getattr(BB, "SURPLUS", 1.2), "used": False,
                               "note": "was defined in build_battery.py and referenced nowhere "
                                       "else (removed 5 Dec 2026, R2); the pool is every valid "
                                       "B prompt from (#B cores) x 90 cells"}

    # ---- (1b) regenerate For twin1 pool on CPU -----------------------------------------
    from transformers import AutoTokenizer
    from profilebattery.generate.assemble import assemble_b
    from profilebattery.generate.battery import (match_offsets, offset_target, record_from,
                                                 offset_discrepancy)
    from profilebattery.generate.calibrated_menu import default_menu
    from profilebattery.generate.menu import DOMAINS, SCOPES, Cell
    from profilebattery.generate.seeds import stable_seed
    import itertools

    tok = AutoTokenizer.from_pretrained(BB.REPO, revision=BB.REVISION, trust_remote_code=True)
    menu = default_menu()
    _, b_fit = BB.fitted_garnishes()
    cells = [Cell(d, s, p, dr) for d, s, p, dr
             in itertools.product(DOMAINS, SCOPES, (0, 1, 2), (0, 1))]
    regen = {}
    for construct in ("For", "len"):
        twin = 1
        token = inv["constructs"][construct].get("token")
        bcores = (build_b_cores(construct, token, 5, np.random.default_rng(5 + twin),
                                target=BB._b_target(construct))
                  + sibling_b_cores(construct, 4, np.random.default_rng(9 + twin)))
        surplus, invalid = [], collections.Counter()
        per_sub_valid = collections.Counter()
        for bcore in bcores:
            for cell in cells:
                seed = stable_seed(twin, bcore.core_id, cell.key())
                bpre, bpost = b_fit.get(construct, ({}, {}))
                p = assemble_b(bcore, token, menu, cell, seed, tokenizer=tok,
                               pre_probs=bpre or None, post_probs=bpost or None)
                if not p.valid:
                    invalid[(bcore.subtype, p.reason[:60])] += 1
                    continue
                per_sub_valid[bcore.subtype] += 1
                surplus.append(record_from(p, bcore, cell, seed, twin, "B", tok,
                                           inv["constructs"], subtype=bcore.subtype))
        a = load(PB / "twin1" / f"{BB.set_stem(construct, inv)}_A.jsonl.gz")

        class R:  # offset_target only reads the two attributes
            def __init__(s, d):
                s.offset_from_start, s.offset_from_end = d["offset_from_start"], d["offset_from_end"]
        tgt = offset_target([R(r) for r in a])
        b = match_offsets(surplus, tgt, 720, rng=np.random.default_rng(2000 + twin))
        persisted = load(PB / "twin1" / f"{BB.set_stem(construct, inv)}_B.jsonl.gz")
        regen[construct] = {
            "twin": 1, "n_b_cores": len(bcores),
            "b_cores_by_subtype": dict(collections.Counter(c.subtype for c in bcores)),
            "cells": len(cells), "candidates": len(bcores) * len(cells),
            "pool_valid": len(surplus),
            "manifest_surplus": man["sets"][f"twin1/{construct}/B"]["surplus"],
            "valid_by_subtype": dict(per_sub_valid),
            "invalid_by_subtype_reason": {f"{k[0]} | {k[1]}": v
                                          for k, v in invalid.most_common()},
            "selected_prompt_ids_equal_persisted": [r.prompt_id for r in b]
                                                   == [r["prompt_id"] for r in persisted],
            "selected_texts_equal_persisted": sorted(r.text for r in b)
                                              == sorted(r["text"] for r in persisted),
            "offset_residual_recomputed": round(offset_discrepancy(b, tgt), 2),
            "dropped_subtypes": list(bpool.DROPPED_SUBTYPES.get(construct, ())),
            "match_offsets_edges": [float(x) for x in np.unique(
                np.quantile(tgt["start"], np.linspace(0, 1, 11)))],
            "A_start_quantiles": tgt["start"],
        }
        print(construct, regen[construct]["pool_valid"], regen[construct]["manifest_surplus"],
              regen[construct]["selected_prompt_ids_equal_persisted"], flush=True)
    out["regenerated"] = regen

    # ---- (3) dropped subtypes for every construct, as the build calls it -----------------
    bpool.DROPPED_SUBTYPES.clear()
    applic, kinds = {}, {}
    for c in subset:
        token = inv["constructs"][c].get("token") or BB.NODE_TOKENS[c]
        kinds[c] = inv["constructs"][c]["member_kind"]
        applic[c] = list(applicable_subtypes(c, token))
        for tw in (1, 2):
            build_b_cores(c, token, 5, np.random.default_rng(5 + tw), target=BB._b_target(c))
    dropped = {c: list(v) for c, v in bpool.DROPPED_SUBTYPES.items()}

    # subtype counts in the persisted B sets
    sub_counts = {}
    for c in subset:
        stem = BB.set_stem(c, inv)
        for tw in (1, 2):
            recs = load(PB / f"twin{tw}" / f"{stem}_B.jsonl.gz")
            cnt = collections.Counter(
                (r["subtype"] if not r["subtype"].startswith("other_role:sibling")
                 else "other_role:sibling") for r in recs)
            sub_counts.setdefault(c, {})[f"twin{tw}"] = dict(cnt)
    builtins = [c for c in subset if kinds[c] == "builtin"]
    nodes = [c for c in subset if kinds[c] != "builtin"]

    def present(cs, sub):
        return sum(1 for c in cs if any(sub_counts[c][t].get(sub, 0) for t in sub_counts[c]))

    subs = ["string", "comment", "docstring", "identifier", "dict_key", "call_arg",
            "annotation"]
    out["subtypes"] = {
        "n_builtins": len(builtins), "n_ast_nodes": len(nodes),
        "builtin_kinds": dict(collections.Counter(kinds.values())),
        "applicable_for_builtins": {"+".join(k): v for k, v in collections.Counter(
            tuple(applic[c]) for c in builtins).most_common()},
        "DROPPED_SUBTYPES_builtins": {"+".join(k) or "(none)": v for k, v in collections.Counter(
            tuple(dropped.get(c, ())) for c in builtins).most_common()},
        "DROPPED_SUBTYPES_ast_nodes": {c: dropped[c] for c in nodes if c in dropped},
        "builtins_with_subtype_present_in_battery": {s: present(builtins, s) for s in subs},
        "ast_nodes_with_subtype_present_in_battery": {s: present(nodes, s) for s in subs},
        "builtin_total_prompts_by_subtype": dict(sum(
            (collections.Counter(sub_counts[c][t]) for c in builtins for t in sub_counts[c]),
            collections.Counter())),
        "builtins_with_identifier": [c for c in builtins
                                     if any(sub_counts[c][t].get("identifier", 0)
                                            for t in sub_counts[c])],
        "per_construct": sub_counts,
        "dropped_per_construct": dropped,
    }

    # ---- (2) offset_from_end match: A vs B ---------------------------------------------
    offs = {}
    for c in subset:
        stem = BB.set_stem(c, inv)
        for tw in (1,):
            A = load(PB / f"twin{tw}" / f"{stem}_A.jsonl.gz")
            B = load(PB / f"twin{tw}" / f"{stem}_B.jsonl.gz")
            row = {}
            for key in ("offset_from_start", "offset_from_end", "n_tokens"):
                xa = [r[key] for r in A if r[key] is not None]
                xb = [r[key] for r in B if r[key] is not None]
                qa, qb = quant(xa), quant(xb)
                row[key] = {"A_q": qa, "B_q": qb,
                            "median_diff_B_minus_A": qb[2] - qa[2],
                            "sum_abs_qdiff": sum(abs(x - y) for x, y in zip(qa, qb)),
                            "A_mean": float(np.mean(xa)), "B_mean": float(np.mean(xb))}
            offs[c] = row
    med = lambda k, f: st.median(offs[c][k][f] for c in offs)
    out["offsets_twin1"] = {
        "summary": {k: {"median_over_constructs_of_median_diff_B_minus_A": med(k, "median_diff_B_minus_A"),
                        "median_over_constructs_of_sum_abs_qdiff": med(k, "sum_abs_qdiff"),
                        "share_constructs_B_median_lower": sum(
                            offs[c][k]["median_diff_B_minus_A"] < 0 for c in offs) / len(offs)}
                    for k in ("offset_from_start", "offset_from_end", "n_tokens")},
        "examples": {c: offs[c] for c in ("For", "If", "While", "With", "Try",
                                          "FunctionDef", "Assert", "len", "range",
                                          "AttributeError", "NamedExpr") if c in offs},
        "per_construct_end_median_diff": {c: offs[c]["offset_from_end"]["median_diff_B_minus_A"]
                                          for c in offs},
    }
    # ---- extra: the A.3 claims next to these (items 2 and 4 of the paper's A.3) -----------
    extra = {"For_B_scope_padding": {}, "other_role_prompts": collections.Counter(),
             "B_total": 0, "sibling_constructs": set()}
    for tw in (1, 2):
        recs = load(PB / f"twin{tw}" / "For_B.jsonl.gz")
        extra["For_B_scope_padding"][f"twin{tw}"] = {
            "scope": dict(collections.Counter(r["scope"] for r in recs)),
            "padding": dict(collections.Counter(r["padding"] for r in recs))}
    for c in subset:
        for tw in (1, 2):
            for r in load(PB / f"twin{tw}" / f"{BB.set_stem(c, inv)}_B.jsonl.gz"):
                extra["B_total"] += 1
                s = r["subtype"] or ""
                if s.startswith("other_role:sibling"):
                    extra["other_role_prompts"]["sibling"] += 1
                    extra["sibling_constructs"].add(c)
                elif s.startswith("other_role"):
                    extra["other_role_prompts"]["declared_role"] += 1
    extra["sibling_constructs"] = sorted(extra["sibling_constructs"])
    extra["other_role_prompts"] = dict(extra["other_role_prompts"])
    out["extra_A3"] = extra

    (OUT / "C17_SETB.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("pool_from_manifest", "regenerated")}, indent=1,
                     default=str)[:6000])
    print(json.dumps({k: v for k, v in out["subtypes"].items()
                      if k not in ("per_construct", "dropped_per_construct")}, indent=1))
    print(json.dumps(out["offsets_twin1"]["summary"], indent=1))


if __name__ == "__main__":
    main()
