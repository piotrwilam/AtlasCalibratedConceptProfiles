r"""The core curve by kind of construct, and whether the form precedes the read site.

Follows `core_curve.py` (paper-1 chat, 1 Dec 2026). Two readings of `CORE_CURVE.csv`, no model
and no record:

(a) the curve at k = 1, 2, 4, 8 by the generator's family (`family` in the battery's records);

(b) for each construct, what stands **before the read site inside the statement that holds it**.
    The model is causal, so only that part of a core's form can reach the activation that is
    read. For every set-A prompt of twin 1 the statement is the innermost `ast` statement whose
    span contains the read site's first character; the prefix is its source from the
    statement's start to the read site, with every name, number and string replaced by a
    placeholder so that only the shape is left. Per construct:

      * `pre_tokens_median` -- Python tokens in the prefix (0 for a statement-initial keyword);
      * `n_shapes` -- distinct prefix shapes over the 720 prompts;
      * `cores_differ` -- the share of pairs of cores whose sets of prefix shapes are not equal,
        i.e. how often two cores put a different form in front of the read site.

    Two groups: `none` (no prompt has anything before the read site in its statement) and
    `some`. The one-core share of the twin ceiling is reported for both, and its rank
    correlation with `cores_differ`.

This sees the statement only. A core can also place lines before the statement (a companion
arrangement); those are not counted here and the limit is stated with the result.

    PYTHONPATH=. python experiments/core_curve_by_kind.py
"""
from __future__ import annotations

import ast
import csv
import gzip
import io
import itertools
import json
import keyword
import os
import pathlib
import tokenize

import numpy as np
from profilebattery.paths import data_root

D = data_root()
OUT = D / "validation/paper1/core_curve"
BATT = D / "phase_battery/twin1"
REPO = "OpenCoder-LLM/OpenCoder-1.5B-Base-Checkpoints"
REVISION = "pretrain_iter_0008000"
KS = (1, 2, 4, 8)


def shape(src: str) -> tuple[str, int]:
    """The prefix with names, numbers and strings replaced; and its count of Python tokens."""
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type == tokenize.NAME:
                out.append(t.string if keyword.iskeyword(t.string) else "N")
            elif t.type == tokenize.NUMBER:
                out.append("0")
            elif t.type == tokenize.STRING:
                out.append("S")
            elif t.type == tokenize.OP:
                out.append(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass                      # an unclosed bracket ends the prefix; what was read is kept
    return " ".join(out), len(out)


def statement_start(tree: ast.AST, starts: list[int], pos: int) -> int:
    """Character offset where the innermost statement containing `pos` begins."""
    best, best_len = 0, None
    for n in ast.walk(tree):
        if not isinstance(n, ast.stmt):
            continue
        a = starts[n.lineno - 1] + n.col_offset
        b = starts[n.end_lineno - 1] + n.end_col_offset
        if a <= pos < b and (best_len is None or b - a < best_len):
            best, best_len = a, b - a
    return best


def main() -> None:
    from transformers import AutoTokenizer
    from profilebattery.generate.align import piece_text, token_spans
    # as `build_battery` loads it; the tokeniser is not a fast one, so spans are rebuilt
    # from the pieces, the route `align.resolve` takes
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
    rows = {r["construct"]: r for r in csv.DictReader(open(OUT / "CORE_CURVE.csv"))}
    from profilebattery.profiles.names import tree_name
    files = {tree_name(p.name[:-len("_A.jsonl.gz")]): p for p in BATT.glob("*_A.jsonl.gz")}

    table = []
    for c in sorted(rows):
        recs = [json.loads(l) for l in gzip.open(files[c], "rt")]
        by_core, pre, bad = {}, [], 0
        for r in recs:
            text = r["text"]
            ids = tok(text, add_special_tokens=False)["input_ids"]
            pieces = [tok.convert_ids_to_tokens(i) for i in ids]
            if len(pieces) != r["n_tokens"]:
                raise SystemExit(f"{c}: {len(pieces)} pieces against the record's "
                                 f"{r['n_tokens']} -- not the battery's tokeniser")
            a, b = token_spans(pieces)[r["site_construct_token"]]
            seg = piece_text(pieces[r["site_construct_token"]])
            pos = a + (len(seg) - len(seg.lstrip()))
            try:
                tree = ast.parse(text)
            except SyntaxError:
                bad += 1
                continue
            lines = text.split("\n")
            starts = list(itertools.accumulate([0] + [len(x) + 1 for x in lines]))
            s0 = statement_start(tree, starts, pos)
            sh, n = shape(text[s0:pos])
            pre.append(n)
            by_core.setdefault(r["core_id"], set()).add(sh)
        cores = sorted(by_core)
        pairs = list(itertools.combinations(cores, 2))
        differ = (float(np.mean([by_core[x] != by_core[y] for x, y in pairs])) if pairs else 0.0)
        e = rows[c]
        table.append({"construct": c, "family": recs[0]["family"],
                      "anchor_piece": recs[0]["anchor_piece"].replace("\n", "\\n"),
                      "pre_tokens_median": float(np.median(pre)), "pre_tokens_max": int(max(pre)),
                      "n_shapes": len(set().union(*by_core.values())),
                      "cores_differ": differ,
                      "group": "none" if max(pre) == 0 else "some",
                      "unparsed": bad,
                      "twin_ceiling": float(e["twin_ceiling"]),
                      **{f"k{k}_mean": float(e[f"k{k}_mean"]) for k in KS},
                      **{f"k{k}_ratio": float(e[f"k{k}_ratio"]) for k in KS}})

    with open(OUT / "CORE_CURVE_BY_KIND.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    def q(v):
        v = np.asarray(v, float)
        return {"n": int(v.size), "median": float(np.median(v)),
                "q1": float(np.quantile(v, .25)), "q3": float(np.quantile(v, .75)),
                "min": float(v.min()), "max": float(v.max())}

    def block(sel):
        return {"n": len(sel), "twin_ceiling": q([t["twin_ceiling"] for t in sel]),
                "overlap": {f"k{k}": q([t[f"k{k}_mean"] for t in sel]) for k in KS},
                "ratio": {f"k{k}": q([t[f"k{k}_ratio"] for t in sel]) for k in KS}}

    from scipy.stats import spearmanr
    fams = sorted({t["family"] for t in table})
    some = [t for t in table if t["group"] == "some"]
    rho = spearmanr([t["cores_differ"] for t in table], [t["k1_ratio"] for t in table])
    rho_some = spearmanr([t["cores_differ"] for t in some], [t["k1_ratio"] for t in some])
    doc = {"what": "the core curve by family, and by whether a core's form stands before the "
                   "read site in the statement that holds it",
           "by_family": {f: block([t for t in table if t["family"] == f]) for f in fams},
           "by_group": {g: block([t for t in table if t["group"] == g])
                        for g in ("none", "some")},
           "group_by_family": {f: {g: sum(t["family"] == f and t["group"] == g for t in table)
                                   for g in ("none", "some")} for f in fams},
           "spearman_cores_differ_vs_k1_ratio": {
               "all": {"rho": float(rho[0]), "p": float(rho[1]), "n": len(table)},
               "group_some": {"rho": float(rho_some[0]), "p": float(rho_some[1]),
                              "n": len(some)}},
           "limit": "the statement only: lines a core places before the statement are not "
                    "counted",
           "inputs": ["validation/paper1/core_curve/CORE_CURVE.csv",
                      "phase_battery/twin1/<c>_A.jsonl.gz"]}
    (OUT / "CORE_CURVE_BY_KIND.json").write_text(json.dumps(doc, indent=1))
    for name in ("by_family", "by_group"):
        print(name)
        for g, b in doc[name].items():
            print(f"  {g:<14} n={b['n']:>3}  ceiling {b['twin_ceiling']['median']:.3f}  ratio " +
                  "  ".join(f"k{k} {b['ratio'][f'k{k}']['median']:.3f} "
                            f"({b['ratio'][f'k{k}']['q1']:.3f}-{b['ratio'][f'k{k}']['q3']:.3f})"
                            for k in (1, 2, 4)) +
                  "  overlap " + " ".join(f"{b['overlap'][f'k{k}']['median']:.3f}" for k in KS))
    print(json.dumps(doc["group_by_family"]))
    print(json.dumps(doc["spearman_cores_differ_vs_k1_ratio"]))
    print("unparsed prompts:", sum(t["unparsed"] for t in table))


if __name__ == "__main__":
    main()
