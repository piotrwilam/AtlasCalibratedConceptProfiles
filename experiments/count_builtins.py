"""Builtin-name frequency — the half of the inventory the §2 walk did not count.

`construct_rates` covers the 63 AST constructs; the other 143 inventory members are
builtin *names*, whose occurrences are `Name` nodes carrying that identifier. The deep
tier is "bridge-20 plus top-N by corpus frequency" over the whole inventory, so N cannot
be chosen without them. A dedicated pass is far cheaper than the full walk: no
companions, no spans, no reservoirs.

    python experiments/count_builtins.py [--shards 1] -> calibration/builtin_rates.json
"""

import argparse
import ast
import builtins as _builtins
import collections
import json
import os
import pathlib
import time
import warnings

from profilebattery.calibration.corpus import fetch_shard, read
from profilebattery.inventory.tokens import SITE_ADDITIONS
from profilebattery.paths import data_root

OUT = data_root() / "calibration"
PUBLIC = frozenset(n for n in dir(_builtins)
                   if not n.startswith("_") and n not in SITE_ADDITIONS)
KEYWORD_CONSTANTS = {"True", "False", "None"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, nargs="*", default=[1])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    counts, files_with = collections.Counter(), collections.Counter()
    parsed = skipped = files = 0
    t0 = time.time()
    for n in args.shards:
        for doc in read(fetch_shard(n), limit=args.limit):
            files += 1
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    tree = ast.parse(doc.content)
            except (SyntaxError, ValueError, RecursionError):
                skipped += 1
                continue
            parsed += 1
            here = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in PUBLIC:
                    counts[node.id] += 1
                    here.add(node.id)
                elif isinstance(node, ast.Constant) and node.value is not None \
                        and isinstance(node.value, bool):
                    name = str(node.value)
                    counts[name] += 1
                    here.add(name)
                elif isinstance(node, ast.Constant) and node.value is None:
                    counts["None"] += 1
                    here.add("None")
            files_with.update(here)
            if files % 25000 == 0:
                print(f"  {files} files, {time.time()-t0:.0f}s", flush=True)

    rec = {name: {"occurrences": counts.get(name, 0),
                  "files_with": files_with.get(name, 0),
                  "per_file": counts.get(name, 0) / max(parsed, 1),
                  "file_share": files_with.get(name, 0) / max(parsed, 1)}
           for name in sorted(PUBLIC)}
    payload = {"corpus": {"shards": args.shards, "files": files, "parsed": parsed,
                          "skipped": skipped, "seconds": round(time.time() - t0, 1)},
               "note": "True/False/None are keyword constants and are counted as "
                       "Constant nodes, not Name nodes",
               "rates": rec}
    (OUT / "builtin_rates.json").write_text(json.dumps(payload, indent=2))
    top = sorted(rec.items(), key=lambda kv: -kv[1]["occurrences"])[:15]
    print(f"\n{parsed} files parsed in {time.time()-t0:.0f}s")
    print(f"{'builtin':14} {'occurrences':>12} {'per file':>9} {'file share':>11}")
    for nm, v in top:
        print(f"{nm:14} {v['occurrences']:12,} {v['per_file']:9.2f} {v['file_share']:11.1%}")
    zero = [n for n, v in rec.items() if v["occurrences"] == 0]
    print(f"\nzero-occurrence builtins ({len(zero)}): {', '.join(zero[:25])}")


if __name__ == "__main__":
    main()
