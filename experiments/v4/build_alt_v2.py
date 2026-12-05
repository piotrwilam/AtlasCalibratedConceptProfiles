"""C7 (Paper 1 v4, decision D4): rebuild the second filling alone, corrected.

Two corrections, both in the code this calls (`build_battery.build_alt`,
`generate/alternative_menu.py`): every one of twin 1's eight cores contributes (the old loop
left two), and "the less frequent half" of each vocabulary table is taken by corpus weight (the
old code took the second half in table order). The twins and set C are not touched.

Writes a new battery directory, never `phase_battery/`:
  $ATLAS_DATA/phase_battery_v4/alt/<stem>_A.jsonl.gz   188 sets x 60
  $ATLAS_DATA/phase_battery_v4/CONTENT_HASHES.json      the alt sets' hashes
  $ATLAS_DATA/phase_battery_v4/MANIFEST.json            provenance + per-core counts

    python experiments/v4/build_alt_v2.py
"""
from __future__ import annotations

import collections
import gzip
import itertools
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from transformers import AutoTokenizer  # noqa: E402

from experiments.build_battery import (INV, REPO, REVISION, build_alt, content_hash,  # noqa: E402
                                       fitted_garnishes, generable)
from profilebattery.generate.menu import DOMAINS, SCOPES, Cell  # noqa: E402
from profilebattery.paths import data_root

OUT = data_root() / "phase_battery_v4"
OLD = data_root() / "phase_battery"


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
    inventory = json.loads(INV.read_text())
    a_fit, _ = fitted_garnishes()
    old_manifest = json.loads((OLD / "MANIFEST.json").read_text())
    subset = old_manifest["subset"]
    assert sorted(subset) == sorted(generable(inventory)), "subset differs from the phase build"
    cells = [Cell(d, s, p, dr) for d, s, p, dr
             in itertools.product(DOMAINS, SCOPES, (0, 1, 2), (0, 1))]
    prov, sets = build_alt(subset, inventory, tok, a_fit, cells, OUT, 60)
    hashes, cores = {}, {}
    for path in sorted((OUT / "alt").glob("*.jsonl.gz")):
        rows = [json.loads(l) for l in gzip.open(path, "rt")]
        hashes[str(path.relative_to(OUT))] = {"sha256": content_hash([r["text"] for r in rows]),
                                              "n": len(rows)}
        cores[path.name] = dict(collections.Counter(r["core_id"] for r in rows))
    (OUT / "CONTENT_HASHES.json").write_text(json.dumps(hashes, indent=2))
    ncores = [len(v) for v in cores.values()]
    (OUT / "MANIFEST.json").write_text(json.dumps({
        "what": "the second filling rebuilt with every core and the less frequent half "
                "(Paper 1 v4, D4, 4 Dec 2026); twins and set C are those of phase_battery/",
        "phase_battery_prompt_hash": "570b42db13f8fe5772b8d1a9ad7d55d6fa1279dae5948ad94e8363789bcbc1ad",
        "alternative_menu": prov, "sets": sets, "cores_per_set": cores,
        "cores_per_set_min_max": [min(ncores), max(ncores)],
        "script": "experiments/v4/build_alt_v2.py", "wall_seconds": round(time.time() - t0, 1)},
        indent=1, default=str))
    print(f"{len(hashes)} alt sets, {sum(h['n'] for h in hashes.values()):,} prompts, "
          f"cores per set {min(ncores)}-{max(ncores)}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
