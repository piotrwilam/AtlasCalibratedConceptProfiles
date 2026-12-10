"""Size the C set by its thinnest yardstick cell, and report the histogram.

Decision 2 sets |C| "by the thinnest (band x token class) cell", which is a rule, not a
number: C is recorded at *every* position, so each prompt contributes as many yardstick
observations as it has tokens, spread unevenly over the twenty cells. The question the
handout leaves OPEN is how many observations a cell needs, and this reports the mapping
from that threshold to |C| so the number can be chosen rather than guessed.

    python experiments/size_c.py -> calibration/c_sizing.json
"""

import collections
import itertools
import json
import os
import pathlib

import numpy as np
from transformers import AutoTokenizer

from profilebattery.generate.calibrated_menu import default_menu
from profilebattery.generate.cset import build_one
from profilebattery.generate.menu import DOMAINS, SCOPES, Cell
from profilebattery.profiles.cells import CLASSES, N_BANDS, all_cells, cell_key, label
from profilebattery.paths import data_root

CAL = data_root() / "calibration"
REPO = "OpenCoder-LLM/OpenCoder-1.5B-Base-Checkpoints"
REVISION = "pretrain_iter_0008000"
BATCH = 250
MAX_PROMPTS = 6000
THRESHOLDS = (100, 200, 400, 800)


def main():
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
    menu = default_menu()
    cells = [Cell(d, s, p, 0) for d, s, p in
             itertools.product(DOMAINS, SCOPES, (0, 1, 2))]

    counts = collections.Counter()
    reached: dict[int, int] = {}
    n_prompts = invalid = tokens = 0
    seed = 0
    while n_prompts < MAX_PROMPTS:
        for _ in range(BATCH):
            cell = cells[seed % len(cells)]
            p = build_one(menu, cell, seed=seed)
            seed += 1
            if not p.valid:
                invalid += 1
                continue
            n_prompts += 1
            ids = tok(p.text, add_special_tokens=False)["input_ids"]
            pieces = [tok.convert_ids_to_tokens(i) for i in ids]
            tokens += len(pieces)
            for b, cls in label(pieces):
                counts[cell_key(b, cls)] += 1
        thin = min(counts.get(c, 0) for c in all_cells())
        for t in THRESHOLDS:
            if t not in reached and thin >= t:
                reached[t] = n_prompts
        if all(t in reached for t in THRESHOLDS):
            break

    hist = {c: counts.get(c, 0) for c in all_cells()}
    thinnest = min(hist, key=hist.get)
    print(f"{n_prompts} C prompts, {invalid} invalid, {tokens:,} read positions "
          f"({tokens / max(n_prompts,1):.0f} per prompt)\n")
    print(f"{'cell':22}{'positions':>10}{'share':>8}")
    for c in sorted(hist, key=lambda k: hist[k]):
        print(f"  {c:20}{hist[c]:10,}{hist[c]/tokens:8.3%}")
    print(f"\nthinnest cell: {thinnest} with {hist[thinnest]:,}")
    print(f"\n|C| required to give the thinnest cell N observations:")
    for t in THRESHOLDS:
        got = reached.get(t)
        print(f"  N={t:4}  |C| = {got if got else f'>{n_prompts}'}")
    (CAL / "c_sizing.json").write_text(json.dumps(
        {"n_prompts": n_prompts, "invalid": invalid, "read_positions": tokens,
         "positions_per_prompt": tokens / max(n_prompts, 1),
         "bands": N_BANDS, "classes": list(CLASSES),
         "histogram": hist, "thinnest_cell": thinnest,
         "size_for_threshold": {str(k): v for k, v in reached.items()},
         "note": "C is recorded at every position, so one prompt contributes as many "
                 "yardstick observations as it has tokens"}, indent=2))
    print(f"\nwrote {CAL / 'c_sizing.json'}")


if __name__ == "__main__":
    main()
