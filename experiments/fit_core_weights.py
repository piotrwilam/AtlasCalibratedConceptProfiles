"""Fit the corpus-weighted core axes — §3 step 1, the sampling side.

For each construct, measure what each `body` level emits (by rendering, not by
declaration), then choose weights over those levels whose mixture best matches the corpus
companion rates. Every level is floored at 0.05 so none vanishes: a level sampled at zero
cannot be reweighted back, checked, or audited later.

Weights are logged per construct. They are realised by allocating cores to levels, so all
cores stay exchangeable and the core bootstrap is unchanged.

    python experiments/fit_core_weights.py -> calibration/core_weights.json
"""

import itertools
import json
import os
import pathlib

import numpy as np

from profilebattery.generate.families import MODULES, build_a_cores
from profilebattery.generate.matching import corpus_profile
from profilebattery.generate.calibrated_menu import default_menu
from profilebattery.generate.menu import DOMAINS, SCOPES, Cell
from profilebattery.generate.weights import (AXIS_KIND, FLOOR, WEIGHTED_AXES,
                                             body_signatures, fit_body_weights)
from profilebattery.paths import data_root

OUT = data_root() / "calibration"
CELLS = [Cell(d, s, p, 0) for d, s, p in
         itertools.product(DOMAINS[:3], SCOPES, (0, 2))]


def main():
    menu = default_menu()
    out, notes = {}, {}
    print(f"{'construct':18} {'axis':8} weights (floor {FLOOR})")
    for construct in [c for mod in MODULES.values() for c in mod.SPECS]:
        target = corpus_profile(construct)
        if not target:
            notes[construct] = "zero corpus rate: left balanced"
            continue
        probe = build_a_cores(construct, 8, np.random.default_rng(0))
        axes = set(probe[0].axes)
        for axis in WEIGHTED_AXES:
            if axis not in axes:
                continue
            sig = body_signatures(construct, menu, CELLS)
            if len(sig) < 2:
                notes[construct] = f"{axis}: fewer than two levels observed"
                continue
            w = fit_body_weights(sig, target, floor=FLOOR)
            out.setdefault(construct, {})[axis] = w
            top = sorted(w.items(), key=lambda kv: -kv[1])[:4]
            print(f"{construct:18} {axis:8} " +
                  ", ".join(f"{k}={v:.2f}" for k, v in top))
    payload = {"floor": FLOOR, "axis_kind": AXIS_KIND,
               "rule": "an axis whose levels determine companion presence is "
                       "corpus-weighted; an axis that cancels a confound or covers the "
                       "construct's own forms stays balanced",
               "realisation": "weights are realised by allocating cores to levels, so "
                              "cores stay exchangeable and the core bootstrap is "
                              "unchanged; resolution is 1/n",
               "notes": notes, "weights": out}
    (OUT / "core_weights.json").write_text(json.dumps(payload, indent=2))
    print(f"\n{len(out)} constructs weighted, {len(notes)} left balanced")
    print(f"wrote {OUT / 'core_weights.json'}")


if __name__ == "__main__":
    main()
