"""Step 1-2 of §3: calibrate A to the corpus companion profile, then audit it.

The handout has always required "companion constructs rotated at corpus rates"; the stub
menu never realised it, so this is the spec being implemented rather than amended. It
matters beyond the concept profile: the A-against-C objects do not cancel companions, so
an attribute-poor A measured against an attribute-rich C would carry a spurious negative
attribute signal.

Order: measure A -> fit garnishes against the corpus profile at both placements ->
re-measure -> report the worst gap per construct, before and after.

    python experiments/calibrate_a.py -> calibration/a_calibration.json
"""

import itertools
import json
import os
import pathlib

import numpy as np

from profilebattery.generate.compound import SPECS as COMPOUND
from profilebattery.generate.families import CAP, MODULES, STRUCTURAL_EXEMPT, \
    build_a_cores, family_of
from profilebattery.generate.matching import companion_profile, corpus_profile, \
    fit_garnishes, worst_gap
from profilebattery.generate.calibrated_menu import default_menu
from profilebattery.generate.menu import DOMAINS, SCOPES, Cell
from profilebattery.paths import data_root

OUT = data_root() / "calibration"
CELLS = [Cell(d, s, p, 0) for d, s, p in
         itertools.product(DOMAINS[:3], SCOPES, (0, 2))]
N_FIT_CORES, FIT_SEED = 24, 101
#: the cap A is held to against the corpus. Looser than the A-vs-B cap: the corpus is a
#: population and A is a declared distribution over it, so exact agreement is neither
#: expected nor wanted — what matters is that no companion is wrong by a margin the
#: concept profile could carry.
CORPUS_CAP = 0.25


def main():
    menu = default_menu()
    constructs = [c for mod in MODULES.values() for c in mod.SPECS]
    rec, ok_before, ok_after, n = {}, 0, 0, 0
    print(f"{'construct':16} {'before':>22} {'after':>22}  ok")
    for c in constructs:
        target = corpus_profile(c)
        if not target:
            rec[c] = {"skipped": "zero corpus rate"}
            continue
        n += 1
        fit = build_a_cores(c, min(N_FIT_CORES, _max(c)), np.random.default_rng(FIT_SEED))
        # The corpus companion row counts a node's *descendants*. An obligatory enclosing
        # frame — `async def` for AsyncFor, `def` for Return, the Subscript around a Slice
        # — is an ancestor, so it is never in the corpus row while it is always in the
        # battery's core region. Those are components, exempt by declaration, and without
        # the exemption they read as a flat -1.00 disagreement.
        components = tuple(STRUCTURAL_EXEMPT.get(c, ())) + tuple(fit[0].companions)
        a0 = companion_profile(fit, menu, CELLS, c, site="last")
        pre = fit_garnishes(target, a0, c, components, cap=CORPUS_CAP)
        a1 = companion_profile(fit, menu, CELLS, c, site="last", pre=pre)
        post = fit_garnishes(target, a1, c, components, cap=CORPUS_CAP)
        a2 = companion_profile(fit, menu, CELLS, c, site="last", pre=pre, post=post)
        g0, g1 = worst_gap(target, a0, c, components), worst_gap(target, a2, c, components)
        good = abs(g1[1]) <= CORPUS_CAP
        ok_before += abs(g0[1]) <= CORPUS_CAP
        ok_after += good
        rec[c] = {"family": family_of(c), "pre": {k: round(v, 3) for k, v in pre.items()},
                  "post": {k: round(v, 3) for k, v in post.items()},
                  "before": {"companion": g0[0], "gap": round(g0[1], 3)},
                  "after": {"companion": g1[0], "gap": round(g1[1], 3)}, "pass": good}
        print(f"{c:16} {g0[0][:12]+' '+format(g0[1],'+.2f'):>22} "
              f"{g1[0][:12]+' '+format(g1[1],'+.2f'):>22}  {'ok' if good else 'FAIL'}")
    print(f"\nwithin ±{CORPUS_CAP} of the corpus: {ok_before}/{n} before, {ok_after}/{n} after")
    payload = {"cap": CORPUS_CAP, "cells": len(CELLS), "fit_cores": N_FIT_CORES,
               "within_cap": {"before": ok_before, "after": ok_after, "n": n},
               "constructs": rec}
    (OUT / "a_calibration.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT / 'a_calibration.json'}")


def _max(construct: str) -> int:
    for k in (24, 16, 12, 8, 5):
        try:
            build_a_cores(construct, k, np.random.default_rng(0))
            return k
        except ValueError:
            continue
    return 8


if __name__ == "__main__":
    main()
