"""Companion cap check: per read site, fitted on one twin and audited on the other.

    python experiments/check_caps.py -> <data>/probe/caps.json

Two things this does that the first version did not.

**Per site.** The model is causal, so a companion behind the anchor is invisible at the
construct-token site and visible at the last-token site. The cap therefore applies three
times, on three differently scoped counts, and the garnish is fitted at two placements —
before the carrier (visible everywhere) and after it (visible only at the last token).

**Out of sample.** Fitting the weights to an A profile and then auditing on the same one
measures nothing. The twins make the honest check free: fit on twin 1's A set, audit
against twin 2's, and report both.
"""

import itertools
import json
import os
import pathlib

import numpy as np

from profilebattery.generate.audit import SITES
from profilebattery.generate.bpool import build_b_cores
from profilebattery.generate.families import CAP, MODULES, STRUCTURAL_EXEMPT, \
    build_a_cores, family_of, sibling_b_cores
from profilebattery.generate.matching import b_profile, companion_profile, \
    fit_two_placements, worst_gap
from profilebattery.generate.calibrated_menu import default_menu
from profilebattery.generate.menu import DOMAINS, SCOPES, Cell
from profilebattery.inventory.tokens import NODE_TOKENS
from profilebattery.paths import data_root

OUT = data_root() / "probe"
CELLS = [Cell(d, s, p, 0) for d, s, p in
         itertools.product(DOMAINS[:3], SCOPES, (0, 2))]
N_CORES = 8
TWIN1, TWIN2 = 11, 23          # disjoint core seeds
#: the fit sees a wider core sample than either twin uses. Fitting on one twin's eight
#: cores transferred badly (42/42 in sample, 22/42 out) because twins differ in *which*
#: cores they draw, not only in menu values — so weights tuned to one core sample are
#: tuned to a sample, not to the construct.
N_FIT_CORES = 24
FIT_SEED = 101


def _max_cores(construct: str) -> int:
    """How many distinct axis combinations this construct's grammar can produce."""
    import numpy as _np

    for n in (N_FIT_CORES, 16, 12, 8, 5):
        try:
            build_a_cores(construct, n, _np.random.default_rng(0))
            return n
        except ValueError:
            continue
    return 8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    menu = default_menu()
    constructs = [c for mod in MODULES.values() for c in mod.SPECS]
    rec = {}
    tally = {(site, kind): 0 for site in SITES for kind in ("in", "out")}
    print(f"{'construct':14} {'cap':>5} " +
          "  ".join(f"{s:>16}" for s in SITES) + "   twin2 worst")
    for c in constructs:
        token, fam = NODE_TOKENS[c], family_of(c)
        cap = CAP[fam]
        t1 = build_a_cores(c, N_CORES, np.random.default_rng(TWIN1))
        t2 = build_a_cores(c, N_CORES, np.random.default_rng(TWIN2))
        components = tuple(t1[0].companions) + STRUCTURAL_EXEMPT.get(c, ())

        fit_cores = build_a_cores(c, min(N_FIT_CORES, _max_cores(c)),
                                  np.random.default_rng(FIT_SEED))
        a_last = companion_profile(fit_cores, menu, CELLS, c, site="last")
        pooled = build_b_cores(c, token, 5, np.random.default_rng(5), target=a_last)
        if not pooled:
            continue
        pre, post = fit_two_placements(fit_cores, pooled, token, menu, CELLS, c,
                                       components, cap)

        row, cells_out = {"family": fam, "cap": cap, "pre": {k: round(v, 3) for k, v
                                                             in pre.items()},
                          "post": {k: round(v, 3) for k, v in post.items()},
                          "sites": {}}, []
        for site in SITES:
            b1 = b_profile(pooled, token, menu, CELLS, c, pre=pre, post=post, site=site)
            gi = worst_gap(companion_profile(t1, menu, CELLS, c, site=site), b1, c,
                           components)
            go = worst_gap(companion_profile(t2, menu, CELLS, c, site=site), b1, c,
                           components)
            row["sites"][site] = {"in": {"companion": gi[0], "diff": round(gi[1], 3),
                                         "pass": abs(gi[1]) <= cap},
                                  "out": {"companion": go[0], "diff": round(go[1], 3),
                                          "pass": abs(go[1]) <= cap}}
            tally[(site, "in")] += abs(gi[1]) <= cap
            tally[(site, "out")] += abs(go[1]) <= cap
            cells_out.append(f"{gi[0][:9]} {gi[1]:+.2f}")
        sib = sibling_b_cores(c, 4, np.random.default_rng(9))
        if sib:
            bs = b_profile(sib, token, menu, CELLS, c, pre=pre, post=post)
            g = worst_gap(a_last, bs, c, components)
            row["sibling_subtype"] = {"companion": g[0], "diff": round(g[1], 3),
                                      "n_cores": len(sib)}
        rec[c] = row
        worst_out = max((row["sites"][s]["out"]["diff"] for s in SITES), key=abs)
        print(f"{c:14} {cap:5.2f} " + "  ".join(f"{x:>16}" for x in cells_out) +
              f"   {worst_out:+.2f}")

    n = len(rec)
    print(f"\n{'site':10} {'in-sample':>12} {'out-of-sample':>15}")
    for site in SITES:
        print(f"{site:10} {tally[(site,'in')]:>8}/{n:<3} {tally[(site,'out')]:>11}/{n:<3}")
    rec["_summary"] = {"n": n,
                       "within_cap": {f"{s}_{k}": tally[(s, k)]
                                      for s in SITES for k in ("in", "out")}}
    (OUT / "caps.json").write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
