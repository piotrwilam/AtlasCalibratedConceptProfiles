"""C5b (Paper 1 v4): §6.3 and C.7, one token in two roles — the overlap of carrier sets.

For `for` against its five other roles (ListComp, GeneratorExp, SetComp, DictComp, AsyncFor) and
`if` against `IfExp`, at the final reference: the overlap of the carrier set of the statement in
twin 1 with that of the other role in twin 2 (across twins, as `TWO_USE_SHARING`), and within
twin 1; with set B free of the other role (sibling-free) and with set B whole. `For` and `If` are
on their 480 indented prompts (D14). Also the statement's twin ceiling with set B sibling-free,
and the cross-twin overlap as a share of it.

Reads the carrier sets that `c5_checks_on_profile.py` writes, `c5/siblingfree_<c>[_indented].npz`
(keys `twin1`, `twin2`: set B sibling-free; `twin1_whole`, `twin2_whole`: set B whole). No model,
no record. On 4 Dec this file was assembled without a script; this script writes it again and
reproduces every number of that file.

    PYTHONPATH=. python experiments/v4/c5b_two_role.py
        -> <data>/validation/paper1_v4/c5/C8_TWO_ROLE.json
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np

from profilebattery.paths import data_root

V = data_root() / "validation"
C5 = V / "paper1_v4/c5"
K = 7373
N_NEURONS = 24 * 6144
PAIRS = [("For", "ListComp"), ("For", "GeneratorExp"), ("For", "SetComp"), ("For", "DictComp"),
         ("For", "AsyncFor"), ("If", "IfExp")]
INDENTED = {"For", "If"}


def load(c):
    name = f"siblingfree_{c}{'_indented' if c in INDENTED else ''}.npz"
    with np.load(C5 / name) as z:
        return {k: np.asarray(z[k], np.int64) for k in z.files}, f"c5/{name}"


def ov(x, y):
    return int(np.intersect1d(x, y).size) / K


def main():
    doc = {"what": "§6.3 one token two roles: carrier overlap, twin1 set of a vs twin2 set of b "
                   "(cross-twin, as TWO_USE_SHARING), final reference, product space; For and If on "
                   "480 indented prompts (D14); sibling-free B vs whole B (D3, C8)",
           "K": K, "chance": K / N_NEURONS, "pairs": {}}
    for a, b in PAIRS:
        (sa, fa), (sb, fb) = load(a), load(b)
        cross = ov(sa["twin1"], sb["twin2"])
        ceiling = ov(sa["twin1"], sa["twin2"])
        doc["pairs"][f"{a}|{b}"] = {
            "sibling_free_cross_twin": cross,
            "sibling_free_twin1": ov(sa["twin1"], sb["twin1"]),
            "whole_B_cross_twin": ov(sa["twin1_whole"], sb["twin2_whole"]),
            "whole_B_twin1": ov(sa["twin1_whole"], sb["twin1_whole"]),
            "ceiling_a_sibling_free": ceiling,
            "files": [fa, fb],
            "share_of_ceiling_sibling_free": cross / ceiling}
    doc["script"] = "experiments/v4/c5b_two_role.py"
    out = pathlib.Path(os.environ.get("C5B_OUT", C5 / "C8_TWO_ROLE.json"))
    out.write_text(json.dumps(doc, indent=1))
    print(f"{len(PAIRS)} pairs -> {out}")


if __name__ == "__main__":
    main()
