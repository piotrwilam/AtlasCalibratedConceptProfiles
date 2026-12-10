"""Companion-share table per A set, with the A-minus-B difference.

    python experiments/audit_companions.py -> <data>/probe/companions.json
"""

import itertools
import json
import os
import pathlib

import numpy as np

from profilebattery.generate.assemble import assemble, assemble_b
from profilebattery.generate.audit import audit, present
from profilebattery.generate.bpool import build_b_cores
from profilebattery.generate.compound import SPECS, build_cores
from profilebattery.generate.calibrated_menu import default_menu
from profilebattery.generate.menu import DOMAINS, SCOPES, Cell
from profilebattery.paths import data_root

OUT = data_root() / "probe"
TOKENS = {"For": "for", "While": "while", "If": "if", "With": "with", "Try": "try",
          "FunctionDef": "def", "ClassDef": "class", "Match": "match"}
N_CORES = 8
CELLS = [Cell(d, s, p, 0) for d, s, p in itertools.product(DOMAINS, SCOPES, (0, 1, 2))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    menu = default_menu()
    rec = {}
    for construct, token in TOKENS.items():
        cores = build_cores(construct, N_CORES, np.random.default_rng(11))
        a_texts, per_core = [], []
        for core in cores:
            seen = set()
            for cell in CELLS:
                p = assemble(core, menu, cell, seed=abs(hash((core.core_id, cell.key()))) % 2**31)
                a_texts.append((p.text, p.body_start))
                seen |= present(p.text, construct, p.body_start)
            per_core.append(seen)
        b_texts = []
        for bc in build_b_cores(construct, token, 8, np.random.default_rng(5)):
            for cell in CELLS:
                p = assemble_b(bc, token, menu, cell,
                               seed=abs(hash((bc.core_id, cell.key()))) % 2**31)
                if p.valid:
                    b_texts.append((p.text, p.body_start))
        shares = audit(construct, a_texts, b_texts, per_core)
        rec[construct] = {
            "n_a": len(a_texts), "n_b": len(b_texts),
            "shares": [{"companion": s.companion, "cores": f"{s.a_cores}/{s.n_cores}",
                        "core_share": round(s.core_share, 3),
                        "a": round(s.a_prompts, 3), "b": round(s.b_prompts, 3),
                        "diff": round(s.diff, 3)} for s in shares],
        }
        print(f"\n=== {construct}  (A n={len(a_texts)}, B n={len(b_texts)}) ===")
        print(f"  {'companion':14} {'cores':>7} {'A':>6} {'B':>6} {'A-B':>7}")
        for s in shares[:9]:
            flag = "  <-- asymmetric" if abs(s.diff) > 0.5 else ""
            print(f"  {s.companion:14} {s.a_cores:>3}/{s.n_cores:<3} {s.a_prompts:6.2f} "
                  f"{s.b_prompts:6.2f} {s.diff:+7.2f}{flag}")
    (OUT / "companions.json").write_text(json.dumps(rec, indent=2))
    print(f"\nwrote {OUT / 'companions.json'}")


if __name__ == "__main__":
    main()

