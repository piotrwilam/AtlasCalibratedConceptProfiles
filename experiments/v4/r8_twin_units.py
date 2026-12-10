"""R8 (Paper 1 v4): the twin unit of every construct that is read, at every reference.

The twin unit (§4.2, Appendix A.6) is the distance between the two twins' profiles,
‖a − b‖ divided by the mean of ‖a‖ and ‖b‖, over all 24 layers. It is the scale in which every
difference between two profiles is stated, so a reader of the released profiles or carrier sets
needs it for each construct and reference.

Computed from the released profile files alone (`r8_release_profiles.py`): `concept` of twin 1
against `concept` of twin 2, and for the twelve constructs read on indented prompts
`concept_indented` of both. No model, no record.

    PYTHONPATH=. python experiments/v4/r8_twin_units.py DATASET_DIR [OUT_CSV] [V1_DIR]
        -> DATASET_DIR/validation/paper1_v4/release/TWIN_UNITS_v4.csv
           (columns: construct, reference, array, twin_unit, cosine)

V1_DIR is only for a tree that holds the additions of v2 apart from v1: the one profile file of
v1 (`pretrain_iter_0484865/twin1/For.npz`) is then read from there. A clone of the dataset needs
no third argument.
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

TWELVE = ("Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With")
SUFFIX = "__builtin"


def main():
    root = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else (
        root / "validation/paper1_v4/release/TWIN_UNITS_v4.csv")
    v1 = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None
    rows = []
    for ref_dir in sorted(p for p in (root / "profiles").iterdir() if p.is_dir()):
        for f2 in sorted((ref_dir / "twin2").glob("*.npz")):
            f1 = ref_dir / "twin1" / f2.name
            if not f1.exists() and v1 is not None:
                f1 = v1 / "profiles" / ref_dir.name / "twin1" / f2.name
            if not f1.exists():
                raise SystemExit(f"twin 1 is missing for {ref_dir.name}/{f2.name}")
            c = f1.stem[:-len(SUFFIX)] if f1.stem.endswith(SUFFIX) else f1.stem
            key = "concept_indented" if c in TWELVE else "concept"
            with np.load(f1) as z1, np.load(f2) as z2:
                a = z1[key].astype(np.float64).ravel()
                b = z2[key].astype(np.float64).ravel()
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            rows.append({"construct": c, "reference": ref_dir.name, "array": key,
                         "twin_unit": f"{np.linalg.norm(a - b) / ((na + nb) / 2):.6f}",
                         "cosine": f"{float(a @ b / (na * nb)):.6f}"})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["construct", "reference", "array", "twin_unit", "cosine"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows, {len({r['reference'] for r in rows})} references -> {out}")


if __name__ == "__main__":
    main()
