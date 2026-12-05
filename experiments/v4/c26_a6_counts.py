"""C26 (Paper 1 v4, D20 item 5): the two counts of Appendix A.6 with the twelve on indented prompts.

(1) "The standardised norm rises for 144 of 169 constructs while the raw norm falls for 148":
    `r2_owed.py` (CURVE2_FORMS_pretrain.json), twin 1, the norm of the profile over all 147,456
    entries at the first pretraining checkpoint (4.19 B) against the end; raw = ||A_raw - B_raw||,
    standardised = ||A_mean - B_mean||. For the twelve this is redone on their 480 indented prompts:
    the standardised norms from C18's `norms/` (per-layer norms of concept_indented), the raw
    norms from the per-scope accumulators (`scoped`, raw_mean). The other 157 keep r2_owed's.
(2) "Excluding the last layer moves the layer of largest response for 41% of constructs": no file
    computing it was found. Recomputed by its definition: the argmax over layers of the per-layer
    norm of the profile, with and without layer 23, at the end of pretraining, over P1; released
    norms from `validation/carriers/VERDICT_LAYERS.json`, the twelve from C18's indented norms.

Writes $ATLAS_DATA/validation/paper1_v4/c26/A6_COUNTS.json.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from profilebattery.profiles.scoped import INDENTED, scoped  # noqa: E402
from profilebattery.profiles.yardstick import Yardstick  # noqa: E402
from profilebattery.paths import data_root, dataset_repo

REPO = dataset_repo()
D = data_root()
V = D / "validation"
OUT = V / "paper1_v4/c26"
TMP = pathlib.Path(os.environ.get("PB_SCRATCH", tempfile.gettempdir())) / "c26dl"
TWELVE = ("Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With")
FIRST, LAST = "pretrain_iter_0001000", "pretrain_iter_0484865"


def fetch(ref, name):
    from huggingface_hub import hf_hub_download
    return pathlib.Path(hf_hub_download(REPO, f"record/{ref}/{name}", repo_type="dataset",
                                        local_dir=str(TMP)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = set(json.loads((V / "battery/SPLIT.json").read_text())["p1"])
    st = lambda c: c.removesuffix("__builtin")
    dirs = json.loads((V / "r2/owed/CURVE2_FORMS_pretrain.json").read_text())["directions"]
    new = {}
    for c in TWELVE:
        e = {}
        for ref in (FIRST, LAST):
            ys = Yardstick.from_npz(fetch(ref, "twin1__C_cells.npz"))
            paths = {k: fetch(ref, f"twin1__{c}_{k}_acc.npz") for k in "AB"}
            a = scoped(np.load(paths["A"]), ys, c, "A", INDENTED)
            b = scoped(np.load(paths["B"]), ys, c, "B", INDENTED)
            e[ref] = {"raw": float(np.linalg.norm(a.raw_mean - b.raw_mean)),
                      "standardised": float(np.linalg.norm(a.mean - b.mean))}
            for p in paths.values():
                p.unlink(missing_ok=True)
        # control: the standardised norm against C18's stored indented norms
        n18 = json.loads((V / f"paper1_v4/c18/norms/{LAST}.json").read_text())["norms"][f"twin1/{c}"]["indented"]
        e["control_standardised_vs_c18"] = e[LAST]["standardised"] - float(np.sqrt(np.sum(np.square(n18))))
        e["raw"] = "rose" if e[LAST]["raw"] > e[FIRST]["raw"] else "fell"
        e["standardised"] = "rose" if e[LAST]["standardised"] > e[FIRST]["standardised"] else "fell"
        new[c] = e
        print(f"  {c:11} raw {e['raw']:4}  standardised {e['standardised']:4}  (released {dirs[c]['raw']}/{dirs[c]['standardised']}; control {e['control_standardised_vs_c18']:.2e})", flush=True)
    d4 = {c: dict(v) for c, v in dirs.items()}
    for c, e in new.items():
        d4[c] = {"raw": e["raw"], "standardised": e["standardised"]}

    def count(d):
        pop = [c for c in d if st(c) in p1]
        return {"n": len(pop), "raw_fell": sum(d[c]["raw"] == "fell" for c in pop),
                "standardised_rose": sum(d[c]["standardised"] == "rose" for c in pop)}

    vl = json.loads((V / "carriers/VERDICT_LAYERS.json").read_text())["layer_norms"]
    n18 = json.loads((V / f"paper1_v4/c18/norms/{LAST}.json").read_text())["norms"]
    vl4 = dict(vl)
    for c in TWELVE:
        vl4[c] = n18[f"twin1/{c}"]["indented"]

    def moved(ln):
        pop = [c for c in ln if st(c) in p1]
        m = [c for c in pop if int(np.argmax(ln[c])) != int(np.argmax(ln[c][:23]))]
        return {"n": len(pop), "moved": len(m), "share": len(m) / len(pop)}

    doc = {"what": "Appendix A.6's two counts with the twelve on 480 indented prompts",
           "norm_directions": {"released": count(dirs), "v4": count(d4), "twelve": new,
                               "definition": "twin 1, norm over all entries, 4.19 B against the end (r2_owed)"},
           "last_layer_excluded": {"released_final_P1": moved(vl), "v4_final_P1": moved(vl4),
                                   "definition": "argmax over layers of the per-layer profile norm, "
                                                 "with and without layer 23, at the end of pretraining",
                                   "note": "the draft's 41% was not reproduced by this definition; no file "
                                           "computing it was found"},
           "script": "experiments/v4/c26_a6_counts.py"}
    (OUT / "A6_COUNTS.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc["norm_directions"][k] for k in ("released", "v4")}), json.dumps(doc["last_layer_excluded"]["v4_final_P1"]))


if __name__ == "__main__":
    main()
