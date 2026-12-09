"""C22 (Paper 1 v4, audit Q2): check 6 (Table B.2; Table B.3 until draft 0.80) on the 480 indented prompts.

`check6_companions.py` counts companion shares over all 720 prompts of each set. Under D14 six of
its eight constructs (For, If, Match, Try, While, With) are read on their indented prompts, so
the shares are counted again over the prompts of the indented scopes only, in set A and in
set B alike, by the same code (its `read` is narrowed; nothing else changes). ClassDef and
FunctionDef are not among the twelve and keep their 720.

Writes $ATLAS_DATA/validation/paper1_v4/c22/CHECK6_COMPANIONS.{json,csv} (the eight of Table B.2);
with `--all-p1`, the same for all 169 constructs that are read, to c22/all_p1/. `--out DIR` writes
elsewhere.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import experiments.check6_companions as C6  # noqa: E402
from profilebattery.profiles.scoped import INDENTED  # noqa: E402

TWELVE = {"Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With"}


def main() -> None:
    plain = C6.read

    def read_indented(path):
        rows = plain(path)
        construct = pathlib.Path(path).name.rsplit("_", 1)[0]
        return [r for r in rows if r.get("scope") in INDENTED] if construct in TWELVE else rows

    C6.read = read_indented
    C6.OUT = C6.D / "validation/paper1_v4/c22"
    if "--all-p1" in sys.argv:
        # every construct that is read (the 169 of SPLIT.json's p1), for F.1 row 8 and B.3's
        # "all 169"; the eight of Table B.2 are among them
        import json
        C6.EIGHT = tuple(sorted(json.loads((C6.D / "validation/battery/SPLIT.json").read_text())["p1"]))
        C6.OUT = C6.OUT / "all_p1"
    if "--out" in sys.argv:
        C6.OUT = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
    C6.OUT.mkdir(parents=True, exist_ok=True)
    C6.main()
    if "--all-p1" in sys.argv:
        out = C6.OUT / "CHECK6_COMPANIONS.json"
        doc = json.loads(out.read_text())
        doc["what"] = ("check 6's companion asymmetry recomputed on the stored battery, for all 169 "
                       "constructs that are read (the twelve on their indented prompts); written by "
                       "experiments/v4/c22_check6_indented.py --all-p1")
        out.write_text(json.dumps(doc, indent=1, default=float))


if __name__ == "__main__":
    main()
