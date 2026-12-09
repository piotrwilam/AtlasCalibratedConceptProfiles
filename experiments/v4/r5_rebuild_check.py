"""R5 (Paper 1 v4): the battery rebuilds from its stored seeds (Appendix D.3).

Compares a battery rebuilt from scratch with the hashes of the recorded batteries:

    python experiments/build_battery.py --all --allow-mixed --out REBUILT     # Python 3.12, black 26.5.1
    python experiments/v4/r5_rebuild_check.py REBUILT RECORDED_V1 RECORDED_V4 [OUT_JSON]

RECORDED_V1 is `<data>/phase_battery` (sets A, B, C and the controls of both twins, and the first
alternative set A); RECORDED_V4 is `<data>/phase_battery_v4` (the alternative set A as rebuilt
with all eight cores, Appendix A.3). The twins' sets are compared with RECORDED_V1, the
alternative sets with RECORDED_V4. Hashes are `build_battery.content_hash` over each set's texts.
"""
from __future__ import annotations

import json
import pathlib
import platform
import sys


def main():
    rebuilt, v1, v4 = (pathlib.Path(a) for a in sys.argv[1:4])
    r = json.loads((rebuilt / "CONTENT_HASHES.json").read_text())
    a = json.loads((v1 / "CONTENT_HASHES.json").read_text())
    b = json.loads((v4 / "CONTENT_HASHES.json").read_text())
    twins = sorted(k for k in a if not k.startswith("alt/"))
    alt = sorted(b)

    def cmp(keys, ref):
        differ = [k for k in keys if r.get(k, {}).get("sha256") != ref[k]["sha256"]]
        return {"sets": len(keys), "identical": len(keys) - len(differ), "differ": differ}

    out = {"what": "a battery rebuilt from its stored seeds against the recorded hashes",
           "twins_vs_phase_battery": cmp(twins, a),
           "alt_vs_phase_battery_v4": cmp(alt, b),
           "rebuilt_with": {"python_of_this_check": platform.python_version(),
                            "rebuild": "build_battery.py --all --allow-mixed, Python 3.12.13, black 26.5.1 "
                                       "(5 Dec 2026, on the Mac)",
                            "note": "phase_battery_v4 (build_alt_v2.py) was built under Python 3.13; the "
                                    "sets that differ here are built-in names whose prompts depend on "
                                    "the Python version (NOTES section 24)"},
           "script": "experiments/v4/r5_rebuild_check.py"}
    text = json.dumps(out, indent=1)
    if len(sys.argv) > 4:
        pathlib.Path(sys.argv[4]).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
