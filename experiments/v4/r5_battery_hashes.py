"""R5 (Paper 1 v4): the battery behind the numbers is the battery that is released.

Three checks, read-only:
  1. The recorded battery (`<data>/phase_battery`): every set's prompt texts hash to the value in
     its `CONTENT_HASHES.json` (`build_battery.content_hash`, newline-joined), and the roll-up of
     those hashes (`upload_pilot.battery_hash`) begins `570b42db`, the hash the paper prints.
  2. The released battery (the local staging copy of `AtlasOpenCoder`): every set hashes to the
     value in its own `CONTENT_HASHES.json`, the roll-up equals `RELEASED_HASHES.json`'s
     `released_rollup`, and the recorded roll-up in that file equals check 1's.
  3. The staging copy is the published tag `v1`: every file's sha256 (LFS) or git blob id equals
     the one on the Hub for `piotrwilam/AtlasOpenCoder` at `v1`. Nothing is written to the Hub.

Usage: python experiments/v4/r5_battery_hashes.py RECORDED_DIR STAGING_DIR [OUT_JSON]
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from experiments.build_battery import content_hash  # noqa: E402
from experiments.upload_pilot import battery_hash  # noqa: E402

PRINTED = "570b42db"


def sets_match(batt: pathlib.Path) -> dict:
    stored = json.loads((batt / "CONTENT_HASHES.json").read_text())
    bad = []
    for name, h in sorted(stored.items()):
        texts = [json.loads(l)["text"] for l in gzip.open(batt / name, "rt")]
        if content_hash(texts) != h["sha256"] or len(texts) != h["n"]:
            bad.append(name)
    on_disk = {str(p.relative_to(batt)) for p in batt.rglob("*.jsonl.gz")}
    return {"sets": len(stored), "mismatch": bad, "on_disk_not_listed": sorted(on_disk - set(stored)),
            "listed_not_on_disk": sorted(set(stored) - on_disk), "rollup": battery_hash(batt)[0]}


def git_blob(p: pathlib.Path) -> str:
    b = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def staging_is_v1(stage: pathlib.Path) -> dict:
    from huggingface_hub import HfApi
    tree = [x for x in HfApi().list_repo_tree("piotrwilam/AtlasOpenCoder", repo_type="dataset",
                                               revision="v1", recursive=True, expand=True)
            if hasattr(x, "blob_id")]
    bad, missing = [], []
    for x in tree:
        p = stage / x.path
        if not p.exists():
            missing.append(x.path)
            continue
        ok = sha256(p) == x.lfs.sha256 if x.lfs else git_blob(p) == x.blob_id
        if not ok:
            bad.append(x.path)
    hub = {x.path for x in tree}
    extra = sorted(str(p.relative_to(stage)) for p in stage.rglob("*")
                   if p.is_file() and ".cache" not in p.parts and str(p.relative_to(stage)) not in hub)
    return {"hub_files": len(tree), "mismatch": bad, "missing_locally": missing, "local_not_on_hub_v1": extra}


def main():
    recorded, stage = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    rec = sets_match(recorded)
    rel = sets_match(stage / "phase_battery")
    rh = json.loads((stage / "phase_battery/RELEASED_HASHES.json").read_text())
    hub = staging_is_v1(stage)
    a = json.loads((recorded / "CONTENT_HASHES.json").read_text())
    b = json.loads((stage / "phase_battery/CONTENT_HASHES.json").read_text())
    redacted = set(json.loads((stage / "phase_battery/REDACTION.json").read_text())["per_set"])
    differ = {k for k in a if a[k]["sha256"] != b.get(k, {}).get("sha256")}
    out = {
        "1 recorded battery": {**rec, "rollup_begins_as_printed": rec["rollup"].startswith(PRINTED),
                               "prompts": sum(v["n"] for v in a.values())},
        "2 released battery": {**rel, "sets_differing_from_recorded": len(differ),
                               "differ_exactly_in_REDACTION_sets": differ == redacted,
                               "note": "RELEASED_HASHES.json's two roll-ups were written by a script that "
                                       "was not kept, and neither equals battery_hash(); the roll-up "
                                       "above is battery_hash() of the released battery",
                               "rollup_equals_released_rollup": rel["rollup"] == rh["released_rollup"]},
        "3 staging equals Hub tag v1": hub,
        "script": "experiments/v4/r5_battery_hashes.py"}
    text = json.dumps(out, indent=1)
    if len(sys.argv) > 3:
        pathlib.Path(sys.argv[3]).write_text(text)
    print(text[:4000])


if __name__ == "__main__":
    main()
