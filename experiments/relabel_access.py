"""Relabel `axes.access` in place, and write a content hash per set.

Two §1 prerequisites in one pass over the battery, because both must leave the prompt
text untouched and the cheapest way to prove that is never to regenerate it.

**Why not rebuild.** The obvious relabel is to re-run the generator: same seeds, same
draws, corrected labels. It does not work. Seeds were derived with
`abs(hash(tuple_of_strings))`, which Python salts per process, so a rebuild produces a
different battery every time — verified: 152 of 152 sets differed, none identical.
`profilebattery/generate/seeds.py` fixes that for future builds, but it cannot recover
the draws this battery was built from. The existing texts are the only copy, which is
also why the content hashes matter.

So the relabel is a pure metadata transform: `access` is a function of the stored
nominal level and the stored scope, and nothing else is touched.

    python experiments/relabel_access.py [--apply]
"""
import argparse
import gzip
import hashlib
import json
import os
import pathlib

from profilebattery.generate.compound import realised_access
from profilebattery.paths import data_root

BATT = data_root() / "battery"


def content_hash(texts) -> str:
    """NUL after each text. **Not the same as `build_battery.content_hash`**, which joins with
    newlines and is what the phase battery's `CONTENT_HASHES.json` holds. This form is the
    pilot battery's. Running this pass over the phase battery would rewrite its hashes in this
    form and silently invalidate the `prompt_sha256` of every reference already recorded.
    """
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    hashes, changed, scanned = {}, 0, 0
    for path in sorted(BATT.rglob("*.jsonl.gz")):
        rows = [json.loads(line) for line in gzip.open(path, "rt")]
        before = [r["text"] for r in rows]
        n_fixed = 0
        for r in rows:
            axes = r.get("axes") or {}
            if "access" not in axes:
                continue
            want = realised_access(axes["access"], r.get("scope"))
            if want != axes["access"]:
                axes["access"] = want
                n_fixed += 1
        rel = str(path.relative_to(BATT))
        hashes[rel] = {"sha256": content_hash(before), "n": len(rows),
                       "relabelled": n_fixed}
        scanned += 1
        changed += n_fixed
        if n_fixed:
            print(f"  {rel:<34} {n_fixed:>4} of {len(rows)} relabelled")
        if args.apply and n_fixed:
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            after = [json.loads(l)["text"] for l in gzip.open(tmp, "rt")]
            if content_hash(after) != hashes[rel]["sha256"]:
                tmp.unlink()
                raise SystemExit(f"ABORT: {rel} text hash changed; nothing written")
            tmp.replace(path)

    print(f"\n{scanned} sets scanned, {changed} prompts relabelled")
    if args.apply:
        out = BATT / "CONTENT_HASHES.json"
        out.write_text(json.dumps(hashes, indent=2))
        print(f"wrote {out}")
        print("every rewritten set verified text-identical before replacing the original")
    else:
        print("report only; pass --apply to write")


if __name__ == "__main__":
    main()
