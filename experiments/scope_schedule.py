r"""The scope key's schedule — A24 / item 102, decided by Cowork on 4 Oct as "D-plus".

**Why this is derived and written down rather than hard-coded.** The scope key is the difference
between a 990 GB record and a 2,011 GB one, and the decision is a *schedule*: which constructs
get it at which references. A per-construct, per-reference condition is exactly the shape of
thing that silently records the wrong set -- every one of Stage 3's nine defects was in
orchestration of this kind -- so the schedule is computed from the battery and the tokeniser,
written to an artefact with the battery's own hash beside it, and read at recording time. A list
in a source file would go stale the next time the battery is rebuilt, and nothing would say so.

**What was decided** (Cowork, 4 Oct; the question CC put was answered, and CC's option D was
corrected in one place):

* The role-or-context reading (register row C3) asks whether a construct's profile depends on
  the scope it sits in. For the 160 constructs beyond the two-use sets this was Cowork's
  addition of 1 Oct and it is a question about the **trained model**; the trajectory is a second
  question nobody has named a prediction for. **Eight references, not four** -- eight gives a
  coarse trajectory if the trained-model answer turns out to be "yes", and eight against four is
  cheap.
* **The statement-initial constructs need the key at all 59 references.** For them the primary
  profile *is* the indented cells: they read `▁for` indented and `for` at module level, two
  vocabulary ids, and the `h` family pools all three scopes into one accumulator. Without the
  key at a reference there is **no primary profile at that reference**. The two-use sets and
  their controls likewise, as D1 already says.

**How the always-keyed set is derived, and why it is not the twelve by name.** A construct needs
the key at every reference exactly when (a) its construct-token piece differs between module and
indented scope, so the pooled `h` accumulator cannot give the indented-only reading, **and**
(b) it is in P₁, so there is an indented-only reading to preserve. Measured on battery
`570b42db`, (a) holds for 24 constructs and (a)+(b) for exactly **twelve** -- the same twelve
that scored 0.6667 under the all-scopes overlap rule. The other twelve of (a) fail the read-site
gate at 0.000-0.537 and have no primary profile to protect. Union with the two-use sets and
controls gives **17**.

    python experiments/scope_schedule.py            -> validation/battery/SCOPE_SCHEDULE.json
    python experiments/scope_schedule.py --all      -> option A: every construct, every reference
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import pathlib
from profilebattery.paths import data_root

D = data_root()
BATT = D / "phase_battery"
OUT = D / "validation/battery/SCOPE_SCHEDULE.json"
#: how many prompts per scope to look at. The piece is deterministic within a scope -- measured
#: 240 of 240 for `For`, `If` and `With` -- so a sample settles it and a full pass would cost
#: ten minutes to learn the same thing.
SAMPLE = 12


def pieces_by_scope(path: pathlib.Path, tok) -> dict[str, str]:
    """The modal construct-token piece in each scope."""
    seen: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        i = r.get("site_construct_token")
        if i is None:
            continue
        sc = r.get("scope", "?")
        if sum(seen[sc].values()) >= SAMPLE:
            continue
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        seen[sc][tok.convert_ids_to_tokens(ids[min(i, len(ids) - 1)])] += 1
    return {sc: c.most_common(1)[0][0] for sc, c in seen.items() if c}


def varies_by_scope(tok) -> list[str]:
    out = []
    for f in sorted((BATT / "twin1").glob("*_A.jsonl.gz")):
        modal = pieces_by_scope(f, tok)
        mod = modal.get("module")
        indented = {s: p for s, p in modal.items() if s != "module"}
        if mod is not None and indented and any(p != mod for p in indented.values()):
            out.append(f.name.split(".")[0].rsplit("_", 1)[0])
    return out


def eight_references(sched: dict) -> list[str]:
    """The eight references at which every construct gets the key.

    **Named by rule, not by taste.** The four checkpoints of D1 are in because they are where the
    per-prompt arms are and so where a scope reading can be cross-checked against prompts. The
    other four are the ends and the quartiles of the pretraining branch, so the coarse trajectory
    spans the record rather than clustering at one end. `untrained` is in because C0.11 forbids
    normalising across the untrained boundary and a reading without it has no null.
    """
    pre = sched["pretrain_steps"]
    refs = sched["reference_set"]
    dense, tail = refs["dense"], refs["tail"]
    quartiles = [tail[len(tail) // 4], tail[len(tail) // 2], tail[3 * len(tail) // 4]]
    want = ["untrained",
            f"pretrain_iter_{dense[0]:07d}",          # 1000, the earliest recorded
            f"pretrain_iter_{dense[-1]:07d}",         # 20000, the end of the dense block
            *[f"pretrain_iter_{s:07d}" for s in quartiles],
            f"pretrain_iter_{pre[-1]:07d}",           # 484865, the last pretraining checkpoint
            f"anneal_iter_{refs['anneal'][-1]:07d}"]  # the end of the annealing branch
    seen, out = set(), []
    for r in want:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="option A: the key on every construct at every reference. Writes the "
                         "same artefact with `mode: all`, so the recorder needs no second path "
                         "and the choice is recorded rather than implied by a flag at run time.")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from profilebattery.generate.twouse import scope_keyed_constructs
    from profilebattery.record.sweep import REPO

    tok = AutoTokenizer.from_pretrained(REPO, revision="pretrain_iter_0008000",
                                        trust_remote_code=True)
    sched = json.loads((D / "validation/schedule/CHECKPOINTS.json").read_text())
    p1 = set(json.loads((D / "validation/battery/SPLIT.json").read_text())["p1"])
    two_use = set(scope_keyed_constructs())

    varies = varies_by_scope(tok)
    needs = sorted((set(varies) & p1) | two_use)
    hashes = json.loads((BATT / "CONTENT_HASHES.json").read_text())
    battery_hash = hashlib.sha256(
        "\n".join(f"{k}:{v['sha256']}" for k, v in sorted(hashes.items())).encode()).hexdigest()

    out = {
        "decision": "A21 decision 1 as amended by A24; Cowork 4 Oct, 'D-plus'",
        "mode": "all" if a.all else "d_plus",
        "battery": str(BATT),
        "battery_prompt_hash": battery_hash,
        "n_sets_hashed": len(hashes),
        "always": sorted({c for c in (BATT / "twin1").glob("*_A.jsonl.gz")
                          for c in [c.name.split(".")[0].rsplit("_", 1)[0]]}) if a.all else needs,
        "always_rule": ("every construct (option A)" if a.all else
                        "construct-token piece differs between module and indented scope AND the "
                        "construct is in P1, union the two-use sets and controls"),
        "varies_by_scope": sorted(varies),
        "varies_but_not_in_p1": sorted(set(varies) - p1),
        "two_use_and_controls": sorted(two_use),
        "references": "all" if a.all else eight_references(sched),
        "references_rule": ("every reference (option A)" if a.all else
                            "D1's four per-prompt checkpoints, the ends of the pretraining and "
                            "annealing branches, and the tail's quartiles"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"mode {out['mode']}")
    print(f"always keyed: {len(out['always'])} constructs")
    if not a.all:
        print(f"  varies by scope {len(varies)}, of those in P1 "
              f"{len(set(varies) & p1)}; two-use and controls {len(two_use)}")
        print(f"  {out['always']}")
        print(f"references for everyone else: {len(out['references'])}")
        print(f"  {out['references']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
