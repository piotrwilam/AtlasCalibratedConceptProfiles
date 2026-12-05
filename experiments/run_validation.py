"""Run the validation suite for one reference and emit the licence table — §6, §10.

    python experiments/run_validation.py --reference untrained

Every sensitivity is reported in twin units, and every cosine carries its disattenuated value
and the pure-noise expectation. Checks that cannot run against the available references say so
by name rather than being silently omitted: a licence table with a missing row is a different
document from one with a row that says "not run".
"""

import argparse
import gzip
import json
import os
import pathlib
import re
import time

import numpy as np

from profilebattery.profiles.profile import build, core_bootstrap, from_accumulators, recorder_order
from profilebattery.profiles.layers import home_layers, verdict_layer
from profilebattery.profiles.yardstick import Yardstick
from profilebattery.record.remote import RecordStore
from profilebattery.validation.checks import (adjacent, calibration,
                                              null_scrambled,
                                              companion_leakage,
                                              convergence, eps_sensitivity,
                                              length_sensitivity, nu_sensitivity,
                                              null_split_half, twins)
from profilebattery.paths import data_root, dataset_repo

#: Where the record is, if it is here at all. `PB_RECORD_DIR` is honoured because the recorder
#: honours it -- the two disagreeing is how `run_validation` came to look on the shared Drive
#: for a record that was written to `/content/record`. Where it is not here, `--repo` reads it
#: from the dataset; see `profilebattery/record/remote.py` for why that is now the normal case.
REC = pathlib.Path(os.environ["PB_RECORD_DIR"]) if "PB_RECORD_DIR" in os.environ else data_root() / "record"
#: Where the derived profiles are. **`PB_PROFILES_DIR` overrides it**, because the sweep's
#: profiles are written by item 52 into the dataset and fetched to wherever a runtime has room,
#: while this default holds the *pilot's* eight references. Without the override, check 9 on a
#: sweep pair looks for profiles in a directory that holds a different study's and finds none.
PROF = pathlib.Path(os.environ["PB_PROFILES_DIR"]) if "PB_PROFILES_DIR" in os.environ else data_root() / "profiles"
#: **The phase battery, and verified against the record rather than assumed.** This read
#: `$ATLAS_DATA/battery` -- the *pilot*, 30 constructs -- while the record it licences
#: was made from `phase_battery`'s 188. It printed "188 constructs", silently skipped 158 whose
#: prompt files were absent, and for the other 30 paired the phase battery's activations with
#: the pilot battery's prompt rows. Third instance of this confusion in the project, and the
#: first two were caught by a set count rather than by anything comparing the artefacts.
BATT = pathlib.Path(os.environ["PB_BATTERY"]) if "PB_BATTERY" in os.environ else data_root() / "phase_battery"
#: Where SUITE.json is written. **`PB_VALIDATION_DIR` overrides it, and the entry-point smoke
#: test must set it.** That test runs `main` for real against the local record -- which is the
#: only way to catch the class of defect it exists for -- and so wrote a one-construct
#: pilot-battery suite over `validation/untrained/SUITE.json` on every `pytest` run, silently,
#: for two days. The same mistake as the PROGRESS file a test left in the real data directory
#: on 5 Oct: a test that exercises the real entry point must still be told where to put its
#: output, because the default is a real artefact.
OUT = pathlib.Path(os.environ["PB_VALIDATION_DIR"]) if "PB_VALIDATION_DIR" in os.environ else data_root() / "validation"

#: which checks need what, so an unavailable one is named rather than dropped
REQUIRES = {
    "1 twins": "twin1 and twin2 recorded for this reference",
    "2 convergence": "per-prompt vectors at the primary site",  # PER_PROMPT
    "3 length": "three padding levels within a set",  # PER_PROMPT
    # A28: the natural arm was never built for the phase battery, so the licence is the
    # designed arm only. The old text claimed both and the table reported `run` on 188.
    "4 nu": "the alternative-menu arm recorded (A28: the natural arm is not licensed)",
    "5 second model": "the whole pipeline on Qwen2.5-Coder — not started",
    "6 calibration": "check 1",
    "7 null": "three flavours: scrambled, split-half, untrained reference",
    "8 eps": "profiles at three floors (computed in §5)",
    "9 adjacent": "two adjacent TRAINED checkpoints",
    "10 leakage": "the companion asymmetry table",
}


#: checks that read individual prompts and so cannot be served by accumulators
PER_PROMPT_CHECKS = ("2 convergence", "3 length", "7a null_scrambled",
                     "7b null_split_half")


def verify_battery(battery: pathlib.Path, manifest: dict,
                   sample: int = 12) -> tuple[int, list[str]]:
    """(hashes checked, mismatches) — is this the battery the record was made from?

    `run_sweep` writes each set's prompt-file hash into the manifest as `prompt_sha256`, and
    that is the only link between a record and the texts behind it. Comparing a sample of them
    catches the failure of 4 Oct exactly: `run_validation` read the *pilot* battery's 30
    constructs while licensing a record made from the phase battery's 188, so it paired one
    build's activations with another's prompt rows.

    **Returning zero checks is not the same as passing.** The caller must treat it as a refusal;
    the first version of this guard printed "matches the record on 0 prompt hashes" and licensed
    the wrong battery anyway, which is the same shape as `run_colab`'s watched gate returning
    ok=True on every reference because `run_sweep` wrote no watched numbers.

    **The hash is over the prompt *texts*, not over the file.** `build_battery` says so where it
    writes `CONTENT_HASHES.json`: "one hash over each set's prompt texts, which is what the
    record is of". The first version here hashed the gzip bytes, which embed a timestamp and so
    differ between two writes of identical content -- it reported *every* set as a mismatch and
    told Piotr his battery was the wrong one. That all 856 mismatched was the clue: a different
    build would have agreed on at least some.
    """
    import gzip as _gzip

    # **Imported, not reimplemented.** There are two `content_hash` functions in this
    # repository and `build_battery`'s docstring claims they are the same function. They are
    # not: `build_battery` joins the texts with newlines, `relabel_access` appends a NUL after
    # each. Reimplementing the NUL form here reported all 964 sets of a perfectly good battery
    # as mismatching and told Piotr his battery was the wrong one. The phase battery's hashes
    # were written by `build_battery`, so that is the function, and importing it is the only
    # way to keep this from drifting again.
    from experiments.build_battery import content_hash

    checked, bad = 0, []
    for name, entry in sorted((manifest.get("sets") or {}).items()):
        want = entry.get("prompt_sha256")
        if not want or "__" not in name:
            continue
        twin, stem = name.split("__", 1)
        f = battery / twin / f"{stem}.jsonl.gz"
        if not f.exists():
            bad.append(f"{name}: no prompt file at {f}")
        else:
            try:
                texts = [json.loads(line)["text"] for line in _gzip.open(f, "rt")]
            except (OSError, ValueError, KeyError) as e:
                bad.append(f"{name}: cannot read prompts ({type(e).__name__})")
                checked += 1
                continue
            got = content_hash(texts)
            if got != want:
                bad.append(f"{name}: prompt texts hash {got[:12]}, record says {want[:12]}")
        checked += 1
        if checked >= sample:
            break
    return checked, bad


def load(ref, twin, construct, kind, store=None):
    """(per-prompt array or None, prompt rows or None, accumulators or None).

    The per-prompt array is the expensive half of the record — 59% of it — and the
    storage rule keeps it at one reference, not all five. Its absence is not a failure:
    seven of the ten checks read a built `Profile`, which `from_accumulators` supplies
    from the per-core, per-cell accumulators. Only the three in PER_PROMPT_CHECKS need
    individual prompts, and where they cannot run they are named in the licence table
    rather than silently omitted.
    """
    name = f"{twin}__{construct}_{kind}"
    batt = BATT / twin / f"{construct}_{kind}.jsonl.gz"
    if not batt.exists():
        return None, None, None
    # in the order the per-prompt arrays hold them, not the jsonl's
    rows = recorder_order([json.loads(l) for l in gzip.open(batt, "rt")])
    # An accumulator-only reference (DECIDED 6) still has a shard, but an empty one —
    # run_sweep writes a zero-row array so a loader finds a file and not a gap. Treating
    # that as "present" hands build() nothing to standardise, which is the crash this
    # guard replaces.
    #
    # **The manifest is consulted before the shard is fetched.** A set in P1 but outside the
    # 32-construct hidden subset has an empty `primary` beside a 77 MB `primary_resid`, so
    # opening it to find nothing would move 52 GB across the 671 such sets.
    primary = None
    n_rows = store.per_prompt_rows(name) if store else -1
    if n_rows != 0:
        shard = store.path(f"{name}.npz") if store else (
            REC / ref / f"{name}.npz" if (REC / ref / f"{name}.npz").exists() else None)
        if shard is not None:
            arr = np.load(shard)["primary"]
            primary = arr if arr.shape[0] else None
    acc_path = store.path(f"{name}_acc.npz") if store else (
        REC / ref / f"{name}_acc.npz" if (REC / ref / f"{name}_acc.npz").exists() else None)
    acc = np.load(acc_path) if acc_path is not None else None
    return primary, rows, acc


def profile_of(primary, rows, acc, ys, construct, kind):
    """The per-prompt route where it exists, the accumulator route otherwise."""
    if primary is not None:
        return build(primary, rows, ys, construct, kind)
    if acc is not None:
        return from_accumulators(acc, ys, construct, kind, stream="h")
    return None


def not_run(check: str, why: str) -> dict:
    """What a check records when it could not run.

    **The alternative is silence, and silence reads as a pass.** Three of 6 October's defects
    had this shape: an absent input left no trace, so a check that never ran was reported as
    run -- check 9 skipped on two conditions with no `else`, check 10 defaulted to an artefact
    that was the wrong one, and check 4's natural arm vanished from every entry while the
    licence block still said `run` on 188 constructs. A suite that cannot distinguish "ran and
    found nothing" from "could not run" cannot support a licence.
    """
    return {"check": check, "outcome": "NOT RUN", "why": why}


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--max-constructs", type=int, default=None)
    ap.add_argument("--companions", default=None,
                    help="the companion asymmetry table check 10 reads. Defaults to the "
                         "repository's phase-era table (42 constructs), falling back to the "
                         "shared drive's pilot one (8). Named explicitly when a different "
                         "build's table is wanted.")
    ap.add_argument("--previous", default=None,
                    help="the adjacent earlier reference, for check 9")
    ap.add_argument("--unverified-battery", action="store_true",
                    help="proceed when the record's manifest carries no prompt hashes to "
                         "check the battery against, as the pilot's does not. Name --battery "
                         "explicitly when using this.")
    ap.add_argument("--battery", default=None,
                    help="battery directory; defaults to phase_battery. It is checked against "
                         "the record's own per-set prompt hashes, so a mismatch stops the run "
                         "rather than producing a licence table for the wrong prompts.")
    ap.add_argument("--repo", default=dataset_repo(),
                    help="HuggingFace DATASET holding the record. Used for whatever is not on "
                         "local disk, which since 4 Oct is normally all of it: the recorder "
                         "frees each reference once it is safely upstream. Pass '' to require "
                         "local files and fail loudly if they are absent.")
    args = ap.parse_args()
    from profilebattery.record.store import require_record_dir
    require_record_dir(REC)   # after parsing, so --help still works (A50/A51)

    global BATT
    if args.battery:
        BATT = pathlib.Path(os.path.expanduser(args.battery))
    store = RecordStore(REC, args.reference, args.repo or None)
    ys_path = store.path("twin1__C_cells.npz")
    if ys_path is None:
        raise SystemExit(
            f"no yardstick for {args.reference}: twin1__C_cells.npz is neither in "
            f"{REC / args.reference} nor in {args.repo or '(no repo given)'}. The record now "
            f"lives in the dataset; pass --repo, or set PB_RECORD_DIR to a local copy.")
    ys1 = Yardstick.from_npz(ys_path)

    # check 10 reads the pre-run companion table; it is an artefact of §3, not the sweep.
    #
    # **It needs `probe/companions.json`, and only that file will do.** On 6 Oct the closure
    # run reported check 10 as `NOT RUN, 0 constructs` and the message said only "requires:
    # the companion asymmetry table" — indistinguishable from "the table is there and none of
    # your constructs are in it". The cause was that the file is on the laptop and not on the
    # shared drive the Colab job mounts.
    #
    # `archive/calibration_phase/companions.json` is in the repository and has 42 constructs
    # against this file's 8, which makes it look like a better default. **It is a different
    # artefact**: raw co-occurrence counts, `{construct: {companion: count}}`, where check 10
    # reads `comp[c]["shares"]` as `[{"companion": ..., "diff": ...}, ...]` — the per-core
    # asymmetry, not the counts it was derived from. Defaulting to it would have raised
    # KeyError on the first scope-keyed construct. The shape is checked below rather than
    # assumed, because the two files differ by structure and not by name.
    comp_path = pathlib.Path(os.path.expanduser(args.companions)) if args.companions else \
        data_root() / "probe/companions.json"
    comp = json.loads(comp_path.read_text()) if comp_path.exists() else {}
    bad_shape = [c for c, v in comp.items()
                 if not isinstance(v, dict) or "shares" not in v][:3]
    if not comp:
        print(f"check 10: NO companion table at {comp_path} — the check will not run. It is "
              f"an artefact of the §3 probe; put it on the shared drive, or name one with "
              f"--companions.", flush=True)
    elif bad_shape:
        raise SystemExit(
            f"check 10: {comp_path} is the wrong artefact. Entries {bad_shape} carry no "
            f"'shares' key, so this is the raw co-occurrence table and not the per-core "
            f"asymmetry the check reads. `archive/calibration_phase/companions.json` has "
            f"this shape; `probe/companions.json` has the right one.")
    else:
        print(f"check 10: companion table {comp_path} — {len(comp)} constructs", flush=True)
    homes = home_layers()

    checked, bad = verify_battery(BATT, store.manifest())
    if bad:
        raise SystemExit(
            f"the battery at {BATT} is not the one {args.reference} was recorded from:\n  "
            + "\n  ".join(bad[:5])
            + "\n\nPass --battery, or set PB_BATTERY. A licence table computed against the "
              "wrong prompts is worse than none.")
    if not checked:
        if not args.unverified_battery:
            raise SystemExit(
                f"{args.reference}'s manifest carries no `prompt_sha256`, so the battery at "
                f"{BATT} cannot be verified against the record. Records written before 2 Oct "
                f"(the pilot's) are like this. Pass --unverified-battery to proceed anyway, "
                f"and name the battery explicitly with --battery when you do.")
        print(f"WARNING: battery {BATT} is NOT verified against the record — the manifest "
              f"carries no prompt hashes and --unverified-battery was given", flush=True)
    else:
        print(f"battery {BATT} matches the record on {checked} prompt hashes")

    ys2_path = store.path("twin2__C_cells.npz")
    ys2 = Yardstick.from_npz(ys2_path) if ys2_path is not None else None

    # from the manifest, not a directory glob: the directory is empty on a freed reference
    # `split("__", 1)`, as `run_sweep` does it. Without the maxsplit, a set named
    # `twin1__dict__builtin_A` yields the construct `dict`, whose prompt file does not exist --
    # the file is `dict__builtin_A.jsonl.gz`, named that way because macOS folds case and
    # `dict_A` and `Dict_A` are one file. The five case-colliding builtins (`dict`, `list`,
    # `set`, `slice`, `tuple`) were therefore the five constructs reported as unlicensed on
    # 4 Oct, and `tuple` is in the per-prompt subset, which is why 31 of 32 took that route.
    constructs = sorted({n.split("__", 1)[1].rsplit("_", 1)[0] for n in store.sets()
                         if n.startswith("twin1__") and n.endswith("_A")})
    if args.max_constructs:
        constructs = constructs[: args.max_constructs]
    if comp:
        # the figure that tells `NOT RUN, 0 constructs` apart from a missing file: the table
        # is present and this is how much of it bears on what is being licensed
        print(f"check 10: {len(set(comp) & set(constructs))} of the companion table's "
              f"{len(comp)} constructs are in the {len(constructs)} being licensed", flush=True)
    print(f"reference {args.reference}: {len(constructs)} constructs, "
          f"twin2 yardstick {'present' if ys2 else 'MISSING'}")

    # **Everything this run will open, fetched in one parallel pass.** Serially it was 4-20 MB/s
    # a file against the 115 MB/s the same connection uploads at. The manifest decides which
    # shards are worth asking for at all: a set whose `shape[0]` is 0 holds an empty `primary`
    # beside a 77 MB `primary_resid`, and there are 671 of those.
    want = []
    for c in constructs:
        for twin, kind in (("twin1", "A"), ("twin1", "B"), ("twin2", "A"), ("alt", "A")):
            name = f"{twin}__{c}_{kind}"
            want.append(f"{name}_acc.npz")
            if store.per_prompt_rows(name) != 0:
                want.append(f"{name}.npz")
    store.prefetch(want)
    print(flush=True)

    rows, t0 = {}, time.time()
    n_per_prompt = 0
    skipped: list[str] = []
    for c in constructs:
        p1, r1, acc1 = load(args.reference, "twin1", c, "A", store)
        a1 = profile_of(p1, r1, acc1, ys1, c, "A")
        if a1 is None:
            # **named, not skipped.** `continue` alone is how 158 of 188 constructs vanished
            # from a licence table that still said "188 constructs" at the top.
            skipped.append(c)
            continue
        entry = {"n": a1.n, "cores": len(a1.core_means),
                 "source": "per-prompt" if p1 is not None else "accumulators"}
        if p1 is not None:
            n_per_prompt += 1
            entry["2 convergence"] = convergence(p1, r1, ys1, c)
            entry["3 length"] = length_sensitivity(p1, r1, ys1, c)
            entry["7b null_split_half"] = null_split_half(p1, r1, ys1, c, n_rep=8)

        pb, rb, accb = load(args.reference, "twin1", c, "B", store)
        b1 = profile_of(pb, rb, accb, ys1, c, "B")
        if b1 is not None:
            entry["n_b"] = b1.n

        if p1 is not None and pb is not None:
            entry["7a null_scrambled"] = null_scrambled(p1, r1, pb, rb, ys1, c, n_rep=8)

        p2, r2, acc2 = load(args.reference, "twin2", c, "A", store)
        a2 = profile_of(p2, r2, acc2, ys2, c, "A") if ys2 is not None else None
        if a2 is not None:
            t = twins(a1, a2)
            entry["1 twins"] = t
            entry["6 calibration"] = calibration(
                a1, a2, core_bootstrap(a1, 200), core_bootstrap(a2, 200))
            twin_dist = t["median_distance"]

            # check 8 — rebuild against the same C cells at each floor. Yardstick holds
            # the cells, so only eps changes; nothing is re-read from disk.
            def at(eps, _p=p1, _r=r1, _a=acc1, _c=c):
                return profile_of(_p, _r, _a, Yardstick(ys1.cells, eps=eps), _c, "A")
            entry["8 eps"] = eps_sensitivity(at, twin_dist)

            # check 10 — the measured counterpart of the pre-run companion cap, read on
            # the concept profile A-B rather than on A
            if c in comp and b1 is not None:
                entry["10 leakage"] = companion_leakage(
                    a1.mean - b1.mean,
                    {r["companion"]: r["diff"] for r in comp[c]["shares"]}, layer=12)

            # check 9 — one step between adjacent checkpoints, against the noise floor
            #
            # **Both branches say why they did not run.** Until 8 Oct this was two bare `if`s
            # with no `else`, so absent profiles produced no `9 adjacent` key at all --
            # indistinguishable from a check that ran and found nothing. That is how CC came
            # to add a notebook cell which would have fetched 28 GB, recomputed 188 constructs
            # and printed `check 9: None`, and it is the defect `TODO-Settle` S1 requires fixed
            # before the check is trusted. A check that cannot run must say so in the suite.
            if args.previous:
                prev = PROF / args.previous / "twin1" / f"{c}.npz"
                here = PROF / args.reference / "twin1" / f"{c}.npz"
                missing = [str(q) for q in (prev, here) if not q.exists()]
                if missing:
                    entry["9 adjacent"] = not_run(
                        "adjacent", f"derived profiles absent: {', '.join(missing)}. "
                        f"Item 52 writes these; check 9 reads them and cannot be computed "
                        f"from the record alone.")
                else:
                    pz, hz = np.load(prev), np.load(here)
                    absent = [n for n, z in (("previous", pz), ("reference", hz))
                              if "concept" not in z]
                    if absent:
                        entry["9 adjacent"] = not_run(
                            "adjacent", f"no `concept` array in the {' and '.join(absent)} "
                            f"profile; the file exists but was written without it.")
                    else:
                        # the layer the verdict is read at, not the middle of the
                        # stack: smoothness has to be checked where the date is taken
                        vl = verdict_layer(c, homes)
                        entry["9 adjacent"] = adjacent(
                            hz["concept"], pz["concept"], twin_dist, layer=vl)

            # check 4 — both arms, and **the arm that produced nothing says so**. The phase
            # battery has no `natural/`: `build_natural.py` writes to the pilot battery's path,
            # hard-coded, so the step was never run for the phase build. Until 8 Oct the arm
            # simply vanished from the entry, and the licence block went on reporting check 4
            # as `run` on 188 constructs (found by item 115; Stage 3 report §2.6).
            for label, sub in (("alt", "alt"), ("natural", "natural")):
                pa, ra, acca = load(args.reference, sub, c, "A", store)
                other = profile_of(pa, ra, acca, ys1, c, "A")
                if other is None:
                    entry.setdefault("4 nu", []).append(not_run(
                        f"nu:{label}", f"no readable `{sub}` set for this construct in "
                        f"{args.reference}; the arm was not recorded."))
                    continue
                entry.setdefault("4 nu", []).append(
                    nu_sensitivity(a1, other, label, twin_dist))
        rows[c] = entry
        msg = f"  {c:16} n={a1.n:4} {entry['source']:12}"
        if "1 twins" in entry:
            msg += (f"  twin cos {entry['1 twins']['median_cosine']:.3f}"
                    f" (dis {entry['1 twins']['median_disattenuated']:.3f})")
        if "3 length" in entry:
            msg += f"  length-flagged {entry['3 length'].get('flagged_share', float('nan')):.3f}"
        print(msg, flush=True)

    out = OUT / args.reference
    out.mkdir(parents=True, exist_ok=True)
    def number(label):
        """Leading check number, letters stripped: '7b null_split_half' -> '7'."""
        return re.match(r"\d+", label.split()[0]).group()

    licence = {}
    for name, need in REQUIRES.items():
        num = number(name)
        # sub-checks carry a letter ('7b'), so match on the number, not the token
        # **A NOT RUN entry is not a run.** This counted a check as `run` whenever its key was
        # present in any construct, and on 8 Oct `not_run()` started *adding* a key to say a
        # check could not run -- so the table began reporting `9 adjacent: run` on references
        # where check 9 produced nothing for any of the 188. The per-construct record was made
        # honest and the summary was made to lie, which is worse than the silence it replaced.
        def did_run(entry):
            return (not isinstance(entry, dict)) or entry.get("outcome") != "NOT RUN"

        def entries(v, num=num):
            return [k for k in v if re.match(r"\d", k) and number(k) == num]

        ran = sorted({k for v in rows.values() for k in entries(v)
                      if any(did_run(e) for e in (v[k] if isinstance(v[k], list) else [v[k]]))})
        n_ran = sum(1 for v in rows.values()
                    if any(any(did_run(e) for e in (v[k] if isinstance(v[k], list) else [v[k]]))
                           for k in entries(v)))
        rec = {"requires": need, "outcome": "run" if n_ran else "NOT RUN",
               "constructs": n_ran, "ran": ran}
        if not n_ran and name in PER_PROMPT_CHECKS:
            rec["reason"] = ("per-prompt vectors are not kept at this reference; the "
                             "storage rule keeps them at one trained checkpoint, and "
                             "this check is licensed from there")
        licence[name] = rec

    # Named explicitly so `prune_per_prompt` has something unambiguous to check: the
    # licence table is keyed by the ten check names, and the three that read individual
    # prompts do not all have one of their own.
    per_prompt = {c: sum(1 for v in rows.values() if c in v) for c in PER_PROMPT_CHECKS}
    # **Which battery this suite is about.** A SUITE.json carried no battery field, so a
    # phase-battery suite and a pilot-battery suite were distinguishable only by their
    # construct count -- and `over_unity.py` globs `validation/*/SUITE.json`, so one run
    # against a reference that already had a pilot suite would have silently pooled 30
    # pilot constructs with 188 phase ones under one median. The hash is derived exactly as
    # `read_site_overlap.py` and `split_p1.py` derive it, so the field means the same thing
    # in all three; two hashes of one battery under one name would be worse than none.
    battery_hash = None
    _hashes = BATT / "CONTENT_HASHES.json"
    if _hashes.exists():
        import hashlib
        _raw = json.loads(_hashes.read_text())
        battery_hash = hashlib.sha256(
            "\n".join(f"{k}:{v['sha256']}" for k, v in sorted(_raw.items())).encode()
        ).hexdigest()
    (out / "SUITE.json").write_text(json.dumps(
        {"reference": args.reference,
         "battery": str(BATT),
         "battery_prompt_hash": battery_hash,
         "battery_sets_hashed": len(_raw) if _hashes.exists() else None,
         "per_prompt_constructs": n_per_prompt,
         "accumulator_constructs": len(rows) - n_per_prompt,
         "licence": licence,
         "per_prompt_checks": per_prompt,
         "seconds": round(time.time() - t0, 1), "constructs": rows},
        indent=2, default=str))
    print(f"\nlicence table ({args.reference}):")
    for k, v in licence.items():
        detail = ""
        if v["ran"] and v["ran"] != [k]:
            # a requirement met by named sub-checks only: say which, so "run" is never
            # read as "all three flavours"
            detail = f" [{', '.join(v['ran'])}]"
        print(f"  {k:18} {v['outcome']:8}{detail} — {v['requires']}"
              + (f"\n{'':20}   {v['reason']}" if v.get("reason") else ""))
    print(f"\nwrote {out / 'SUITE.json'}")
    print(f"record: {store.report()}")
    print(f"constructs: {len(constructs) - len(skipped)} of {len(constructs)} licensed, "
          f"{n_per_prompt} by the per-prompt route")
    if skipped:
        print(f"  NOT licensed ({len(skipped)}): no profile could be built — "
              f"{', '.join(skipped[:12])}{' …' if len(skipped) > 12 else ''}", flush=True)


if __name__ == "__main__":
    main()
