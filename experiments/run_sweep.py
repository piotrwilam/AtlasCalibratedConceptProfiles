"""Run one reference of the recording sweep.

    python experiments/run_sweep.py --reference untrained
    python experiments/run_sweep.py --reference pretrain_iter_0002000

Resumable per set: a set whose shard exists is skipped, so an interrupted run costs one set
rather than the whole reference. The untrained null is the natural first target — no download,
and it exercises every part of the path.
"""

import argparse
import json
import os
import pathlib
import shutil
import threading
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from profilebattery.record.store import ShardWriter, read_battery, save_accumulators
from profilebattery.record.remote import quiet_hub
from profilebattery.record.sweep import (ALL_SITES, REPO, RESID_REFS, UNTRAINED_SEED,
                                         Reference, load_reference, sweep_anchored, sweep_c)
from profilebattery.record.hooks import Recorder
from profilebattery.paths import data_root

#: **The PHASE battery, not the pilot's.** This pointed at `battery/` -- the 30-construct pilot,
#: 212 sets -- while the artefact the study records is `phase_battery/`, 188 constructs and 964
#: sets, prompt hash 570b42db. The licence pass ran for four minutes against the wrong battery
#: before the set count gave it away: 212 is the pilot's number and nothing else's. Overridable,
#: so the pilot can still be re-recorded deliberately rather than by default.
BATT = data_root() / "phase_battery"
#: **Where the record is written, and it must be local disk.** This resolved to
#: `$ATLAS_DATA/record`, which on Colab is a symlink into the Google Drive mount -- so
#: every shard went straight through FUSE. A set writes about 261 MB (212 of per-prompt vectors
#: plus 49 of accumulators) and FUSE sustains roughly 15 MB/s, which is 17 seconds of the 32
#: observed per set and the reason an A100 ran slower than an M-series laptop: the GPU was
#: waiting on a network filesystem. Drive and HuggingFace are *destinations*, reached by copying
#: a finished reference, never the thing a forward pass writes into.
#:
#: `PB_RECORD_DIR` overrides it, so Colab points at `/content/record` on local disk and the
#: orchestrator moves each reference off when it is complete.
REC = pathlib.Path(os.environ["PB_RECORD_DIR"]) if "PB_RECORD_DIR" in os.environ else data_root() / "record"
#: **Where the heartbeat goes, and it must be the shared drive** -- the opposite rule to `REC`
#: above, and for the same reason stated the other way round: the heartbeat's only purpose is
#: to be readable after the session that wrote it is gone, so `/content` is the one place it
#: must not be. It is the same path as `run_colab.RUNDIR` and `status.RUNDIR`, written out by
#: the same expression rather than kept in agreement by hand.
#:
#: These two names were *used* by the heartbeat block (`eb5db5c`) and defined only in
#: `run_colab`, which imports nothing from here -- so every `run_sweep` process died with a
#: `NameError` on its first set. It survived the whole test suite because no test drives the
#: recording loop (it needs a model and a battery), and the failure cost a reference's
#: 1.7 h of A100 rather than being caught in a second. `tests/test_globals.py` now asserts
#: that every global name every function in `experiments/` loads actually exists, which is
#: the check that was missing and not a test of this one line.
RUNDIR = data_root() / "runs"
#: how often the heartbeat is rewritten, in sets -- about once a minute at 6.4 s a set
HEARTBEAT_EVERY = 10
TOK_REV = "pretrain_iter_0008000"
#: sets that also get per-scope accumulators (D1): the role-or-context question (S9) is read as
#: the concept profile within a scope, and the test record could not answer it because it had no
#: scope key. The list is the two-use members and their controls, and it comes from
#: `generate/twouse.py` rather than being retyped -- the two uses turn out to be the existing
#: constructs (`For` against the comprehensions, `If` against `IfExp`) rather than new sets,
#: with the token-piece confound removed by restricting the read to the indented scopes.
from profilebattery.generate.twouse import scope_keyed_constructs  # noqa: E402

#: **Every construct is scope-keyed, not only the two-use members (amendment A19a, 1 Oct).**
#: The scope dimension decides which *token* a statement-initial construct is read at: `For`
#: reads `▁for` in all 480 indented prompts and `for` in all 240 module-scope ones, and those
#: are two vocabulary ids whose input embeddings have cosine +0.075 -- about what two random
#: tokens give. So the primary profile is the indented cells and the module cells are a reading
#: of their own (the same construct at two unrelated tokens), and **neither is available unless
#: the scope is an accumulator key at recording time.** D1's governing rule says exactly this:
#: any axis a later question might split on must be a key when the record is written.
#:
#: It costs keys, not compute: three scope values per set instead of one pooled figure. The
#: narrow list is kept below because the two-use sets need their scope key for a second reason
#: -- the two uses are compared *within* a scope -- and a reader should see that it was not
#: forgotten when the rule was generalised.
TWO_USE_SCOPE_KEYED = scope_keyed_constructs()


def scope_schedule(reference: str) -> tuple[set[str], bool, dict]:
    """A24 / item 102 as Cowork decided it on 4 Oct: who gets the scope key at this reference.

    Returns (constructs always keyed, whether *every* construct is keyed here, the artefact).

    **Read from an artefact, not written here.** The schedule is the difference between a 990 GB
    record and a 2,011 GB one, and it is a per-construct, per-reference condition -- the shape of
    thing that silently records the wrong set. `experiments/scope_schedule.py` derives it from the
    battery and the tokeniser and records it with the battery's own hash; a list in this file
    would go stale the next time the battery is rebuilt and nothing would say so.

    A missing artefact stops the run. The old default was `SCOPE_KEYED_ALL = True`, which is
    option A, and defaulting to it silently would quietly spend 1,021 GB that Piotr has not
    agreed to -- and recording *more* than was decided is as much a departure from the contract
    as recording less.
    """
    p = data_root() / "validation/battery/SCOPE_SCHEDULE.json"
    if not p.exists():
        raise SystemExit(
            f"no {p}: the scope key's schedule is A24/item 102 and is not derivable from "
            f"anything else. Run `python experiments/scope_schedule.py` (D-plus, Cowork's "
            f"decision of 4 Oct) or `--all` (option A, every construct at every reference).")
    d = json.loads(p.read_text())
    refs = d.get("references")
    every = refs == "all" or (isinstance(refs, list) and reference in refs)
    return set(d.get("always") or ()), every, d


SCOPE_KEYED_ALL = True          # kept for `--full-record`, which reproduces the pre-A24 form


def pick_dtype(device):
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        try:
            a = torch.randn(32, 32, device=device, dtype=dt)
            _ = (a @ a).sum().item()
            return dt
        except Exception:
            continue
    return torch.float32


def sets_to_do(only: str | None) -> list[tuple[str, pathlib.Path]]:
    out = []
    for sub in sorted(BATT.glob("twin*")) + [BATT / "alt", BATT / "natural"]:
        if not sub.exists():
            continue
        for f in sorted(sub.glob("*.jsonl.gz")):
            name = f"{sub.name}__{f.name.replace('.jsonl.gz', '')}"
            if only and only not in name:
                continue
            out.append((name, f))
    return out


def per_prompt_populations() -> tuple[set[str], set[str], dict]:
    """A21 decision 2 and 3: which constructs keep which per-prompt stream.

    Both were decided on 2 Oct and neither was wired in — `run_colab` loaded the subset only
    to *print* its size. The populations differ on purpose and the comment is Cowork's: the
    hidden vectors serve instrument checks, which 32 constructs license as well as 188; the
    residual vectors are C9's readability probe's only possible input, so they are kept for
    all 169 of P1 and pruning them would prune a result on 137 constructs.

    A missing file is not defaulted around. Recording the wrong population is unrecoverable
    without a second pass over four checkpoints, so an absent list stops the run.
    """
    d = data_root() / "validation/battery"
    sub_p, split_p = d / "PER_PROMPT_SUBSET.json", d / "SPLIT.json"
    for f in (sub_p, split_p):
        if not f.exists():
            raise SystemExit(f"no {f}: the per-prompt populations of A21 decisions 2 and 3 "
                             f"are not derivable from anything else in the record")
    sub = json.loads(sub_p.read_text())
    split = json.loads(split_p.read_text())
    h_set = set(sub["subset"])
    p1 = split["p1"]
    r_set = set(p1 if isinstance(p1, list) else [])
    if len(h_set) != 32 or len(r_set) != split.get("p1_count", 169):
        raise SystemExit(f"per-prompt populations are not A21's: hidden {len(h_set)} "
                         f"(expected 32), residual {len(r_set)} "
                         f"(expected {split.get('p1_count')})")
    return h_set, r_set, {"hidden_subset": sorted(h_set), "residual_p1": len(r_set),
                          "subset_seed": sub.get("seed")}


#: how many constructs the watched numbers are taken over. Twelve is enough for a median to
#: ignore one pathological construct and few enough to refetch in seconds.
WATCHED_SAMPLE = 12


def reference_watched(reference: str, repo: str | None, n_layers: int,
                      limit_to: list[str] | None = None) -> dict:
    """The three watched numbers for a finished reference.

    **The sample is evenly spaced through sorted P1, not its first twelve.** Sorted P1 begins
    with eleven exception classes and `Assert` -- the easiest constructs in the battery, every
    one at 1.00 piece identity -- so a smoke test over them would not notice a fault that hit
    the ast-node constructs, which is where every read-site problem has been. A stride through
    the sorted list mixes exception classes, ast-nodes and lowercase builtins, is deterministic,
    is recorded in the manifest, and does not depend on what the run happened to do.
    """
    from profilebattery.profiles.profile import from_accumulators
    from profilebattery.profiles.yardstick import Yardstick
    from profilebattery.record.remote import RecordStore
    from profilebattery.validation.watched import watched_numbers

    store = RecordStore(REC, reference, repo)
    ysp = store.path("twin1__C_cells.npz")
    ys2p = store.path("twin2__C_cells.npz")
    if ysp is None:
        raise FileNotFoundError("no twin1__C_cells.npz: the yardstick is not here or upstream")
    ys = {"twin1": Yardstick.from_npz(ysp),
          "twin2": Yardstick.from_npz(ys2p) if ys2p is not None else None}

    split = json.loads(data_root() / "validation/battery/SPLIT.json".read_text())
    have = [c for c in sorted(split["p1"])
            if (BATT / "twin1" / f"{c}_A.jsonl.gz").exists()]
    if limit_to is not None:
        # a partial run -- `--limit-sets`, or a smoke run -- cannot be judged against the
        # strided sample, because it did not record those constructs. Judging it against what
        # it did record is what makes the passing path exercisable at all; the real sweep never
        # passes `limit_to`, and the manifest records which rule was used.
        have = [c for c in have if c in set(limit_to)]
    stride = max(1, len(have) // WATCHED_SAMPLE)
    sample = have[::stride][:WATCHED_SAMPLE]

    def profiles(construct, twin, kind):
        y = ys.get(twin)
        if y is None:
            return None
        f = store.path(f"{twin}__{construct}_{kind}_acc.npz")
        if f is None:
            return None
        try:
            return from_accumulators(np.load(f), y, construct, kind, stream="h")
        except (ValueError, KeyError, StopIteration):
            return None

    out = watched_numbers(profiles, sample)
    out["sample_rule"] = ("constructs recorded in this partial run" if limit_to is not None
                          else f"every {max(1, len(have) // WATCHED_SAMPLE)}th of sorted P1")
    return out


def write_manifest(path: pathlib.Path, manifest: dict) -> None:
    """Write the manifest atomically: temp file, then `os.replace`.

    The flush now runs in a background thread while the next sets are being recorded, so the
    manifest can be read while it is being rewritten. `os.replace` is atomic on POSIX, so a
    reader sees either the old file whole or the new file whole, never a half-written one. A
    truncated manifest uploaded to the dataset would be worse than none: it is what the resume
    reads to decide what is already recorded.
    """
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, default=str))
    os.replace(tmp, path)


class Flusher:
    """Upload and prune a reference's shards **while it is still being recorded**.

    Two failures made this necessary, both on the night of 3 Oct.

    *Disk.* `run_colab` uploaded and pruned only after a whole reference, so the peak is the
    reference's full size on Colab's local disk. Reference 1 of the licence pass was 121 GB and
    reference 2 is about 118 GB -- 39 GB of accumulators plus A21's two per-prompt arms, 27 GB
    hidden and 52 GB residual -- against a local disk of 110 to 166 GB depending on the runtime.
    A run that fails on disk does so at ninety per cent, three hours in.

    *The reclaim.* The record lives on `/content`, which a reclaimed runtime takes with it.
    `ShardWriter.done()` would have resumed the reference, but only from a disk that no longer
    exists, so an interrupted reference lost everything rather than its last few sets.

    So the resume is seeded from the **dataset** rather than from local disk, and the upstream
    manifest is carried forward: without that, a resumed reference would finish with a manifest
    listing only the sets recorded in the final session, and `already_recorded`'s completeness
    check reads exactly that count.

    Nothing is deleted on an unconfirmed upload. Each flush lists the repository afterwards and
    deletes only the files it can see upstream -- the rule the 2 Oct incident was about, where
    deleting on a manifest's mere existence uploaded the wrong artefact under the right name.
    """

    def __init__(self, root: pathlib.Path, reference: str, repo: str | None,
                 every: int, min_free_gb: float, token: str | None = None):
        self.root = pathlib.Path(root)
        self.reference, self.repo = reference, repo
        self.every, self.min_free_gb = every, min_free_gb
        self.token = token or os.environ.get("HF_TOKEN")
        self.pending: list[str] = []
        self.flushes, self.uploaded_bytes, self.failures = 0, 0, 0
        self._api = None
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def on(self) -> bool:
        return bool(self.repo) and self.every > 0

    def _hf(self):
        if self._api is None:
            from huggingface_hub import HfApi
            self._api = HfApi(token=self.token)
        return self._api

    def _files_upstream(self) -> set[str]:
        pre = f"record/{self.reference}/"
        return {f[len(pre):] for f in
                self._hf().list_repo_files(self.repo, repo_type="dataset")
                if f.startswith(pre)}

    def upstream(self) -> set[str]:
        """Set names already complete in the dataset: both of a set's files present."""
        if not self.repo:
            return set()
        try:
            have = self._files_upstream()
        except Exception as e:                  # noqa: BLE001 -- any Hub failure
            print(f"  could not list {self.repo} ({type(e).__name__}: {e}); "
                  f"resuming from local disk only", flush=True)
            return set()
        done = set()
        for f in have:
            for suffix in ("_acc.npz", "_cells.npz"):
                if f.endswith(suffix) and f"{f[:-len(suffix)]}.npz" in have:
                    done.add(f[:-len(suffix)])
        return done

    def upstream_manifest(self) -> dict | None:
        """The reference's manifest as the dataset holds it, for a resumed run to build on."""
        if not self.repo:
            return None
        try:
            from huggingface_hub import hf_hub_download
            f = hf_hub_download(repo_id=self.repo, repo_type="dataset",
                                filename=f"record/{self.reference}/MANIFEST.json",
                                token=self.token)
            return json.loads(pathlib.Path(f).read_text())
        except Exception:                       # noqa: BLE001 -- absent is the normal case
            return None

    def note(self, name: str) -> None:
        with self._lock:
            self.pending.append(name)

    def free_gb(self) -> float:
        return shutil.disk_usage(self.root).free / 1e9

    def due(self) -> bool:
        if not (self.on and self.pending):
            return False
        low = self.free_gb() < self.min_free_gb
        if low and self.busy():
            # the floor is the one thing that cannot wait: block until the files in flight are
            # confirmed and freed, rather than carry on filling the disk behind them
            print(f"\n  {self.free_gb():.0f} GB free, below the {self.min_free_gb:.0f} GB "
                  f"floor: waiting for the flush in flight", flush=True)
            self.join()
        return len(self.pending) >= self.every or low

    def _send(self, names: list[str], why: str) -> None:
        """Upload these sets, confirm them upstream, then free them. Never the reverse.

        Runs on the worker thread. **`allow_patterns` is not an optimisation, it is the safety
        property**: the recorder is writing the next sets into this same directory while this
        runs, and uploading the whole folder would read a half-written `.npz`. Only files named
        here are sent, and every one of them was closed before `note()` was called. The manifest
        is included and is written atomically by `write_manifest` for the same reason.
        """
        src = self.root / self.reference
        want = [f for n in names for f in
                (f"{n}.npz", f"{n}_acc.npz", f"{n}_cells.npz")
                if (src / f).exists()]
        if not want:
            return
        size = sum((src / f).stat().st_size for f in want)
        t0 = time.time()
        try:
            self._hf().upload_folder(
                folder_path=str(src), path_in_repo=f"record/{self.reference}",
                repo_id=self.repo, repo_type="dataset",
                allow_patterns=want + ["MANIFEST.json"])
            have = self._files_upstream()
        except Exception as e:                  # noqa: BLE001 -- any Hub failure
            self.failures += 1
            print(f"\n  flush failed ({type(e).__name__}: {e}); {len(want)} files kept "
                  f"locally and retried with the next flush", flush=True)
            with self._lock:
                self.pending = names + self.pending
            return
        missing = [f for f in want if f not in have]
        if missing:
            self.failures += 1
            print(f"\n  flush: {len(missing)} of {len(want)} files are not upstream "
                  f"(first: {missing[0]}); keeping the local copies", flush=True)
            with self._lock:
                self.pending = names + self.pending
            return
        for f in want:
            (src / f).unlink(missing_ok=True)
        dt = time.time() - t0
        self.flushes += 1
        self.uploaded_bytes += size
        print(f"\n  flushed {len(names)} sets, {size/1e9:.1f} GB in {dt:.0f}s "
              f"({size/dt/1e6:.0f} MB/s){', ' + why if why else ''}; "
              f"{self.free_gb():.0f} GB free", flush=True)

    def busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def join(self) -> None:
        """Wait for an in-flight flush. Called before the run exits, and when disk is low."""
        if self.busy():
            self._worker.join()

    def flush(self, why: str = "") -> dict | None:
        """Hand the pending sets to the worker and return at once.

        **The GPU was idle for the whole upload.** Measured on the licence pass: 58 to 72 s per
        flush against ~8 s a set, so nineteen flushes cost about 21 minutes of a 144-minute
        reference -- 14% of wall clock, and some twenty hours of paid A100 over Stage 4's 57
        references. The upload has nothing to do with the GPU, so it runs beside it.

        One flush at a time. If the previous one is still going the run waits for it, which is
        the right behaviour rather than a limitation: two concurrent uploads of the same
        directory would race on the same files, and if the previous flush has not finished then
        the upload, not the recorder, is the bottleneck and queueing more would only grow the
        local copy.
        """
        if not self.on:
            return None
        self.join()
        with self._lock:
            names, self.pending = self.pending, []
        if not names:
            return None
        self._worker = threading.Thread(target=self._send, args=(names, why),
                                        name=f"flush-{self.reference}", daemon=False)
        self._worker.start()
        return {"sets": len(names), "started": True}


def main():

    from profilebattery.record.store import refuse_retired_record_dir

    refuse_retired_record_dir(REC)   # the recorder may create its tree, but not at the retired path (A50)

    # Hub progress bars off before anything touches the Hub: three bars a file,
    # redrawn every second, bury the lines a human actually reads a sweep by. The
    # environment variable this sets is inherited by the subprocesses too.
    quiet_hub()
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True,
                    help="'untrained' or a checkpoint branch name")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--c-batch", type=int, default=2)
    ap.add_argument("--only", default=None, help="substring filter on set names")
    ap.add_argument("--limit-sets", type=int, default=None)
    ap.add_argument("--battery", default=None,
                    help="battery directory; defaults to phase_battery. Pass "
                         "$ATLAS_DATA/battery to re-record the pilot deliberately.")
    ap.add_argument("--repo", default=None,
                    help="HuggingFace DATASET repo id. With --flush-every, shards are "
                         "uploaded and pruned as the reference is recorded, and the resume "
                         "is seeded from what is already upstream rather than from local "
                         "disk -- which a reclaimed Colab runtime takes with it.")
    ap.add_argument("--flush-every", type=int, default=0,
                    help="upload and free every N sets (0 = off, the old behaviour: the "
                         "whole reference stays on local disk until it is finished)")
    ap.add_argument("--min-free-gb", type=float, default=20.0,
                    help="flush early whenever free space on the record disk falls below "
                         "this, whatever --flush-every says")
    ap.add_argument("--full-record", action="store_true",
                    help="record the pre-A21 form: all three read sites and the m2/active "
                         "spread fields on A and B sets, and the resid stream at every "
                         "reference. 18x the bytes A21's option C budgets, and nothing "
                         "reads the difference. For reproducing a pre-A21 recording only.")
    ap.add_argument("--no-per-prompt", action="store_true",
                    help="accumulators only (DECIDED 6: per-prompt arrays at 0003000 "
                         "only). Checks 2, 3 and 7b cannot run on such a reference; "
                         "the accumulator route reproduces the profile exactly.")
    args = ap.parse_args()
    # before anything reads it: `hashes_path` is derived from BATT a few lines down, so an
    # override applied later would validate one battery and record another
    global BATT
    if args.battery:
        BATT = pathlib.Path(os.path.expanduser(args.battery))

    # **cuda first.** This is the script that does the recording, and it selected `mps` or
    # `cpu` only -- so on the A100 the month was paying for, it would have run the 1.5B model
    # on CPU. The same fault was in `ablation_pilot`, where it cost 33 minutes without
    # finishing one construct before it was found.
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = pick_dtype(device)

    # **A second untrained seed is not a checkpoint.** The revision was `None` only for the
    # exact name `"untrained"`, so `untrained_seed2` would have been handed to HuggingFace as
    # a branch name and failed on a download -- and item 12's requirement, that C0.4's criteria
    # clear *both* seeds, is unreachable without it. `untrained` and `untrained_seedN` are both
    # untrained models; the suffix chooses the initialisation seed and nothing else.
    name = args.reference
    if name == "untrained":
        ref = Reference(name=name, revision=None)
    elif name.startswith("untrained_seed"):
        suffix = name[len("untrained_seed"):]
        if not suffix.isdigit():
            raise SystemExit(f"{name!r}: expected `untrained_seedN` with N a number")
        # seed 2 is UNTRAINED_SEED + 1, and so on: derived from the recorded seed rather than
        # a fresh constant, so the two seeds are provably different and both are reproducible
        ref = Reference(name=name, revision=None,
                        seed=UNTRAINED_SEED + int(suffix) - 1)
        print(f"untrained reference, initialisation seed {ref.seed}")
    else:
        ref = Reference(name=name, revision=name)
    print(f"reference {ref.name} | device {device} | dtype {dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(REPO, revision=TOK_REV, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    t0 = time.time()
    model, cfg = load_reference(ref, device, dtype)
    n_layers = cfg.num_hidden_layers
    print(f"loaded in {time.time()-t0:.0f}s: {n_layers} layers, "
          f"{cfg.intermediate_size} units", flush=True)

    writer = ShardWriter(REC, ref.name)
    flush = Flusher(REC, ref.name, args.repo, args.flush_every, args.min_free_gb)
    upstream = flush.upstream() if flush.on else set()
    if flush.on:
        print(f"flush: every {args.flush_every} sets or below {args.min_free_gb:.0f} GB free "
              f"-> {args.repo}; {flush.free_gb():.0f} GB free now", flush=True)
        if upstream:
            print(f"  {len(upstream)} sets already upstream; they are not re-recorded",
                  flush=True)
    # A21/D1a 286: the residual arm belongs to D1's four checkpoints and nowhere else.
    # It was being gathered, transferred and accumulated at every reference, and
    # `build_kernel` drops it unread.
    want_resid = args.full_record or ref.name in RESID_REFS
    sites = ALL_SITES if args.full_record else ("token",)
    rec = Recorder(model, n_layers, want_resid=want_resid)
    print(f"record form: sites={sites} spread={args.full_record} resid={want_resid}"
          f"{'' if args.full_record else '  (A21 option C)'}", flush=True)
    if args.full_record:
        scope_always, scope_all_here, scope_meta = set(), True, {"mode": "full_record"}
    else:
        scope_always, scope_all_here, scope_meta = scope_schedule(ref.name)
    where = ("every construct at this reference" if scope_all_here
             else f"{len(scope_always)} always-keyed constructs only")
    print(f"scope key: {where}  (mode {scope_meta.get('mode')})", flush=True)
    keep_per_prompt = not args.no_per_prompt
    pp_hidden, pp_resid, pp_meta = (per_prompt_populations() if keep_per_prompt
                                    else (set(), set(), {}))
    if keep_per_prompt:
        print(f"per-prompt: hidden {len(pp_hidden)} constructs, "
              f"residual {len(pp_resid)} (A21 decisions 2 and 3)", flush=True)
    else:
        print("per-prompt: none (--no-per-prompt)", flush=True)
    hashes_path = BATT / "CONTENT_HASHES.json"
    if not hashes_path.exists():
        raise SystemExit(f"no {hashes_path}: run experiments/relabel_access.py --apply "
                         f"first, which writes a content hash per set")
    raw = json.loads(hashes_path.read_text())
    # CONTENT_HASHES keys are battery-relative paths; sets are named "<dir>__<stem>"
    prompt_hashes = {f"{pathlib.Path(k).parent.name}__{pathlib.Path(k).name.split('.')[0]}":
                     v["sha256"] for k, v in raw.items()}

    manifest = {"reference": ref.name, "revision": ref.revision, "device": device,
                "battery_hashes": str(hashes_path),
                "per_prompt_kept": not args.no_per_prompt,
                # what this reference's accumulators contain, so a reader never has to infer
                # it from which keys happen to be present
                "record_form": "full" if args.full_record else "A21_option_C",
                "sites": list(sites), "spread_kept": bool(args.full_record),
                "resid": want_resid, "mean_dtype": "float32" if args.full_record else "float16",
                "per_prompt_populations": pp_meta,
                # which constructs were scope-keyed here, and under which decision. A reading
                # that needs the key must be able to see whether this reference has it.
                "scope_key": {"mode": scope_meta.get("mode"),
                              "every_construct_here": scope_all_here,
                              "always": sorted(scope_always),
                              "battery_prompt_hash": scope_meta.get("battery_prompt_hash")},
                "dtype": str(dtype), "n_layers": n_layers,
                "width": cfg.intermediate_size, "sets": {}}
    if ref.revision is None:
        manifest["untrained_seed"] = ref.seed or __import__(
            "profilebattery.record.sweep", fromlist=["UNTRAINED_SEED"]).UNTRAINED_SEED

    if flush.on:
        prior = flush.upstream_manifest()
        if prior and prior.get("sets"):
            # **carried forward, not restarted.** Without this a resumed reference ends with a
            # manifest listing only the sets of the final session, and that count is exactly
            # what `run_colab.already_recorded` reads to decide the reference is complete.
            manifest["sets"].update(prior["sets"])
            manifest["resumed_from_upstream"] = len(prior["sets"])
            print(f"  carried {len(prior['sets'])} set entries forward from the dataset's "
                  f"manifest", flush=True)

    todo = sets_to_do(args.only)[: args.limit_sets]
    print(f"battery {BATT}")
    print(f"{len(todo)} sets to record\n", flush=True)
    t0 = time.time()
    heartbeat_failed = False
    for k, (name, path) in enumerate(todo, 1):
        if writer.done(name) or name in upstream:
            where = "on disk" if writer.done(name) else "upstream"
            print(f"  [{k}/{len(todo)}] {name} already done ({where})", flush=True)
            continue
        rows = read_battery(path)
        if name.endswith("__C"):
            # the surface tokens of every construct recorded in this run, so the masked
            # yardstick's excluded subsets are available without a second C pass
            from profilebattery.inventory.tokens import NODE_TOKENS
            recorded = sorted({n.split("__")[1].rsplit("_", 1)[0] for n, _ in todo
                               if not n.endswith("__C")})
            mask_tokens = tuple(sorted({NODE_TOKENS[c] for c in recorded
                                        if c in NODE_TOKENS}))
            rec.pause()          # the anchored hooks must not fire during the C pass
            store, stats = sweep_c(model, tok, rows, n_layers, device, args.c_batch,
                                   mask_tokens=mask_tokens)
            info = save_accumulators(writer.root / f"{name}_cells.npz", store)
            np.savez(writer.path(name), primary=np.zeros((0, 1), dtype=np.float16))
        else:
            # the construct is the set name's middle field: "twin1__GeneratorExp_A"
            construct = name.split("__", 1)[1].rsplit("_", 1)[0]
            # A21 decisions 2 and 3, per set: the hidden stream for the 32-construct
            # subset, the residual stream for all of P1, both only where this reference
            # keeps per-prompt data at all.
            want = []
            if keep_per_prompt and construct in pp_hidden:
                want.append("h")
            if keep_per_prompt and want_resid and construct in pp_resid:
                want.append("resid")
            # `per_prompt=()` and not a stream collected then thrown away: the discarded
            # array was 348 MB per set concatenated out of 4.6 batch copies, for a count
            # `stats["n"]` already carries.
            primary, acc, stats = sweep_anchored(
                model, tok, rows, rec, device, args.batch,
                by_scope=scope_all_here or construct in scope_always,
                sites=sites, spread=args.full_record, per_prompt=tuple(want))
            # An empty array keeps the shard present, so a later loader finds a file and
            # not a gap, and the manifest says plainly why it is empty.
            empty = np.zeros((0, n_layers, 1), dtype=np.float16)
            h_pp = primary.get("h", empty)
            info = writer.write(name, h_pp, {"n": int(h_pp.shape[0])},
                                resid=primary.get("resid"))
            info["per_prompt"] = want or "not kept (A21: this reference or construct)"
            info["accumulators"] = save_accumulators(
                writer.root / f"{name}_acc.npz", acc, half=not args.full_record)
            del primary, h_pp
        # The content hash of the prompt set this recording was made from. It is the
        # only link between a record and the texts behind it: the battery predates the
        # stable-seed fix and cannot be regenerated, and §1's rule — re-record a set only
        # when its content hash changed — has nothing to compare without it.
        manifest["sets"][name] = {**info, **stats,
                                  "prompt_sha256": prompt_hashes.get(name)}
        el = time.time() - t0
        print(f"  [{k}/{len(todo)}] {name:34} n={stats['n']:5} "
              f"{el:6.0f}s elapsed, {el/k*len(todo)/60:5.1f} min projected", flush=True)
        if k % HEARTBEAT_EVERY == 0 or k == len(todo):
            # best effort: a Drive hiccup must not take a multi-hour pass with it
            try:
                RUNDIR.mkdir(parents=True, exist_ok=True)
                (RUNDIR / f"HEARTBEAT_{ref.name}.json").write_text(json.dumps({
                    "reference": ref.name, "set": k, "sets": len(todo),
                    "last_set": name,
                    "seconds_per_set": round(el / k, 2),
                    "elapsed_min": round(el / 60, 1),
                    "projected_min": round(el / k * len(todo) / 60, 1),
                    "remaining_min": round(el / k * (len(todo) - k) / 60, 1),
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                }, indent=1))
            except Exception as e:             # noqa: BLE001
                # Best effort, but **say so once**. Swallowing this silently makes a failing
                # heartbeat indistinguishable from no heartbeat, and the only way to see the
                # difference is to be watching the console -- which is the thing the heartbeat
                # exists to replace. Once per process, not per set: a Drive that is refusing
                # writes will refuse all 96 of them.
                if not heartbeat_failed:
                    heartbeat_failed = True
                    print(f"  heartbeat not written ({type(e).__name__}: {e}); "
                          f"status.py will show this reference as STALE and the record is "
                          f"unaffected", flush=True)
        write_manifest(REC / ref.name / "MANIFEST.json", manifest)
        # the manifest is written before the flush so it travels with the batch: it is what a
        # resumed run reads to know what is already recorded.
        flush.note(name)
        if flush.due():
            flush.flush("disk" if flush.free_gb() < args.min_free_gb else "count")
    rec.close()
    over = {k: v for s in manifest["sets"].values()
            for k, v in (s.get("fp16_overflow_by_layer") or {}).items()}
    manifest["fp16_overflow_total"] = sum(over.values())
    manifest["wall_seconds"] = round(time.time() - t0, 1)
    # **What this reference actually cost in bytes.** Option A was chosen on an estimate of
    # 2,011 GB, and storage is the irreversible decision of the two -- a terabyte is a standing
    # monthly bill, where a GPU hour is spent once. The only figures available until now were
    # the flush lines, and a flush covers fifty consecutive sets, which the ordering makes
    # wildly unrepresentative: a twin set with a residual arm flushes 150 MB and an `alt` set
    # 4 MB. I extrapolated the dense end across a whole reference and over-stated the total by
    # 30% -- the sort of error that buys a terabyte nobody needed. Summed here per set instead,
    # from the sizes the writers report, so every reference states its own cost.
    manifest["bytes_total"] = sum(
        (s.get("bytes") or 0) + ((s.get("accumulators") or {}).get("bytes") or 0)
        for s in manifest["sets"].values())
    # ---- item 103: the three watched numbers, computed here because nothing did
    #
    # `run_colab` aborts the sweep on these, "at reference one rather than at fifty-nine", and
    # has been reading a key `run_sweep` never wrote. They are a smoke test on the reference,
    # taken over a fixed sample so one pathological construct cannot abort a good run.
    #
    # Computed after the loop rather than during it, through the same local-first store the
    # analysis uses: by now a flush may have freed the accumulators, and refetching twelve
    # constructs is a few seconds against the hours the recording took. A failure here is
    # recorded and left for the gate to judge -- the recording is already safely upstream, and
    # a reference whose numbers cannot be computed is exactly what the gate is for.
    try:
        recorded = sorted({n.split("__", 1)[1].rsplit("_", 1)[0]
                           for n in manifest["sets"] if not n.endswith("__C")})
        manifest["watched"] = reference_watched(
            ref.name, args.repo, n_layers,
            limit_to=recorded if args.limit_sets else None)
        w = manifest["watched"]
        print(f"watched: twin agreement {w['twin_agreement']}, concept norm "
              f"{w['concept_norm']}, carrier overlap {w['carrier_overlap']} "
              f"(over {w['n_sampled']} constructs)", flush=True)
    except Exception as e:                      # noqa: BLE001 -- never lose a finished record
        manifest["watched"] = {"twin_agreement": None, "concept_norm": None,
                               "carrier_overlap": None, "n_sampled": 0,
                               "error": f"{type(e).__name__}: {e}"}
        print(f"watched: could not be computed ({type(e).__name__}: {e}); the gate will "
              f"treat this reference as unverified", flush=True)

    if flush.on:
        manifest["flushes"] = flush.flushes + (1 if flush.pending else 0)
    write_manifest(REC / ref.name / "MANIFEST.json", manifest)
    flush.flush("final")
    flush.join()
    print(f"\n{len(manifest['sets'])} sets in {manifest['wall_seconds']:.0f}s, "
          f"{manifest['bytes_total']/1e9:.1f} GB; "
          f"fp16 overflow values: {manifest['fp16_overflow_total']}")
    if flush.on:
        print(f"{flush.flushes} flushes, {flush.uploaded_bytes/1e9:.1f} GB uploaded; "
              f"{flush.free_gb():.0f} GB free", flush=True)


if __name__ == "__main__":
    main()
