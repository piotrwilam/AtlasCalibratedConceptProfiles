r"""The checkpoint structure and the sweep's reference set (items 6 and 9).

    python experiments/checkpoint_schedule.py

**Item 6, the learning-rate schedule: the release does not contain it.** Every checkpoint branch
carries weights, the tokeniser and a model config, and nothing else; there is no optimiser state
and no training config. What the release *does* give exactly is the schedule's **shape**, from
the README and the branch names, and that is recorded here. The learning-rate *values* have to
come from the tech report, which is a literature item and not a compute one -- and until they
do, C8 cannot be specified and P4 cannot be read.

**And the shape already constrains P4.** The annealing branch forks from `pretrain_iter_0373000`
and the pretraining branch *continues past it* to 484865, so the decay happens on a branch
rather than inside one. P4 says "every construct's turnover curve bends where the learning rate
drops, at the same checkpoint for every construct" -- but on the pretraining branch there is no
drop to bend at, unless the end of warmup falls inside the recorded window. So P4's clean form
may not be readable at all, and what remains is C8's second clause: the annealing branch against
the pretraining branch at matched steps, which carries the data-mix confound the design already
names. That is a finding about the record, not about the model.

Writes validation/schedule/CHECKPOINTS.json.
"""

import argparse
import json
import os
import pathlib
import re
from profilebattery.paths import data_root

REPO = "OpenCoder-LLM/OpenCoder-1.5B-Base-Checkpoints"
#: exactly 1,024 x 4,096, from the repository's README -- not a rounded 4.19M
TOKENS_PER_STEP = 1024 * 4096
#: the README: the annealing stage starts here, and `anneal_iter_0023000` is the final base model
FORK_STEP = 373_000
FINAL_BASE = 23_000
OUT = data_root() / "validation/schedule/CHECKPOINTS.json"


def branches():
    from huggingface_hub import HfApi
    names = [b.name for b in HfApi().list_repo_refs(REPO).branches]
    pre = sorted(int(m.group(1)) for n in names
                 if (m := re.match(r"pretrain_iter_0*(\d+)$", n)))
    ann = sorted(int(m.group(1)) for n in names
                 if (m := re.match(r"anneal_iter_0*(\d+)$", n)))
    return pre, ann, names


def reference_set(pre, ann, dense_to=84e9, ratio=1.25):
    """D5's set: every release at or below 84B, then one per 1.25x, then the annealing branch.

    The log-spaced tail takes the *nearest available* step to each target rather than the next
    one above it, because the releases are 1,000 steps apart and a target rarely lands on one.
    """
    tok = {s: s * TOKENS_PER_STEP for s in pre}
    dense = [s for s in pre if tok[s] <= dense_to]
    tail, target = [], tok[dense[-1]] * ratio
    last = tok[pre[-1]]
    while target <= last:
        s = min(pre, key=lambda s: abs(tok[s] - target))
        if s not in dense and s not in tail:
            tail.append(s)
        target *= ratio
    if pre[-1] not in tail:
        tail.append(pre[-1])          # the last pretraining checkpoint, which C0.6 needs
    return dense, sorted(tail), list(ann)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    pre, ann, names = branches()
    dense, tail, anneal = reference_set(pre, ann)
    T = TOKENS_PER_STEP

    print(f"item 6 -- the structure, exact from the release\n")
    print(f"  tokens per step        {T:,}  (1,024 x 4,096, from the README)")
    print(f"  pretrain checkpoints   {len(pre)}: steps {pre[0]:,} to {pre[-1]:,}, "
          f"every 1,000 (last gap {pre[-1]-pre[-2]})")
    print(f"  anneal checkpoints     {len(ann)}: steps {ann[0]:,} to {ann[-1]:,}")
    print(f"  total                  {len(pre)+len(ann)} released checkpoints")
    print(f"  first reference        {pre[0]*T/1e9:.2f}B tokens")
    print(f"  last pretraining       {pre[-1]*T/1e12:.4f}T tokens")
    print(f"  the fork               pretrain_iter_{FORK_STEP:07d} = "
          f"{FORK_STEP*T/1e12:.4f}T tokens")
    print(f"  final base model       anneal_iter_{FINAL_BASE:07d} = "
          f"{(FORK_STEP+FINAL_BASE)*T/1e12:.4f}T equivalent tokens")
    print(f"  so the pretraining branch runs "
          f"{(pre[-1]-FORK_STEP-FINAL_BASE)*T/1e12:+.4f}T past the final base model")
    print(f"\n  learning-rate VALUES: not in the release. Owed from the tech report; "
          f"C8 and P4 wait on them.")

    print(f"\nitem 9 -- the reference set, {len(dense)+len(tail)+len(anneal)} references")
    print(f"  dense block  {len(dense):3d}  every release at or below 84B: "
          f"steps {dense[0]:,}-{dense[-1]:,}")
    print(f"  log tail     {len(tail):3d}  one per 1.25x to the end of the branch")
    print(f"  annealing    {len(anneal):3d}  entire")
    print(f"  tail steps: {', '.join(f'{s:,}' for s in tail[:8])}, …, "
          f"{', '.join(f'{s:,}' for s in tail[-2:])}")

    res = {"repo": REPO, "tokens_per_step": T,
           "pretrain_steps": pre, "anneal_steps": ann,
           "fork_step": FORK_STEP, "final_base_anneal_step": FINAL_BASE,
           "last_pretrain_tokens": pre[-1] * T,
           "learning_rate_values": None,
           "learning_rate_note": "not in the release; owed from the tech report. C8 and P4 "
                                 "cannot be specified without them, and the branch structure "
                                 "already suggests P4's clean form may be unreadable: the "
                                 "decay is a branch, not a point inside one.",
           "reference_set": {"dense": dense, "tail": tail, "anneal": anneal,
                             "n": len(dense) + len(tail) + len(anneal)}}
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
