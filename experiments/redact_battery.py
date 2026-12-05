r"""The released battery: six third-party email addresses redacted, offsets recomputed.

`calibration/padding_pool.json` is harvested corpus code, and six of its fragments carry a
real person's email address. They are rendered into **1,909 of 557,990 prompts**. The recorded
battery keeps them -- the record was read on it and nothing in it changes -- and the released
battery replaces them, so the addresses are not published.

**Why the offsets have to be recomputed, and not merely the text replaced.** Every prompt
stores `n_tokens` and the token index of its read site, and the analysis reads at that index.
A placeholder of the same *character* length does not give the same *token* length:
`user@example.com` is three tokens where the six addresses are four to eleven, so each
redacted prompt loses one to eight tokens and every stored index after the padding is wrong
by that amount.

**The check that makes the recomputation safe.** The addresses sit in the padding, which
precedes the construct. If that is true of a prompt, the token sequence from the read site
onward is *identical* before and after redaction, and every index simply shifts by one
constant k = (old token count - new token count). This script asserts that identity per
prompt: it compares the two token tails and **refuses to write a prompt whose tail moved**.
So the recomputation is not trusted, it is verified, 1,909 times.

    .venv/bin/python experiments/redact_battery.py --staging <staging directory>
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import time

from experiments.atlas import D

#: the six addresses, from the systematic personal-data scan of the pool and the battery
MAILS = ("abcd@gmail.com", "events@mozilla.com", "j.p.g.l.m.rodrigues@gmail.com",
         "raphtee@google.com", "stuart@stuartbishop.net", "tai.sakuma@cern.ch")
PLACE = "user@example.com"
#: every stored field that is a token INDEX into the prompt, and so shifts with the padding
IDX = ("site_construct_token", "site_span_end", "site_last_token", "offset_from_start")
REPO, REVISION = "OpenCoder-LLM/OpenCoder-1.5B-Base-Checkpoints", "pretrain_iter_0008000"


def redact(text: str) -> str:
    for m in MAILS:
        text = text.replace(m, PLACE)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True)
    # added 5 Dec 2026 (Paper 1 v4): the corrected second filling lives in its own directory,
    # `phase_battery_v4/`, and carries 28 prompts with two of the six addresses
    ap.add_argument("--battery", default="phase_battery",
                    help="the battery directory under the data root to redact")
    a = ap.parse_args()
    out_root = pathlib.Path(a.staging).expanduser() / "AtlasOpenCoder" / a.battery
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)

    def ids(s):
        return tok(s, add_special_tokens=False)["input_ids"]

    touched = refused = checked = total = 0
    per_file = {}
    # `twin*` alone misses `alt/`, the nu arm -- 188 of the 964 sets CONTENT_HASHES
    # covers. The first run left 18 addresses there, which the verification caught.
    for src in sorted((D / a.battery).glob("*/*.jsonl.gz")):
        rel = src.relative_to(D / a.battery)
        rows, n_here = [], 0
        for line in gzip.open(src, "rt"):
            r = json.loads(line)
            total += 1
            if not any(m in r["text"] for m in MAILS):
                rows.append(r)
                continue
            old, new = r["text"], redact(r["text"])
            oi, ni = ids(old), ids(new)
            k = len(oi) - len(ni)
            sct = r.get("site_construct_token")
            if sct is not None:
                # the tail from the read site must be IDENTICAL, or the shift is not constant
                if sct - k < 0 or oi[sct:] != ni[sct - k:]:
                    refused += 1
                    rows.append(r)
                    continue
                checked += 1
            r = dict(r)
            r["text"] = new
            r["n_tokens"] = r["n_tokens"] - k
            for f in IDX:
                if r.get(f) is not None:
                    r[f] = r[f] - k
            for p in r.get("positions") or []:
                for f in ("token", "token_index", "index"):
                    if isinstance(p, dict) and isinstance(p.get(f), int):
                        p[f] = p[f] - k
            r["redacted"] = {"what": "third-party email addresses from the source corpus",
                             "placeholder": PLACE, "tokens_removed": k}
            rows.append(r)
            touched += 1
            n_here += 1
        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(dst, "wt") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        if n_here:
            per_file[str(rel)] = n_here
    print(f"  redacted {touched} prompts in {len(per_file)} sets "
          f"({checked} tail-identity checks passed)")
    if refused:
        print(f"  REFUSED {refused} prompts whose token tail moved -- left unredacted")
    print(f"  ({(time.time()-t0)/60:.1f} min)")
    (out_root / "REDACTION.json").write_text(json.dumps(
        {"what": "the released battery differs from the recorded one in these prompts only",
         "reason": "third-party email addresses in padding drawn from the source corpus",
         "placeholder": PLACE, "n_addresses": len(MAILS),
         "n_prompts": touched, "n_refused": refused,
         "n_prompts_total": total, "battery": a.battery,
         "arms": sorted({str(p.parent) for p in map(pathlib.Path, per_file)}), "per_set": per_file,
         "fields_recomputed": list(IDX) + ["n_tokens", "positions[].token"],
         "check": "for each prompt the token sequence from the read site onward is identical "
                  "before and after redaction, so every index shifts by one constant"},
        indent=1))
    print(f"-> {out_root / 'REDACTION.json'}")


if __name__ == "__main__":
    main()
