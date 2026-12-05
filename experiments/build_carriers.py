"""The carrier index: the top-5% indices of every concept profile, once, for every reading.

**Why an index rather than reading the tree each time.** A carrier set is the top 5% of the
squared mass of `concept` -- 7,373 of the 24 x 6,144 entries. Curves 1, 5 and 6 all take their
input from it, and so does every turnover, sharing and sparsity reading. Reading it from the tree
costs a 35-98 MB npz per (reference, twin, construct) for a 590 KB array: measured at **1-2 files
a minute** over a home connection, which is days for one curve, and ~7 s per array by ranged read
into the remote zip, which is eleven hours for curve 1 alone on half the battery. This builds the
index once where the bandwidth is -- 61 references x 2 twins x 188 constructs -- and every later
reading runs off a file of a few hundred megabytes.

**What it stores, per (reference, twin, construct).** Two index sets as `uint32`:

* `product` -- the top 5% over all 24 x 6,144 entries, which is the primary space for curve 1.
* `layer` -- the top 5% within the construct's verdict layer alone (6,144 entries, so 307),
  which is the space reported beside it.

Indices are into the flattened `(24, 6144)` array in C order, sorted ascending, so an overlap is
an `intersect1d` and nothing has to agree about ordering. The squared mass each set holds is
stored beside it, because curve 6 is that share and should not be recomputed from the indices.

**The verdict layer comes from the tree and never from a fallback** (`PLAN-Analysis` part 3): the
layer with the largest concept-profile norm at `pretrain_iter_0484865`, computed here and written
into the index, so a later reading cannot substitute layer 12 for a construct whose layer could
not be read. A construct whose layer cannot be computed is recorded as an error and has no
`layer` set -- it is not given a guess.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np
from profilebattery.paths import data_root, dataset_repo

REPO = dataset_repo()
D = data_root()
PREFIX = "validation/carriers"
K = 0.05
VERDICT_REF = "pretrain_iter_0484865"


def carriers(v: np.ndarray, k: float = K) -> tuple[np.ndarray, float]:
    """`(indices, share)` -- the top `k` of the squared mass, and the share it holds.

    Ties at the boundary are broken by index, which `argpartition` does not promise, so the
    selection is made with a full `argsort` on the negated mass: 147,456 entries is nothing, and
    a stable rule matters because two carrier sets are intersected across references.
    """
    f = np.abs(np.asarray(v, dtype=np.float64)).ravel() ** 2
    tot = f.sum()
    kk = max(1, int(round(k * f.size)))
    if not np.isfinite(tot) or tot <= 0:
        return np.zeros(0, dtype=np.uint32), float("nan")
    order = np.argsort(-f, kind="stable")[:kk]
    return np.sort(order).astype(np.uint32), float(f[order].sum() / tot)


def verdict_layer(concept: np.ndarray) -> int:
    """The layer with the largest concept-profile norm. No fallback, no tie-break clause here.

    The tie-break clause of `PLAN-Analysis` part 3 -- another layer winning at least 5% of
    bootstrap draws -- applies to how the layer is *reported*, and needs the per-core arrays. The
    index records the argmax and the per-layer norms, so the clause can be applied later without
    re-reading the tree.
    """
    n = np.linalg.norm(np.asarray(concept, dtype=np.float64), axis=1)
    return int(np.argmax(n))


def layers_of(concept: np.ndarray) -> list[float]:
    return [float(x) for x in np.linalg.norm(np.asarray(concept, np.float64), axis=1)]


def retrying(read, attempts: int = 4, log=print):
    """`read` with the retry every caller needs, so no caller can be the one without it.

    The verdict-layer pass in `main` was written without it and lost five constructs --
    `ListComp`, `LookupError`, `Match`, `MemoryError`, `ModuleNotFoundError`, a contiguous
    alphabetical block, which is the signature of failed reads and not of those constructs. One
    of them, `ListComp`, is among R1's six exploratory constructs. This is the fifth time in this
    programme that a fix was applied inside a function and not to the loop just outside it, so
    the retry now lives in one place and is wrapped around the reader itself.
    """
    def wrapped(ref, twin, c):
        for attempt in range(attempts):
            try:
                return read(ref, twin, c)
            except Exception as e:                           # noqa: BLE001
                if attempt == attempts - 1:
                    raise
                log(f"    retry {attempt + 1}/{attempts - 1} {ref}/{twin}/{c}: "
                    f"{type(e).__name__}")
                time.sleep(1.5 * (attempt + 1))
    return wrapped


def _entry(v, lay):
    """The index entry for one already-read profile."""
    pi, ps = carriers(v)
    e = {"product": pi, "product_share": ps}
    if lay is None:
        e["error"] = "no verdict layer for this construct; no layer carrier set written"
    else:
        li, ls = carriers(np.asarray(v)[lay])
        e.update({"layer": li, "layer_share": ls, "verdict_layer": lay})
    return e


def one_reference(ref: str, constructs, layer_of: dict, read, log=print, jobs: int = 0,
                  attempts: int = 4) -> dict:
    """Build the index for one reference. `read(ref, twin, construct) -> concept array`.

    `jobs` parallelises the **reads**, which are the whole cost -- the carrier computation is
    milliseconds. Each read is retried, because R0a measured that eight concurrent ranged reads
    against this dataset produce DNS failures (`ConnectError: nodename nor servname provided`) at
    about one in eight, and a failed read recorded as an error would enter a reading as a
    construct the tree cannot read. That happened once, on 48 constructs, and the retry is why it
    cannot happen again silently.
    """
    t0 = time.time()

    r = retrying(read, attempts, log=lambda *a: None) if attempts > 1 else read

    def work(job):
        twin, c = job
        try:
            return job, _entry(r(ref, twin, c), layer_of.get(c)), None
        except Exception as e:                               # noqa: BLE001
            return job, None, f"{type(e).__name__}: {e}"

    jobs_list = [(t, c) for t in ("twin1", "twin2") for c in constructs]
    if jobs and jobs > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            results = list(ex.map(work, jobs_list))
    else:
        results = [work(j) for j in jobs_list]

    out = {}
    for (twin, c), e, err in results:
        out[f"{twin}/{c}"] = e if e is not None else {"error": err}
    failed = sum(1 for v in out.values() if "product" not in v)
    log(f"  {ref}: {len(out)} entries in {time.time() - t0:.0f}s"
        + (f"  -- {failed} UNREAD" if failed else ""))
    return out


def save(ref: str, entries: dict, out_dir: pathlib.Path) -> pathlib.Path:
    """One npz per reference: `<twin>/<construct>` keys, plus a JSON sidecar of the scalars."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {}
    for key, e in entries.items():
        for space in ("product", "layer"):
            if space in e:
                arrays[f"{key}|{space}"] = e[space]
        meta[key] = {k: v for k, v in e.items() if not isinstance(v, np.ndarray)}
    p = out_dir / f"{ref}.npz"
    np.savez_compressed(p, **arrays)
    (out_dir / f"{ref}.json").write_text(json.dumps(meta, indent=1))
    return p


def load(ref: str, root: pathlib.Path) -> tuple[dict, dict]:
    """`(arrays, meta)` for one reference, as written by `save`."""
    with np.load(root / f"{ref}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads((root / f"{ref}.json").read_text())


def _reader_local(battery_root: pathlib.Path):
    """Read `concept` from an already-downloaded tree -- the Colab path."""
    def read(ref, twin, c):
        with np.load(battery_root / ref / twin / f"{c}.npz") as z:
            return np.asarray(z["concept"])
    return read


def _reader_ranged(token):
    """Read `concept` by ranged read into the remote zip -- the local path, slow but exact."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=token)

    def read(ref, twin, c):
        with fs.open(f"datasets/{REPO}/profiles/{ref}/{twin}/{c}.npz", "rb") as f:
            with np.load(f) as z:
                return np.asarray(z["concept"])
    return read


def verify(ref: str, constructs, root: pathlib.Path, read, log=print) -> dict:
    """Recompute two constructs' carrier sets from the tree and compare them to the index.

    The index is the input to curves 1, 5 and 6, so it is checked against the thing it was
    derived from rather than against itself: the arrays are re-read, the carriers recomputed, and
    every index and every share compared exactly. Exact, not approximate -- `carriers` is
    deterministic, so any difference is a defect and not a rounding.
    """
    arrays, meta = load(ref, root)
    out = {"reference": ref, "constructs": list(constructs), "checked": 0, "mismatch": []}
    for c in constructs:
        for twin in ("twin1", "twin2"):
            v = read(ref, twin, c)
            pi, ps = carriers(v)
            key = f"{twin}/{c}"
            if not np.array_equal(arrays[f"{key}|product"], pi):
                out["mismatch"].append(f"{key}: product indices differ")
            if not np.isclose(meta[key]["product_share"], ps, rtol=0, atol=0):
                out["mismatch"].append(
                    f"{key}: product share {meta[key]['product_share']!r} != {ps!r}")
            lay = meta[key].get("verdict_layer")
            if lay is not None:
                li, ls = carriers(np.asarray(v)[lay])
                if not np.array_equal(arrays[f"{key}|layer"], li):
                    out["mismatch"].append(f"{key}: layer indices differ")
                if not np.isclose(meta[key]["layer_share"], ls, rtol=0, atol=0):
                    out["mismatch"].append(f"{key}: layer share differs")
            out["checked"] += 1
    log(f"verify {ref}: {out['checked']} (twin, construct) pairs, "
        f"{len(out['mismatch'])} mismatch(es)")
    for m in out["mismatch"]:
        log(f"    {m}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(D / PREFIX))
    ap.add_argument("--tree", default=None,
                    help="a local profiles/ tree; omit to read ranged from the Hub")
    ap.add_argument("--only", default=None, help="comma-separated references")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--jobs", type=int, default=0, help="parallel reads per reference")
    ap.add_argument("--verify", default="For,NotImplemented",
                    help="two constructs to re-read from the tree and compare, after building")
    a = ap.parse_args()

    from experiments.run_s15 import references
    from profilebattery.record.remote import hub_token, quiet_hub
    quiet_hub()
    token = hub_token()

    refs = a.only.split(",") if a.only else references(token)
    read = _reader_local(pathlib.Path(a.tree)) if a.tree else _reader_ranged(token)
    read = retrying(read)
    out = pathlib.Path(a.out)

    # the verdict layers first, from the tree at one reference, so every reference's layer set
    # is cut at the same layer -- and so a missing layer is an error before 61 references of work
    from huggingface_hub import hf_hub_download
    twins = json.load(open(hf_hub_download(REPO, f"profiles/{VERDICT_REF}/TWINS.json",
                                           repo_type="dataset", token=token)))["constructs"]
    constructs = sorted(twins)
    layer_of, norms = {}, {}
    print(f"verdict layers from {VERDICT_REF}, {len(constructs)} constructs")
    for i, c in enumerate(constructs, 1):
        try:
            v = read(VERDICT_REF, "twin1", c)
            layer_of[c] = verdict_layer(v)
            norms[c] = layers_of(v)
        except Exception as e:                               # noqa: BLE001
            print(f"  {c}: no verdict layer ({type(e).__name__})")
        if i % 25 == 0:
            print(f"  {i}/{len(constructs)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    if len(layer_of) != len(constructs):
        missing = sorted(set(constructs) - set(layer_of))
        raise SystemExit(
            f"{len(missing)} of {len(constructs)} constructs have no verdict layer after "
            f"retries: {missing}. Every later reading at the verdict layer would be missing "
            f"them, so this refuses rather than build a partial index.")
    (out / "VERDICT_LAYERS.json").write_text(json.dumps(
        {"reference": VERDICT_REF, "rule": "argmax over layers of the concept-profile norm, "
         "computed from the tree; no fallback", "layer": layer_of, "layer_norms": norms},
        indent=1))
    print(f"-> {out / 'VERDICT_LAYERS.json'} ({len(layer_of)} of {len(constructs)})")

    for ref in refs:
        if (out / f"{ref}.npz").exists():
            print(f"  {ref}: already built")
            continue
        entries = one_reference(ref, constructs, layer_of, read, jobs=a.jobs)
        p = save(ref, entries, out)
        print(f"  -> {p} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)

    if a.verify:
        cs = [c for c in a.verify.split(",") if c]
        pick = list(dict.fromkeys(refs[:1] + refs[-1:]))
        checks = [verify(r, cs, out, read) for r in pick]
        (out / "VERIFY.json").write_text(json.dumps(checks, indent=1))
        bad = sum(len(c["mismatch"]) for c in checks)
        print(f"-> {out / 'VERIFY.json'}: {bad} mismatch(es)")
        if bad:
            raise SystemExit("the index does not match the tree it was built from")

    if a.upload:
        from huggingface_hub import HfApi
        HfApi(token=token).upload_folder(
            folder_path=str(out), path_in_repo=PREFIX, repo_id=REPO, repo_type="dataset",
            commit_message="the carrier index: top-5% indices in both spaces, 61 references")
        print(f"uploaded to {PREFIX}/")


if __name__ == "__main__":
    main()
