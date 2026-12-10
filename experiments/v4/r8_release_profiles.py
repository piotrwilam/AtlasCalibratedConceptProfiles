"""R8 (Paper 1 v4): the released profiles -- the arrays a reader uses, for the 169, both twins, 61 references.

The full profile files (`profiles/<ref>/<twin>/<stem>.npz`, 427 GB) hold the means per core and
per scope, which follow from the record. The release holds the part a reader uses:

    twin1: concept, concept_se, A_mean, A_raw, B_raw; for the twelve constructs of D14 also
           concept_indented, concept_se_indented
    twin2: concept, concept_se; for the twelve also concept_indented

Every array is copied as stored (dtype and values); nothing is computed. The constructs are the
169 that are read (`CHECKS_ALL_CONSTRUCTS_v4.csv`, column `read`); the 19 that fail the read-site
gate get no released profile. File names are the stems of the full files, so the five built-in
names that collide with a grammar construct on a case-folding file system keep `__builtin`
(`profiles/names.py`). One file is not written: `pretrain_iter_0484865/twin1/For.npz` is in the
dataset since v1 as the full file, and v2 changes no file of v1.

Two things the full files do not hold, and so the release does not either: raw means on the
indented prompts, and an uncertainty or raw means for twin 2.

Reads the members by range requests, so about 38 GB is transferred, not 440 GB. Each file costs
one request to the Hub; the ranges come from storage directly.

    ATLAS_FULL_PROFILES=<account>/<dataset> PYTHONPATH=. python experiments/v4/r8_release_profiles.py OUT_DIR [--jobs 12] [--refs a,b]
        -> OUT_DIR/profiles/<ref>/<twin>/<stem>.npz, OUT_DIR/profiles/RELEASED_PROFILES.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import io
import json
import os
import pathlib
import threading
import time
import zipfile

import numpy as np

from profilebattery.paths import data_root

#: the dataset that holds the full profile files (`compute_profiles.py` writes them). The released
#: arrays were copied from the authors' working dataset, which is not public; point this at a
#: dataset of your own full files to make the same extract.
REPO = os.environ.get("ATLAS_FULL_PROFILES", "")
D = data_root()
CHECKS = D / "validation/paper1_v4/release/CHECKS_ALL_CONSTRUCTS_v4.csv"
TWELVE = ("Assert", "Delete", "For", "If", "Import", "ImportFrom", "Match", "Pass", "Raise",
          "Try", "While", "With")
MEMBERS = {"twin1": ("concept", "concept_se", "A_mean", "A_raw", "B_raw"),
           "twin2": ("concept", "concept_se")}
INDENTED = {"twin1": ("concept_indented", "concept_se_indented"), "twin2": ("concept_indented",)}
KEPT_FROM_V1 = ("pretrain_iter_0484865", "twin1", "For")
SUFFIXED = ("dict", "list", "set", "slice", "tuple")


def stem(c: str) -> str:
    return f"{c}__builtin" if c in SUFFIXED else c


class RangeFile(io.RawIOBase):
    """A remote file read by byte ranges from its signed storage URL.

    One request to the Hub resolves the file to that URL and gives its size; every range is then
    fetched from storage directly. `prefetch` loads a span in one request, so that `zipfile`'s
    many small reads of a member are served from memory.
    """

    def __init__(self, session, path, token):
        r = session.get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}",
                        headers={"authorization": f"Bearer {token}"}, allow_redirects=False,
                        timeout=60)
        if r.status_code not in (301, 302, 303, 307, 308):
            raise OSError(f"{path}: resolve gave {r.status_code}")
        self.url = r.headers["Location"]
        self.size = int(r.headers.get("X-Linked-Size") or 0)
        self.s, self.pos, self.spans = session, 0, []
        if not self.size:
            h = session.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
            self.size = int(h.headers["Content-Range"].split("/")[1])

    def prefetch(self, start, end):
        start, end = max(0, start), min(self.size, end)
        r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
        if r.status_code != 206 or len(r.content) != end - start:
            raise OSError(f"range {start}-{end} gave {r.status_code}, {len(r.content)} bytes")
        self.spans.append((start, r.content))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        for start, data in self.spans:
            if start <= self.pos and self.pos + n <= start + len(data):
                out = data[self.pos - start:self.pos - start + n]
                self.pos += n
                return out
        self.prefetch(self.pos, self.pos + max(n, 64 * 1024))
        return self.read(n)


def read_as_stored(session, token, ref, twin, c, names, attempts=8):
    """The named arrays of one full profile file, as stored. Returns (arrays, whole_file_bytes)."""
    path = f"profiles/{ref}/{twin}/{stem(c)}.npz"
    for i in range(attempts):
        try:
            f = RangeFile(session, path, token)
            if f.size <= 4 * 1024 * 1024:                     # twin 2: the whole file is small
                f.prefetch(0, f.size)
            else:
                f.prefetch(f.size - 256 * 1024, f.size)       # the central directory
            zf = zipfile.ZipFile(f)
            infos = sorted((zf.getinfo(f"{n}.npy") for n in names), key=lambda z: z.header_offset)
            if f.size > 4 * 1024 * 1024:
                spans = []
                for z in infos:                               # join members that lie together
                    lo, hi = z.header_offset, z.header_offset + z.compress_size + 4096
                    if spans and lo - spans[-1][1] < 1024 * 1024:
                        spans[-1][1] = hi
                    else:
                        spans.append([lo, hi])
                for lo, hi in spans:
                    f.prefetch(lo, hi)
            out = {}
            for n in names:
                with zf.open(f"{n}.npy") as m:
                    out[n] = np.lib.format.read_array(m)
            whole = f.spans[0][1] if f.size <= 4 * 1024 * 1024 else None
            return out, whole, sorted(zf.namelist())
        except Exception:                                     # noqa: BLE001
            if i == attempts - 1:
                raise
            time.sleep(min(60, 3 * 2 ** i))


_LOCAL = threading.local()


def _session():
    if not hasattr(_LOCAL, "s"):
        import requests
        _LOCAL.s = requests.Session()
    return _LOCAL.s


def one(token, out, ref, twin, c):
    dst = out / "profiles" / ref / twin / f"{stem(c)}.npz"
    if dst.exists():
        return "kept"
    names = MEMBERS[twin] + (INDENTED[twin] if c in TWELVE else ())
    arrays, whole, members = read_as_stored(_session(), token, ref, twin, c, names)
    for n, a in arrays.items():
        assert a.shape == (24, 6144), (ref, twin, c, n, a.shape)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    if whole is not None and members == sorted(f"{n}.npy" for n in names):
        tmp.write_bytes(whole)                                # the file holds exactly these arrays
    else:
        np.savez_compressed(tmp, **arrays)
    tmp.rename(dst)
    return "written"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--refs", default=None)
    args = ap.parse_args()
    if not REPO:
        raise SystemExit("set ATLAS_FULL_PROFILES to the dataset that holds the full profile files")
    from huggingface_hub import HfApi, get_token
    out = pathlib.Path(args.out)
    read = [r["construct"] for r in csv.DictReader(open(CHECKS)) if r["read"] == "True"]
    assert len(read) == 169, len(read)
    refs = (args.refs.split(",") if args.refs else sorted(
        f.path.split("/")[-1] for f in HfApi().list_repo_tree(REPO, repo_type="dataset",
                                                               path_in_repo="profiles")))
    token = get_token()
    jobs = [(ref, twin, c) for ref in refs for twin in ("twin1", "twin2") for c in read
            if (ref, twin, c) != KEPT_FROM_V1]
    done, failed, t0 = {"kept": 0, "written": 0}, [], time.time()
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(one, token, out, *j): j for j in jobs}
        for k, fut in enumerate(cf.as_completed(futs), 1):
            try:
                done[fut.result()] += 1
            except Exception as e:                            # noqa: BLE001
                failed.append([*futs[fut], repr(e)[:200]])
            if k % 500 == 0:
                print(f"{k}/{len(jobs)}  {done}  failed {len(failed)}  {time.time() - t0:.0f}s",
                      flush=True)
    doc = {"what": "the released profiles: arrays copied as stored from the full profile files",
           "constructs": len(read), "references": len(refs), "files_expected": len(jobs),
           "members": {k: list(v) for k, v in MEMBERS.items()},
           "members_for_the_twelve": {k: list(v) for k, v in INDENTED.items()},
           "the_twelve": list(TWELVE), "kept_from_v1": "/".join(KEPT_FROM_V1) + ".npz",
           "counts": done, "failed": failed, "script": "experiments/v4/r8_release_profiles.py"}
    (out / "profiles").mkdir(parents=True, exist_ok=True)
    (out / "profiles" / "RELEASED_PROFILES.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({"counts": done, "failed": len(failed)}))


if __name__ == "__main__":
    main()
