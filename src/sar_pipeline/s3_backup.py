"""Move the pod's data to S3 and bring a part of it back: backup, verify, clear, restore.

Why this exists
---------------
The pod's disk is small and shared, and the working rule is that the pod keeps code and small essentials only: data
(inputs, intermediates, outputs) lives in the project's S3 folder. The older :mod:`sar_pipeline.storage_plan` does
the same against the first bucket the project used; this module is its simple S3 twin, built on the ``aws`` command
line tool so that it needs nothing but the usual ``AWS_*`` environment variables.

The four steps (run from the PROJECT folder's repository, ``sar-rice-mapper``)
---------------------------------------------------------------------------
1. ``backup --dest s3://bucket/prefix``: copies every file of the data folders (:data:`DATA_DIRS`, paths relative to
   the project folder) to ``<dest>/<same relative path>`` with ``aws s3 sync``. Symbolic links are not followed (their
   targets are backed up where they really are). Nothing is deleted anywhere.
2. ``verify --dest ...``: lists the destination once and compares every local file with it by name and size; writes
   ``logs/<name of dest>_manifest.csv`` (``path, bytes, s3_bytes, ok``).
3. ``clear --dest ... [--keep PATH ...]``: deletes from the pod ONLY the files the manifest marks ``ok`` and that
   still have the size it recorded; files under a ``--keep`` path stay. Empty folders are removed. S3 is never
   touched by this step.
4. ``restore --dest ... --under PATH``: copies ``<dest>/<PATH>`` back to the same place on the pod (files that are
   already there with the same size are skipped by ``aws s3 sync``).

Sizes are compared, not checksums: ``aws s3 sync`` uploads in parts, so the object's ETag is not the file's MD5.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]          # the project folder that holds the repository
DATA_DIRS = ("sar-rice-mapper/data", "sar-rice-mapper/processed", "data")


def local_files(dirs=DATA_DIRS, root: Path = PROJECT) -> dict[str, int]:
    """``{path relative to the project folder: bytes}`` of every regular file under ``dirs`` (links left out)."""
    out = {}
    for d in dirs:
        for base, _dirs, names in os.walk(root / d):
            for n in names:
                f = Path(base) / n
                if not f.is_symlink() and f.is_file():
                    out[str(f.relative_to(root))] = f.stat().st_size
    return out


def s3_files(dest: str) -> dict[str, int]:
    """``{path below dest: bytes}`` from one recursive listing of the destination."""
    dest = dest.rstrip("/")
    key0 = dest.split("/", 3)[3] + "/"                  # the prefix inside the bucket
    ls = subprocess.run(["aws", "s3", "ls", "--recursive", dest + "/"], check=True, capture_output=True, text=True)
    out = {}
    for ln in ls.stdout.splitlines():
        p = ln.split(maxsplit=3)
        if len(p) == 4 and p[3].startswith(key0):
            out[p[3][len(key0):]] = int(p[2])
    return out


def manifest_path(dest: str, root: Path = PROJECT) -> Path:
    return root / "sar-rice-mapper" / "logs" / f"{dest.rstrip('/').rsplit('/', 1)[1]}_manifest.csv"


def backup(dest: str, dirs=DATA_DIRS, root: Path = PROJECT) -> dict:
    """Step 1: ``aws s3 sync`` of each data folder to ``<dest>/<folder>/``. Returns the exit code per folder."""
    codes = {}
    for d in dirs:
        r = subprocess.run(["aws", "s3", "sync", "--no-follow-symlinks", "--only-show-errors", str(root / d),
                            f"{dest.rstrip('/')}/{d}/"])
        codes[d] = r.returncode
    return codes


def verify(dest: str, dirs=DATA_DIRS, root: Path = PROJECT) -> dict:
    """Step 2: every local file against the destination by name and size; writes the manifest."""
    loc, rem = local_files(dirs, root), s3_files(dest)
    t = pd.DataFrame({"path": list(loc), "bytes": list(loc.values())})
    t["s3_bytes"] = t["path"].map(rem)
    t["ok"] = t["bytes"] == t["s3_bytes"]
    m = manifest_path(dest, root)
    m.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(m, index=False)
    bad = t[~t["ok"]]
    return {"manifest": str(m), "files": len(t), "gb": round(t["bytes"].sum() / 1e9, 3), "ok": int(t["ok"].sum()),
            "not_ok": len(bad), "not_ok_gb": round(bad["bytes"].sum() / 1e9, 3), "examples": bad["path"].head(10).tolist()}


def clear(dest: str, keep=(), root: Path = PROJECT, dry_run: bool = False) -> dict:
    """Step 3: delete the verified files from the pod. A file goes only when the manifest says ``ok`` AND it still
    has the recorded size (a file changed after the check stays); anything under a ``keep`` path stays."""
    t = pd.read_csv(manifest_path(dest, root))
    keep = tuple(k.rstrip("/") for k in keep)
    gone = kept = changed = 0
    freed = 0
    for r in t[t["ok"]].itertuples():
        if any(r.path == k or r.path.startswith(k + "/") for k in keep):
            kept += 1
            continue
        f = root / r.path
        if not f.is_file() or f.is_symlink() or f.stat().st_size != r.bytes:
            changed += 1
            continue
        freed += r.bytes
        gone += 1
        if not dry_run:
            f.unlink()
    removed_dirs = 0
    if not dry_run:
        for d in sorted({str((root / p).parent) for p in t["path"]}, key=len, reverse=True):
            p = Path(d)
            while p != root and p.is_dir() and not any(p.iterdir()):
                p.rmdir()
                removed_dirs += 1
                p = p.parent
    return {"dry_run": dry_run, "deleted": gone, "freed_gb": round(freed / 1e9, 3), "kept_by_request": kept,
            "skipped_changed_or_missing": changed, "not_verified_left": int((~t["ok"]).sum()),
            "empty_folders_removed": removed_dirs}


def restore(dest: str, under: str, root: Path = PROJECT) -> int:
    """Step 4: bring ``<dest>/<under>`` back to ``<project>/<under>``."""
    under = under.strip("/")
    (root / under).mkdir(parents=True, exist_ok=True)
    return subprocess.run(["aws", "s3", "sync", "--only-show-errors", f"{dest.rstrip('/')}/{under}/",
                           str(root / under)]).returncode


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["backup", "verify", "clear", "restore"])
    p.add_argument("--dest", required=True, help="s3://bucket/prefix of the backup")
    p.add_argument("--keep", nargs="*", default=[], help="clear: paths (relative to the project folder) that stay")
    p.add_argument("--under", help="restore: path (relative to the project folder) to bring back")
    p.add_argument("--dry-run", action="store_true", help="clear: count only, delete nothing")
    a = p.parse_args(argv)
    if a.step == "backup":
        out = backup(a.dest)
    elif a.step == "verify":
        out = verify(a.dest)
    elif a.step == "clear":
        out = clear(a.dest, a.keep, dry_run=a.dry_run)
    else:
        out = {"exit": restore(a.dest, a.under)}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
