"""Bring the per-date Sentinel-2 files of many AOIs onto the pod: pod first, then Cloud Storage, then Earth Engine.

Why (user cost rule, 28 Nov 2026): a client request needs Sentinel-2 images up to the newest date for 226 AOIs, and most
AOIs have nothing on the pod any more (the data was backed up and cleared). Re-downloading what already exists in the
bucket costs nothing, fetching from Earth Engine costs money and time, so the order is fixed:

1. the pod (a file already there with the same size is never touched),
2. the live per-date folder of the bucket (``<base>/s2_dates_masks/aoi<ID>/``; every file from ``--start`` on),
3. Earth Engine through :func:`sar_pipeline.direct_fetch.s2_dates`, only for the dates after the last file we have.

What ``direct_fetch.s2_dates`` needs on disk for one AOI (found by reading it): the AOI config
(``config/aoi<ID>_monsoon2026.yaml``), the grid definition (``processed/aoi<ID>/monsoon2026/grid/grid_def.json``) and the
AOI outline (``data/aoi/aoi_<ID>.gpkg``). :func:`ensure_minimum` restores the last two from the backup manifests if
missing; the radar runs are not needed and are not restored.

Run::

    python -m sar_pipeline.analysis.harvest_data run --aois <csv> --workers 7 [--plan-only]
    python -m sar_pipeline.analysis.harvest_data qc-layers --prefix <folder under the base folder>
    python -m sar_pipeline.analysis.harvest_data inventory --aois <csv>
    python -m sar_pipeline.analysis.harvest_data upload --aois <csv> --to s3://<bucket>/<prefix>

It is resumable: a second ``run`` does only what is missing. Per AOI state lives in
``processed/_batch/s2_2026/harvest_status/state/aoi<ID>.json``, logs in ``logs/harvest_data/aoi<ID>.log``.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

START = "2026-06-01"
END_EXCLUSIVE = "2026-11-24"
NAME_RE = re.compile(r"^aoi(\d+)_\d{4}-\d\d_S2_(\d{4}-\d\d-\d\d)\.tif$")
ROOT = Path(__file__).resolve().parents[3]
STATUS = ROOT / "processed" / "_batch" / "s2_2026" / "harvest_status"
S2_DIR = ROOT / "data" / "s2_dates_masks"
LOG_DIR = ROOT / "logs" / "harvest_data"


# ----------------------------------------------------------------------------------------------- small helpers
def read_aois(csv_path) -> list[int]:
    """The internal AOI ids of the request list. Why: every path of the pipeline is built from the internal id."""
    import pandas as pd

    return [int(x) for x in pd.read_csv(csv_path)["internal"]]


def parse_name(name: str):
    """(internal id, date) of a per-date file name, or None. Why: dates are read from names, never opened."""
    m = NAME_RE.match(name)
    return (int(m.group(1)), m.group(2)) if m else None


def local_files(aoi: int, start: str = START, end: str = END_EXCLUSIVE, s2_dir: Path = S2_DIR) -> dict[str, Path]:
    """date -> file for the AOI's per-date files on the pod with start <= date < end. Why: the first thing every
    step asks is what is already here."""
    out = {}
    for p in sorted((s2_dir / f"aoi{aoi}").glob("*.tif")):
        r = parse_name(p.name)
        if r and r[0] == aoi and start <= r[1] < end:
            out[r[1]] = p
    return out


def day_after(date: str) -> str:
    """The next calendar day. Why: Earth Engine is asked only from the day after the last file we have."""
    import datetime as dt

    return (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()


def fetch_window(have_dates, start: str = START, end: str = END_EXCLUSIVE):
    """(start, end) to ask Earth Engine, or None when nothing can be missing. Why: the rule of this job is "from the
    day after the last existing date", so older gaps are never re-fetched."""
    first = day_after(max(have_dates)) if have_dates else start
    first = max(first, start)
    return (first, end) if first < end else None


def _log(aoi: int, msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"aoi{aoi}.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def state_path(aoi: int) -> Path:
    return STATUS / "state" / f"aoi{aoi}.json"


def read_state(aoi: int) -> dict:
    """The AOI's saved counters (restored / fetched dates and bytes, last error). Why: a second run must keep the
    counts of the first one, the files themselves do not say where they came from."""
    p = state_path(aoi)
    base = {"internal": aoi, "restored": [], "fetched": [], "restored_bytes": 0, "fetched_bytes": 0, "error": "",
            "missing_planned": None}
    if p.exists():
        base.update(json.loads(p.read_text()))
    return base


def write_state(aoi: int, st: dict) -> None:
    p = state_path(aoi)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(p)


# ----------------------------------------------------------------------------------------------- bucket access
def bucket_info():
    """(bucket, base folder, key file) from the project's storage module. Why: the names are private and live in
    config, not in tracked code."""
    from .. import storage_plan as sp

    return sp._bucket_and_base()


def list_live_s2(bucket, base: str, aois, start: str = START) -> dict[int, list[tuple[str, int, str]]]:
    """aoi -> [(date, size, object name)] of the live per-date folder, dates >= start. Why: one listing for all AOIs
    (21k objects) is far cheaper than one per AOI, and it shows exactly what exists in the bucket."""
    want = set(aois)
    out: dict[int, list] = {a: [] for a in want}
    for blob in bucket.list_blobs(prefix=f"{base}/s2_dates_masks/"):
        r = parse_name(blob.name.rsplit("/", 1)[-1])
        if r and r[0] in want and r[1] >= start:
            out[r[0]].append((r[1], blob.size, blob.name))
    return out


def manifest_lookup(paths) -> dict[str, tuple[int, str]]:
    """path -> (size, object name) from the backup manifests (newest round first). Why: the grid definition and the AOI
    outline are only in the backup rounds, whose manifests say where each file went."""
    from .. import storage_plan as sp

    out = {}
    want = set(paths)
    for r in sorted(sp.ROUNDS, reverse=True):
        if sp._manifest_path(sp.PROJECT, r).exists():
            m = sp._manifest(r, sp.PROJECT)
            for p, sz, g in m[["path", "size", "gcs"]].itertuples(index=False):
                if p in want and p not in out:
                    out[p] = (int(sz), g)
    return out


def _download(bucket, name: str, dest: Path) -> None:
    """Download through a temporary file, so an interrupted run never leaves a half file under the real name."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    bucket.blob(name).download_to_filename(str(tmp))
    tmp.replace(dest)


def minimum_paths(aoi: int, root: Path = ROOT) -> list[str]:
    """Project-relative files direct_fetch needs besides the config: grid definition and AOI outline. The outline path is
    read from the AOI's config because its name is zero-padded for small ids."""
    import yaml

    cfg = yaml.safe_load((root / "config" / f"aoi{aoi}_monsoon2026.yaml").read_text())
    return [f"processed/aoi{aoi}/monsoon2026/grid/grid_def.json", str(cfg["aoi"]["path"])]


def ensure_minimum(aoi: int, bucket, lookup: dict, root: Path = ROOT) -> list[str]:
    """Restores the files ``direct_fetch.s2_dates`` reads when they are not on the pod; returns what was restored.
    Why: most AOIs have no grid on the pod any more, and without it the fetch cannot start. The config is not in the
    backups (it is generated), so a missing one is an error."""
    if not (root / "config" / f"aoi{aoi}_monsoon2026.yaml").exists():
        raise FileNotFoundError(f"config/aoi{aoi}_monsoon2026.yaml missing")
    got = []
    for rel in minimum_paths(aoi):
        if (root / rel).is_file():
            continue
        hit = lookup.get(f"sar-rice-mapper/{rel}")
        if hit is None:
            raise FileNotFoundError(f"{rel} is neither on the pod nor in the backup manifests")
        _download(bucket, hit[1], root / rel)
        got.append(rel)
    return got


def restore_s2(aoi: int, rows, bucket, threads: int = 8, start: str = START, end: str = END_EXCLUSIVE,
               s2_dir: Path = S2_DIR) -> tuple[list[str], int, list[str]]:
    """Downloads the bucket's per-date files of one AOI (start <= date < end) that are not on the pod. Returns
    (dates restored, bytes, dates skipped because a different-size file is there). Why: reuse before Earth Engine;
    an existing file is never overwritten."""
    todo, odd = [], []
    for date, size, name in rows:
        if not start <= date < end:
            continue
        dest = s2_dir / f"aoi{aoi}" / name.rsplit("/", 1)[-1]
        if dest.is_file():
            if dest.stat().st_size != size:
                odd.append(date)
            continue
        todo.append((date, size, name, dest))
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda t: _download(bucket, t[2], t[3]), todo))
    return [t[0] for t in todo], sum(t[1] for t in todo), odd


# ----------------------------------------------------------------------------------------------- Earth Engine
def missing_dates(config: str, start: str, end: str, s2_dir: Path = S2_DIR) -> list[str]:
    """Dates Earth Engine has over the AOI in [start, end) that are not on the pod. One metadata request, no pixels.
    Why: the cost rule asks for the number of missing dates and a size estimate before any pixel is fetched."""
    import geopandas as gpd

    from .. import config as cm
    from .. import direct_fetch as df
    from .. import optical_export as oe

    cfg = cm.load_config(config)
    df._init(cfg)
    key = cfg["aoi"]["key"]
    poly = oe.aoi_geojson_2d(gpd.read_file(cm.aoi_path(cfg)))
    return [d for d in sorted(oe.scene_dates(poly, start, end)) if not (s2_dir / key / f"{key}_{d[:7]}_S2_{d}.tif").exists()]


def process_aoi_restore_only(aoi: int, live_rows, threads: int = 8, start: str = START,
                             end: str = END_EXCLUSIVE) -> dict:
    """Restores one AOI's bucket files in [start, end) and nothing else: no Earth Engine, no config or grid needed, and
    the saved state (whose counters feed the inventory) is not touched. Why: older dates (March-May) are copied from
    the bucket only; dates the bucket lacks must stay missing, and they must not count as part of the June-on harvest."""
    t0 = time.time()
    out = {"internal": aoi, "restored": [], "restored_bytes": 0, "error": "", "seconds": 0.0}
    try:
        bucket, _, _ = bucket_info()
        dates, nbytes, odd = restore_s2(aoi, live_rows, bucket, threads, start, end)
        out.update(restored=dates, restored_bytes=nbytes, differing=odd)
        _log(aoi, f"restore-only [{start}, {end}): {len(dates)} files ({nbytes / 1e6:.1f} MB); differing size, kept: {odd}")
    except Exception as e:                                     # noqa: BLE001 - recorded, the others go on
        out["error"] = f"{type(e).__name__}: {e}"[:500]
        _log(aoi, "ERROR " + traceback.format_exc())
    out["seconds"] = round(time.time() - t0, 1)
    return out


def process_aoi(aoi: int, live_rows, lookup: dict, plan_only: bool = False, threads: int = 8,
                start: str = START, end: str = END_EXCLUSIVE) -> dict:
    """One AOI end to end (minimum files, restore from the bucket, plan, fetch); never raises, the error is recorded.
    Why: a failed AOI must not stop the others, and a second run must redo only what is missing."""
    st = read_state(aoi)
    st["error"] = ""
    t0 = time.time()
    before = set(local_files(aoi, start, end))
    try:
        bucket, _, _ = bucket_info()
        got = ensure_minimum(aoi, bucket, lookup)
        _log(aoi, f"minimum files restored: {got or 'none needed'}")
        dates, nbytes, odd = restore_s2(aoi, live_rows, bucket, threads, start, end)
        st["restored"] = sorted(set(st["restored"]) | set(dates))
        st["restored_bytes"] += nbytes
        _log(aoi, f"restored {len(dates)} files ({nbytes / 1e6:.1f} MB) from the bucket; differing size, kept: {odd}")
        have = local_files(aoi, start, end)
        win = fetch_window(have, start, end)
        cfgp = f"config/aoi{aoi}_monsoon2026.yaml"
        if win is None:
            st["missing_planned"] = 0
        else:
            todo = missing_dates(cfgp, *win)
            sizes = [p.stat().st_size for p in have.values()]
            avg = sum(sizes) / len(sizes) if sizes else 0
            st["missing_planned"] = len(todo)
            st["estimate_mb"] = round(len(todo) * avg / 1e6, 1)
            _log(aoi, f"Earth Engine window {win}: {len(todo)} dates missing, estimate {st['estimate_mb']} MB")
            if todo and not plan_only:
                from .. import direct_fetch as df

                try:
                    df.s2_dates(cfgp, win[0], win[1], threads=threads)
                finally:
                    new = sorted(set(local_files(aoi, start, end)) - set(have))
                    st["fetched"] = sorted(set(st["fetched"]) | set(new))
                    st["fetched_bytes"] += sum(local_files(aoi, start, end)[d].stat().st_size for d in new)
                    _log(aoi, f"fetched {len(new)} files")
    except Exception as e:                                     # noqa: BLE001 - recorded, the others go on
        st["error"] = f"{type(e).__name__}: {e}"[:500]
        _log(aoi, "ERROR " + traceback.format_exc())
    st["seconds"] = round(time.time() - t0, 1)
    st["new_dates_this_run"] = sorted(set(local_files(aoi, start, end)) - before)
    write_state(aoi, st)
    return st


def run(aois, workers: int = 7, plan_only: bool = False, threads: int = 8, retry: bool = True,
        start: str = START, end: str = END_EXCLUSIVE, restore_only: bool = False) -> list[dict]:
    """All AOIs in a process pool, then one retry of the failures. Why: 226 AOIs in one to two hours. ``start`` / ``end``
    set the date window; ``restore_only`` copies bucket files and never calls Earth Engine. With ``plan_only`` and
    ``restore_only`` nothing is downloaded: the files and bytes that would be restored are only counted."""
    bucket, base, _ = bucket_info()
    t0 = time.time()
    live = list_live_s2(bucket, base, aois, start)
    print(f"listed the bucket in {time.time() - t0:.0f} s: {sum(len(v) for v in live.values())} files from {start}",
          flush=True)
    if restore_only:
        if plan_only:
            n = b = 0
            for a in aois:
                for d, sz, name in live.get(a, []):
                    f = S2_DIR / f"aoi{a}" / name.rsplit("/", 1)[-1]
                    if start <= d < end and not f.is_file():
                        n += 1
                        b += sz
            print(json.dumps({"plan_restore_only": True, "window": [start, end], "files_to_restore": n,
                              "gb": round(b / 1e9, 3)}))
            return []
        res = []
        with ProcessPoolExecutor(workers) as ex:
            futs = {a: ex.submit(process_aoi_restore_only, a, live.get(a, []), threads, start, end) for a in aois}
            for i, (a, f) in enumerate(futs.items(), 1):
                s_ = f.result()
                res.append(s_)
                print(f"[{i}/{len(aois)}] aoi{a} restored {len(s_['restored'])} {s_['seconds']} s {s_['error']}",
                      flush=True)
        failed = [s_["internal"] for s_ in res if s_["error"]]
        if failed and retry:                                   # one retry, like the full run
            print(f"retrying {len(failed)} failed AOIs once: {failed}", flush=True)
            redo = {x["internal"]: x for x in (process_aoi_restore_only(a, live.get(a, []), threads, start, end)
                                               for a in failed)}
            res = [redo.get(s_["internal"], s_) for s_ in res]
        return res
    lookup = manifest_lookup([f"sar-rice-mapper/{p}" for a in aois for p in minimum_paths(a)])

    def sweep(ids):
        res = []
        with ProcessPoolExecutor(workers) as ex:
            futs = {a: ex.submit(process_aoi, a, live.get(a, []), lookup, plan_only, threads, start, end) for a in ids}
            for i, (a, f) in enumerate(futs.items(), 1):
                s = f.result()
                res.append(s)
                print(f"[{i}/{len(ids)}] aoi{a} restored {len(s['restored'])} fetched {len(s['fetched'])} "
                      f"missing_planned {s['missing_planned']} {s['seconds']} s {s['error']}", flush=True)
        return res

    res = sweep(list(aois))
    failed = [s["internal"] for s in res if s["error"]]
    if failed and retry:
        print(f"retrying {len(failed)} failed AOIs once: {failed}", flush=True)
        redo = {s["internal"]: s for s in sweep(failed)}
        res = [redo.get(s["internal"], s) for s in res]
    return res


# ----------------------------------------------------------------------------------------------- field layers
def qc_layer_for(aoi_id: str, rel_names) -> str | None:
    """The relative object name ``<set folder>/<aoi_id>/<aoi_id>_fields_qc.gpkg`` among ``rel_names``, or None.
    Why: layers are named by the AOI's ``aoi_id`` (not its internal number) and sit in set folders whose names vary."""
    for n in rel_names:
        parts = n.split("/")
        if len(parts) >= 2 and parts[-1] == f"{aoi_id}_fields_qc.gpkg" and parts[-2] == aoi_id:
            return n
    return None


def restore_qc_layers(prefix: str, dest: Path, threads: int = 16, suffix: str = "_fields_qc.gpkg",
                      aoi_ids=None) -> dict:
    """Downloads every ``*suffix`` object under ``<base>/<prefix>/`` to ``dest`` keeping its sub-folders; a file already
    there with the same size is skipped. Why: the reviewed field layers are needed next to the new images."""
    bucket, base, _ = bucket_info()
    root = f"{base}/{prefix.strip('/')}/"
    rows = [(b.name[len(root):], b.size, b.name) for b in bucket.list_blobs(prefix=root) if b.name.endswith(suffix)]
    missing = []
    if aoi_ids is not None:                    # only the layers of these AOIs, found by aoi_id
        by = {r[0]: r for r in rows}
        pick = {i: qc_layer_for(i, by) for i in aoi_ids}
        missing = [i for i, n in pick.items() if n is None]
        rows = [by[n] for n in pick.values() if n is not None]
    todo = [(r, s, n) for r, s, n in rows if not ((dest / r).is_file() and (dest / r).stat().st_size == s)]
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda t: _download(bucket, t[2], dest / t[0]), todo))
    return {"in_bucket": len(rows), "downloaded": len(todo), "mb": round(sum(t[1] for t in todo) / 1e6, 1),
            "names": [r for r, _, _ in rows], "missing_aoi_ids": missing}


# ----------------------------------------------------------------------------------------------- inventory
def clear_share(path: Path, threshold: int = 60) -> float | None:
    """Share of valid pixels (band B8 > 0) whose band ``clear`` is >= threshold; None without valid pixels or when the
    bands are missing. Why: it says how much of the AOI a date shows, which decides the date to use."""
    import numpy as np
    import rasterio

    with rasterio.open(path) as ds:
        names = list(ds.descriptions)
        if "clear" not in names or "B8" not in names:
            return None
        b8 = ds.read(names.index("B8") + 1)
        cl = ds.read(names.index("clear") + 1)
    valid = b8 > 0
    n = int(valid.sum())
    return float(((cl >= threshold) & valid).sum() / n) if n else None


def best_date(shares: dict[str, float | None], min_share: float = 0.8):
    """(date, share): the latest date in 15-23 Nov with share >= min_share, else the date in 1-23 Nov with the highest
    share. Why: the request wants the newest good image, and when none is good, the best one."""
    good = [d for d, s in shares.items() if s is not None and d >= "2026-11-15" and s >= min_share]
    if good:
        d = max(good)
        return d, shares[d]
    ok = {d: s for d, s in shares.items() if s is not None and "2026-11-01" <= d <= "2026-11-23"}
    if not ok:
        return "", None
    d = max(ok, key=lambda k: (ok[k], k))
    return d, ok[d]


def inventory_row(aoi: int, aoi_id: str) -> dict:
    """One inventory line for an AOI (files from June, restored / fetched counts, November clear shares)."""
    files = local_files(aoi)
    st = read_state(aoi)
    shares = {d: clear_share(p) for d, p in files.items() if "2026-11-01" <= d <= "2026-11-23"}
    bd, bs = best_date(shares)
    late = {d: s for d, s in shares.items() if d >= "2026-11-10"}
    return {"internal": aoi, "aoi_id": aoi_id, "n_files_from_june": len(files),
            "first_date": min(files) if files else "", "last_date": max(files) if files else "",
            "n_restored_gcs": len(st["restored"]), "n_fetched_ee": len(st["fetched"]),
            "dates_nov10_23": ";".join(sorted(late)),
            "clear_share_nov10_23": ";".join(f"{d}:{'' if s is None else round(s, 3)}" for d, s in sorted(late.items())),
            "best_date": bd, "best_clear_share": "" if bs is None else round(bs, 3), "error": st["error"]}


def write_inventory(aois_csv, out: Path | None = None, workers: int = 12, only=None) -> Path:
    """Writes data_inventory.csv for the AOIs of the list (or only ``only``). Why: the same command serves one area
    now and all of them later."""
    import pandas as pd

    a = pd.read_csv(aois_csv)
    if only:
        a = a[a["internal"].isin(only)]
    out = out or STATUS / "data_inventory.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(inventory_row, [int(x) for x in a["internal"]], list(a["aoi_id"])))
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


# ----------------------------------------------------------------------------------------------- S3 upload
def upload_new(aois, to: str, stage_root: Path) -> dict:
    """Uploads only the files this job fetched from Earth Engine to ``<to>/aoi<ID>/`` with ``aws s3 sync`` (a folder of
    symbolic links holds just those files, so nothing restored is sent), then compares file counts and bytes."""
    to = to.rstrip("/")
    sent = 0
    expect: dict[int, tuple[int, int]] = {}
    for a in aois:
        names = [local_files(a, "0000", "9999")[d].name for d in read_state(a)["fetched"]
                 if d in local_files(a, "0000", "9999")]
        if not names:
            continue
        sd = stage_root / f"aoi{a}"
        sd.mkdir(parents=True, exist_ok=True)
        for n in names:
            link = sd / n
            if not link.exists():
                link.symlink_to((S2_DIR / f"aoi{a}" / n).resolve())
        subprocess.run(["aws", "s3", "sync", "--only-show-errors", str(sd), f"{to}/aoi{a}/"], check=True)
        expect[a] = (len(names), sum((S2_DIR / f"aoi{a}" / n).stat().st_size for n in names))
        sent += len(names)
    ls = subprocess.run(["aws", "s3", "ls", "--recursive", f"{to}/"], check=True, capture_output=True, text=True).stdout
    got: dict[int, list[int]] = {}
    for ln in ls.splitlines():
        parts = ln.split(maxsplit=3)
        m = re.search(r"/aoi(\d+)/", parts[3]) if len(parts) == 4 else None
        if m:
            g = got.setdefault(int(m.group(1)), [0, 0])
            g[0] += 1
            g[1] += int(parts[2])
    bad = {a: (e, got.get(a)) for a, e in expect.items() if got.get(a) != list(e)}
    return {"aois": len(expect), "files": sent, "bytes": sum(e[1] for e in expect.values()), "mismatch": bad}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["run", "qc-layers", "inventory", "upload"])
    p.add_argument("--aois", help="csv with an `internal` column (and `aoi_id`)")
    p.add_argument("--only", type=int, nargs="*", help="run: only these internal ids")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--threads", type=int, default=8, help="threads per AOI worker")
    p.add_argument("--plan-only", action="store_true", help="run: restore from the bucket and count what Earth Engine "
                   "would have to fetch, fetch nothing")
    p.add_argument("--start", default=START, help="run: first date to restore / fetch (default %(default)s)")
    p.add_argument("--end", default=END_EXCLUSIVE, help="run: end date, exclusive (default %(default)s)")
    p.add_argument("--restore-only", action="store_true", help="run: copy files from the bucket only, never fetch "
                   "from Earth Engine (with --plan-only: just count)")
    p.add_argument("--prefix", help="qc-layers: folder under the base folder")
    p.add_argument("--suffix", default="_fields_qc.gpkg", help="qc-layers: object-name ending to restore, e.g. "
                   "aoi1233_fields_qc.gpkg for one area")
    p.add_argument("--dest", help="qc-layers: local folder (default processed/_batch/s2_2026/<last part of prefix>)")
    p.add_argument("--to", help="upload: s3://bucket/prefix")
    p.add_argument("--stage", help="upload: folder for the link farm")
    a = p.parse_args(argv)
    if a.what == "qc-layers":
        dest = Path(a.dest) if a.dest else ROOT / "processed" / "_batch" / "s2_2026" / a.prefix.strip("/").rsplit("/", 1)[-1]
        ids_ = None
        if a.aois:
            import pandas as pd

            t = pd.read_csv(a.aois)
            if a.only:
                t = t[t["internal"].isin(a.only)]
            ids_ = [str(x) for x in t["aoi_id"]]
        r = restore_qc_layers(a.prefix, dest, suffix=a.suffix, aoi_ids=ids_)
        print(json.dumps({k: v for k, v in r.items() if k != "names"}))
        return 0
    ids = a.only or read_aois(a.aois)
    if a.what == "inventory":
        print(write_inventory(a.aois, only=a.only))
        return 0
    if a.what == "upload":
        print(json.dumps(upload_new(ids, a.to, Path(a.stage)), indent=1, default=str))
        return 0
    res = run(ids, a.workers, a.plan_only, a.threads, start=a.start, end=a.end, restore_only=a.restore_only)
    print(json.dumps({"aois": len(res), "failed": [(s["internal"], s["error"]) for s in res if s["error"]],
                      "restored_files": sum(len(s["restored"]) for s in res),
                      "restored_gb": round(sum(s["restored_bytes"] for s in res) / 1e9, 2),
                      "fetched_files": sum(len(s.get("fetched", [])) for s in res),
                      "fetched_gb": round(sum(s.get("fetched_bytes", 0) for s in res) / 1e9, 2),
                      "missing_planned": sum(s.get("missing_planned") or 0 for s in res),
                      "estimate_mb": round(sum(s.get("estimate_mb", 0) for s in res), 1)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
