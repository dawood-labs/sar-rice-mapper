"""Is there newer Sentinel-1 or Sentinel-2 imagery than the inputs we already hold? (read-only)

Why this exists
---------------
A map is only as recent as its newest radar pass and its newest clear optical view. Before anyone
starts Earth Engine exports to bring an AOI up to date, the cheap question comes first: *has the
satellite actually delivered anything new over this AOI since our last export?* This module answers
it from metadata only: it lists Sentinel-1 GRD slices (``audit.list_slices``) and Sentinel-2 scenes
(``optical_export.scene_dates``) and compares them with what is already on disk. Nothing is exported,
downloaded or written.

What "new" means
----------------
* **Sentinel-1**: per configured track (``s1.tracks`` of the AOI's config), the passes dated after the
  last pass of the radar run the analysis reads now (``config.analysis_run_dir``). Only configured
  tracks count: a pass of another track would not be exported by the pipeline anyway.
* **Sentinel-2**: acquisition dates after the newest per-date file already exported to the project's
  ``s2_dates_masks`` folder (local mirror and GCS listing; the later of the two). For each new date
  the check also reports whether Cloud Score+ exists yet for every scene of that day (a date exported
  before its score exists gets a ``clear`` band of 0, issue 32) and the share of the AOI that Cloud
  Score+ calls clear (``cs_cdf >= 0.6``, the threshold ``optical_export.best_date`` uses), so a reader
  sees at once how many of the new dates are worth having.

After the new inputs are built, two read-only checks show how much the OLD part of the season moved
(``compare-radar``: a new radar run against the old one, pass by pass; ``compare-series``: a new 5-day series
against the old one, window by window).

Use::

    python -m sar_pipeline.newest_imagery check --aois 13 28 39 [--end 2026-10-03]
    python -m sar_pipeline.newest_imagery clear-since --aois 3 4 --start 2026-09-01 --own-mask --out <csv>  # each date's clear %
    python -m sar_pipeline.newest_imagery best-clear --aois 0 --report <clear-since csv> --dest <folder>  # one per AOI
    python -m sar_pipeline.newest_imagery fetch-clear --aois 13 28 --report <check json>    # export dates >= 50 % clear
    python -m sar_pipeline.newest_imagery deliver-clear --aois 13 28 --report <check json>  # copy them to the delivery
    python -m sar_pipeline.newest_imagery compare-radar  --aois 13 --old v001_20260923 --new v002_20261002
    python -m sar_pipeline.newest_imagery inputs --aois 72 [--run v002_20261002] [--series-root <series folder>]
    python -m sar_pipeline.newest_imagery compare-series --aois 13 --old processed/_batch/<old series> \
        --new processed/_batch/<new series>
    python -m sar_pipeline.newest_imagery describe --aois 13 --dates 2026-10-03   # after the download: no-data /
        # clear / series-mask share, median NDVI, quick-look PNG (processed/_batch/s2_2026/qgis_review/inspect/)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as config_mod

#: Share of AOI pixels Cloud Score+ must call clear (``cs_cdf >= CLEAR_CDF``) for a date to count as
#: "mostly clear" in the report. Why 50 %: below that the date mostly adds cloud-masked pixels; the
#: number is for the report only and never selects or drops a date (every date is exported).
MOSTLY_CLEAR_PCT = 50.0
#: Cloud Score+ cut used for the AOI clear share, the same as ``optical_export.best_date``.
CLEAR_CDF = 0.6


def season_config(aoi_id: int, season_key: str = "monsoon2026") -> dict:
    """The AOI's (gitignored) config for the season, resolved against the repository."""
    return config_mod.load_config(config_mod.repo_root() / "config" / f"aoi{aoi_id}_{season_key}.yaml")


def run_last_dates(run_path) -> dict[str, pd.Timestamp]:
    """{track: date of its last pass} in a radar run's stack (``stack/track_*/dates.csv``)."""
    out = {}
    for d in sorted(Path(run_path, "stack").glob("track_*")):
        dates = pd.to_datetime(pd.read_csv(d / "dates.csv")["date_utc"])
        out[d.name.removeprefix("track_")] = dates.max().normalize()
    return out


def passes_after(slices: pd.DataFrame, after: dict[str, pd.Timestamp]) -> pd.DataFrame:
    """Acquisitions (track, UTC date) in ``slices`` later than the track's date in ``after``.

    ``slices`` has ``track_id``, ``datetime_utc``, ``platform`` (one row per GRD slice, as
    ``audit.list_slices`` returns). Tracks missing from ``after`` are ignored: only the configured
    tracks are exported. Kept free of Earth Engine so it can be tested on a small table."""
    cols = ["track_id", "date_utc", "platforms", "n_slices"]
    if slices is None or len(slices) == 0:
        return pd.DataFrame(columns=cols)
    s = pd.DataFrame(slices).copy()
    s["date_utc"] = pd.to_datetime(s["datetime_utc"]).dt.tz_localize(None).dt.normalize()
    s = s[s["track_id"].isin(list(after))]
    s = s[s["date_utc"] > s["track_id"].map(after)]
    if s.empty:
        return pd.DataFrame(columns=cols)
    g = s.groupby(["track_id", "date_utc"]).agg(platforms=("platform", lambda x: ";".join(sorted(set(map(str, x))))),
                                               n_slices=("platform", "size")).reset_index()
    return g[cols].sort_values(["track_id", "date_utc"]).reset_index(drop=True)


def s2_newest_local(aoi_key: str, folder: str = "s2_dates_masks") -> pd.Timestamp | None:
    """Newest date among the per-date Sentinel-2 files in the local mirror ``data/<folder>/<aoi>/``."""
    files = sorted((config_mod.repo_root() / "data" / folder / aoi_key).glob("*_S2_*.tif"))
    if not files:
        return None
    return max(pd.Timestamp(p.stem.rsplit("_S2_", 1)[1]) for p in files)


def s2_dates_gcs(cfg: dict, folder: str = "s2_dates_masks") -> list[pd.Timestamp]:
    """Dates of the per-date Sentinel-2 files on GCS (a listing; nothing is downloaded)."""
    from google.cloud import storage

    from . import auth

    prefix = f"{cfg['gcs']['base_folder']}/{folder}/{cfg['aoi']['key']}/"
    client = storage.Client(credentials=auth.credentials(cfg), project=cfg["auth"]["project"])
    return [pd.Timestamp(b.name.rsplit("_S2_", 1)[1][:10]) for b in client.list_blobs(cfg["gcs"]["bucket"], prefix=prefix)
            if b.name.endswith(".tif") and "_S2_" in b.name]


def s2_newest_gcs(cfg: dict, folder: str = "s2_dates_masks") -> pd.Timestamp | None:
    """Newest date among the per-date Sentinel-2 files on GCS (a listing; nothing is downloaded)."""
    dates = s2_dates_gcs(cfg, folder)
    return max(dates) if dates else None


def aoi_clear_pct(polygon_4326, dates, threshold: float = CLEAR_CDF) -> dict[str, float | None]:
    """Per date: percent of the AOI polygon that Cloud Score+ calls clear on that day's mosaic (no data = not clear).
    None when the day has no Cloud Score+ image at all. Metadata-sized request, nothing exported."""
    import ee

    from .optical_export import CLOUD_SCORE_COLLECTION

    region = ee.Geometry(polygon_4326)
    out = {}
    for d in dates:
        day = ee.Date(str(d)[:10])
        cs = ee.ImageCollection(CLOUD_SCORE_COLLECTION).filterBounds(region).filterDate(day, day.advance(1, "day"))
        if cs.size().getInfo() == 0:
            out[str(d)[:10]] = None
            continue
        frac = cs.select("cs_cdf").mosaic().gte(threshold).unmask(0) \
            .reduceRegion(ee.Reducer.mean(), region, 30, maxPixels=1e10).get("cs_cdf").getInfo()
        out[str(d)[:10]] = round(100 * float(frac or 0), 1)
    return out


def clear_since(aoi_id: int, start: str, end: str, season_key: str = "monsoon2026") -> pd.DataFrame:
    """Every Sentinel-2 date over the AOI from ``start`` (inclusive) to ``end`` (exclusive), with the share of the AOI
    Cloud Score+ calls clear and whether the date is already exported (``held_gcs``). Read-only.

    Why (user, 16 Oct 2026): for the AOIs without a clear September view the question is "which date, up to today, is
    the clearest, and how clear?", over the whole period, not only the dates after our newest export (``check``)."""
    import geopandas as gpd

    from . import optical_export as oe

    cfg = season_config(aoi_id, season_key)
    polygon = oe.aoi_geojson_2d(gpd.read_file(config_mod.aoi_path(cfg)))
    clouds = oe.scene_dates(polygon, start, end)
    t = pd.DataFrame({"date": sorted(clouds)})
    if not len(t):
        return t.assign(aoi=cfg["aoi"]["key"])
    clear = aoi_clear_pct(polygon, t["date"])
    held = {d.strftime("%Y-%m-%d") for d in s2_dates_gcs(cfg)}
    t["scene_cloud_pct_min"] = [round(clouds[d], 1) for d in t["date"]]
    t["aoi_clear_pct"] = [clear.get(str(d)[:10]) for d in t["date"]]
    t["held_gcs"] = [str(d)[:10] in held for d in t["date"]]
    t.insert(0, "aoi", cfg["aoi"]["key"])
    return t


def _own_mask_one(args) -> list[dict]:
    """Our own mask's kept share for one AOI's local per-date files (a worker process)."""
    aoi, dates = args
    t = describe_dates(int(str(aoi).removeprefix("aoi")), dates, png_dir=None)
    return [{"aoi": aoi, "date": r["date"], "own_mask_clear_pct": r.get("series_kept_pct")} for r in t.to_dict("records")]


def with_own_mask(t: pd.DataFrame, jobs: int = 0) -> pd.DataFrame:
    """Adds ``own_mask_clear_pct``: the share of the AOI our series mask keeps on that date (local file needed; NaN
    when the date is not on the pod).

    Why (16 Oct 2026): Cloud Score+ called 16 September 100 % clear over AOIs whose September view is a haze veil; our
    mask (QA60 + the blue-band haze test, the one the series and the rule use) keeps 0-45 % of them. The clear share
    the user is told must be the one the map can actually use."""
    from concurrent.futures import ProcessPoolExecutor

    from . import resources

    todo = [(a, list(g["date"])) for a, g in t.groupby("aoi", sort=False)]
    with ProcessPoolExecutor(jobs or resources.detect_resources().cpus) as ex:
        own = pd.DataFrame([r for rows in ex.map(_own_mask_one, todo) for r in rows])
    t = t.merge(own, on=["aoi", "date"], how="left") if len(own) else t.assign(own_mask_clear_pct=np.nan)
    # Both must agree (16 Oct, aoi12 on 1 October: a cloud edge with rainbow fringes that our mask kept at 88 % while
    # Cloud Score+ said 15 %): the smaller of the two; Cloud Score+ alone where the date is not on the pod.
    t["clear_pct_both"] = t[["aoi_clear_pct", "own_mask_clear_pct"]].min(axis=1, skipna=True)
    return t


def clear_summary(t: pd.DataFrame, cut: float = MOSTLY_CLEAR_PCT, col: str = "aoi_clear_pct") -> pd.DataFrame:
    """One row per AOI of a :func:`clear_since` table: the clearest date overall and in each month, and how many
    dates reach ``cut`` % and 80 % clear, by ``col`` (``clear_pct_both`` after :func:`with_own_mask`)."""
    t = t.dropna(subset=[col]).assign(month=lambda x: pd.to_datetime(x["date"]).dt.strftime("%b"))
    rows = []
    for aoi, g in t.groupby("aoi", sort=False):
        b = g.loc[g[col].idxmax()]
        r = {"aoi": aoi, "clearest_date": b["date"], "clearest_pct": b[col], "dates": len(g),
             f"dates_ge{cut:g}": int((g[col] >= cut).sum()), "dates_ge80": int((g[col] >= 80).sum())}
        for m, gm in g.groupby("month", sort=False):
            bm = gm.loc[gm[col].idxmax()]
            r[f"best_{m.lower()}"] = f"{bm['date']} ({bm[col]:g} %)"
        rows.append(r)
    return pd.DataFrame(rows)


def download_dates(aoi_id: int, dates, season_key: str = "monsoon2026", folder: str = "s2_dates_masks") -> list[Path]:
    """Copies the AOI's per-date files of ``dates`` from GCS to ``data/<folder>/<aoi>/`` (a file already there is kept).
    Why: our own mask (:func:`describe_dates`) reads local files, and most AOIs' files live only on GCS now."""
    from google.cloud import storage

    from . import auth

    cfg = season_config(aoi_id, season_key)
    key = cfg["aoi"]["key"]
    local = config_mod.repo_root() / "data" / folder / key
    local.mkdir(parents=True, exist_ok=True)
    want = {str(d)[:10] for d in dates}
    client = storage.Client(credentials=auth.credentials(cfg), project=cfg["auth"]["project"])
    out = []
    for b in client.list_blobs(cfg["gcs"]["bucket"], prefix=f"{cfg['gcs']['base_folder']}/{folder}/{key}/"):
        if b.name.endswith(".tif") and b.name.rsplit("_S2_", 1)[-1][:10] in want:
            target = local / b.name.rsplit("/", 1)[-1]
            if not target.exists():
                tmp = target.with_name(f".{target.name}.part")
                b.download_to_filename(str(tmp))
                tmp.replace(target)
            out.append(target)
    return out


def candidates(t: pd.DataFrame, oct_aois, min_cs: float = 50.0, per_aoi: int = 6) -> pd.DataFrame:
    """The dates of each AOI worth judging with our own mask: inside its window (October for ``oct_aois``,
    September for the others), Cloud Score+ at least ``min_cs`` %, the ``per_aoi`` best (and at least the best one)."""
    t = t.dropna(subset=["aoi_clear_pct"]).copy()
    d = pd.to_datetime(t["date"])
    is_oct = t["aoi"].map(lambda a: int(str(a)[3:]) in set(oct_aois))
    t = t[(is_oct & (d.dt.month == 10)) | (~is_oct & (d.dt.month == 9))]
    t = t.sort_values(["aoi", "aoi_clear_pct", "date"], ascending=[True, False, False])
    best = t.groupby("aoi").head(1)
    keep = t[t["aoi_clear_pct"] >= min_cs].groupby("aoi").head(per_aoi)
    return pd.concat([keep, best]).drop_duplicates(["aoi", "date"]).reset_index(drop=True)


def choose(t: pd.DataFrame, oct_aois, early_end: str = "2026-09-25", good: float = 80.0) -> pd.DataFrame:
    """One date per AOI (user, 18 Oct 2026): the AOIs of ``oct_aois`` (no clear September view) take their clearest
    October date; the others their clearest September date up to ``early_end``, unless none of those reaches ``good``
    % clear, then their clearest date after it (26-30 September), if that is clearer. Clear = ``clear_pct_both``."""
    col = "clear_pct_both" if "clear_pct_both" in t else "aoi_clear_pct"
    t = t.dropna(subset=[col]).assign(_d=lambda x: pd.to_datetime(x["date"]))
    rows = []
    for aoi, g in t.groupby("aoi", sort=False):
        g = g.sort_values([col, "date"], ascending=[False, False])
        if int(str(aoi)[3:]) in set(oct_aois):
            pick, why = g[g["_d"].dt.month == 10].head(1), "October (no clear September view)"
        else:
            s = g[g["_d"].dt.month == 9]
            early, late = s[s["_d"] <= pd.Timestamp(early_end)], s[s["_d"] > pd.Timestamp(early_end)]
            if len(early) and (early[col].iloc[0] >= good or not len(late) or early[col].iloc[0] >= late[col].iloc[0]):
                pick, why = early.head(1), f"September up to {early_end[-5:]}"
            else:
                pick, why = late.head(1), f"late September (nothing >= {good:g} % before)"
        if len(pick):
            rows.append(pick.assign(window=why))
    return pd.concat(rows, ignore_index=True).drop(columns="_d") if rows else t.iloc[:0]


def package_best(best: pd.DataFrame, dest: str, season_key: str = "monsoon2026", threads: int = 32) -> list[dict]:
    """Copies each AOI's chosen date on GCS (server side) to ``<base>/<dest>/<aoi name>_S2_<date>_clear<pct>.tif``, the
    AOI under its delivered name (``aoi<N>`` / ``b2_aoi<N>``), and writes ``index.csv`` beside them. Why (manager via
    the user, 18 Oct 2026): one clear September / October image per AOI, its AOI and date readable from the name."""
    from concurrent.futures import ThreadPoolExecutor

    from google.cloud import storage

    from . import auth
    from .analysis.rice_map_delivery import bucket_name

    cfg = season_config(int(str(best["aoi"].iloc[0])[3:]), season_key)
    client = storage.Client(credentials=auth.credentials(cfg), project=cfg["auth"]["project"])
    bucket = client.bucket(cfg["gcs"]["bucket"])
    base = cfg["gcs"]["base_folder"]

    def one(r):
        n = int(str(r["aoi"])[3:])
        name = bucket_name(n)
        src = f"{base}/s2_dates_masks/{r['aoi']}/{r['aoi']}_{r['date'][:7]}_S2_{r['date']}.tif"
        pct = r.get("clear_pct_both", r["aoi_clear_pct"])
        dst = f"{base}/{dest}/{name}_S2_{r['date']}_clear{int(round(pct))}pct.tif"
        blob = bucket.get_blob(src)
        if blob is None:
            return {"aoi_id": name, "date": r["date"], "state": "missing on GCS"}
        new = bucket.copy_blob(blob, bucket, dst)
        return {"aoi_id": name, "date": r["date"], "chosen_from": r.get("window", ""), "clear_pct": round(float(pct), 1),
                "clear_pct_cloud_score": r["aoi_clear_pct"], "clear_pct_own_mask": r.get("own_mask_clear_pct"),
                "file": dst.rsplit("/", 1)[-1], "state": "copied" if new.md5_hash == blob.md5_hash else "md5 differs"}

    with ThreadPoolExecutor(threads) as ex:
        rows = list(ex.map(one, [r for _, r in best.iterrows()]))
    idx = pd.DataFrame(rows).sort_values("aoi_id", key=lambda s: s.str.startswith("b2_").astype(int) * 10000
                                         + s.str.extract(r"(\d+)$")[0].astype(int))
    bucket.blob(f"{base}/{dest}/index.csv").upload_from_string(idx.to_csv(index=False), content_type="text/csv")
    return rows


def check_aoi(aoi_id: int, end: str, season_key: str = "monsoon2026") -> dict:
    """Everything newer than our inputs for one AOI: ``{"s1": DataFrame, "s2": DataFrame, ...}``. Read-only."""
    import geopandas as gpd

    from . import audit
    from . import optical_export as oe

    cfg = season_config(aoi_id, season_key)
    run = config_mod.analysis_run_dir(cfg)
    last = run_last_dates(run)
    start = (min(last.values()) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    s1 = passes_after(audit.list_slices(cfg, start=start, end=end), last)

    newest_local = s2_newest_local(cfg["aoi"]["key"])
    newest_gcs = s2_newest_gcs(cfg)
    newest = max(d for d in (newest_local, newest_gcs) if d is not None)
    polygon = oe.aoi_geojson_2d(gpd.read_file(config_mod.aoi_path(cfg)))
    s2_start = (newest + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    clouds = oe.scene_dates(polygon, s2_start, end)
    s2 = pd.DataFrame({"date": sorted(clouds)})
    if len(s2):
        cover = oe.cloud_score_coverage(polygon, s2_start, end)
        s2["scene_cloud_pct_min"] = [round(clouds[d], 1) for d in s2["date"]]
        s2["s2_images"] = [cover.get(d, {}).get("s2", 0) for d in s2["date"]]
        s2["cloud_score_images"] = [cover.get(d, {}).get("cloud_score", 0) for d in s2["date"]]
        s2["cloud_score_complete"] = s2["s2_images"] == s2["cloud_score_images"]
        clear = aoi_clear_pct(polygon, s2["date"])
        s2["aoi_clear_pct"] = [clear.get(d) for d in s2["date"]]
        s2["mostly_clear"] = s2["aoi_clear_pct"].fillna(-1) >= MOSTLY_CLEAR_PCT
    return {"aoi": cfg["aoi"]["key"], "radar_run": run.name, "s1_last": {k: str(v.date()) for k, v in last.items()},
            "s1_new": s1, "s2_newest_local": str(newest_local.date()) if newest_local is not None else None,
            "s2_newest_gcs": str(newest_gcs.date()) if newest_gcs is not None else None, "s2_new": s2}


# ---------------------------------------------------------------------------------------------
# After the update: how much did the old part of the inputs move?
#
# Why: a new radar run is a full re-export of the season (the multi-temporal speckle filter makes every
# pass depend on its three neighbours on each side, so the newest passes cannot be computed alone), and a
# new 5-day series is a new global smoothing fit. Both should leave the older part of the season (almost)
# where it was; these two checks show with numbers where it moved, before anyone switches an AOI.
# ---------------------------------------------------------------------------------------------

def _stack_dates(ds) -> list[str]:
    return [d.rsplit("_", 1)[1] for d in ds.descriptions]


def diff_stats(a, b, tol: float) -> dict:
    """Over pixels valid in both arrays: the median signed difference (``b - a``), the median and 99th-percentile
    absolute difference, and the percent of those pixels differing by more than ``tol``."""
    import numpy as np

    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    both = np.isfinite(a) & np.isfinite(b)
    if not both.any():
        return {"pixels": 0, "median_diff": None, "median_abs": None, "p99_abs": None, "pct_over_tol": None}
    signed = b[both] - a[both]
    d = np.abs(signed)
    return {"pixels": int(both.sum()), "median_diff": round(float(np.median(signed)), 4),
            "median_abs": round(float(np.median(d)), 4),
            "p99_abs": round(float(np.percentile(d, 99)), 4), "pct_over_tol": round(100 * float((d > tol).mean()), 2)}


def compare_radar_runs(aoi_id: int, old_run: str, new_run: str, season_key: str = "monsoon2026",
                       tol_db: float = 0.01) -> pd.DataFrame:
    """Per track, polarisation and pass date: the new run's values against the old run's (dB, single pixels, the
    stack as exported), plus the passes found in one run only (``in`` = old / new / both)."""
    import numpy as np
    import rasterio

    cfg = season_config(aoi_id, season_key)
    rows = []
    for t in [t["track_id"] for t in cfg["s1"]["tracks"]]:
        for pol in ("VV", "VH"):
            paths = [config_mod.run_dir(cfg, r) / "stack" / f"track_{t}" / f"stack_{pol}.vrt" for r in (old_run, new_run)]
            if not all(p.exists() for p in paths):
                continue
            with rasterio.open(paths[0]) as a, rasterio.open(paths[1]) as b:
                da, db = _stack_dates(a), _stack_dates(b)
                for d in sorted(set(da) | set(db)):
                    row = {"track": t, "pol": pol, "date": d, "in": "both" if d in da and d in db else
                           ("old" if d in da else "new")}
                    if row["in"] == "both":
                        x = a.read(da.index(d) + 1).astype("float32")
                        y = b.read(db.index(d) + 1).astype("float32")
                        for arr, nod in ((x, a.nodata), (y, b.nodata)):
                            if nod is not None:
                                arr[arr == nod] = np.nan
                        row.update(diff_stats(x, y, tol_db))
                    rows.append(row)
    return pd.DataFrame(rows)


def compare_series(aoi_id: int, old_root: str, new_root: str, name: str = "ndvi5d", tol: float = 0.02) -> pd.DataFrame:
    """Per 5-day window: the new series' fitted values against the old one's; for a window only the new series has,
    ``observed_pct`` = share of the grid with a real (clear) observation in it (from ``<aoi>_ndvi5d_raw.tif``)."""
    import numpy as np
    import rasterio

    key = f"aoi{aoi_id}"
    with rasterio.open(Path(old_root) / key / f"{key}_{name}.tif") as a, \
            rasterio.open(Path(new_root) / key / f"{key}_{name}.tif") as b, \
            rasterio.open(Path(old_root) / key / f"{key}_gapdays5d.tif") as old_gap:
        wa, wb, wg = list(a.descriptions), list(b.descriptions), list(old_gap.descriptions)
        rows = []
        for w in wa:
            if w not in wb:
                rows.append({"window": w, "in": "old"})
                continue
            x = a.read(wa.index(w) + 1).astype("float32")
            y = b.read(wb.index(w) + 1).astype("float32")
            x[x == a.nodata] = np.nan
            y[y == b.nodata] = np.nan
            gap = old_gap.read(wg.index(w) + 1) if w in wg else None
            rows.append({"window": w, "in": "both", **diff_stats(x, y, tol),
                         # how far the OLD value was from a real observation: a big change there is a filled guess
                         # replaced by the new date, not a measurement that moved
                         "old_gap_days_median": float(np.median(gap)) if gap is not None else None})
    # a window only the new series has: how much of the grid a clear view actually observed (the rest is filled)
    with rasterio.open(Path(new_root) / key / f"{key}_ndvi5d_raw.tif") as r:
        wr = list(r.descriptions)
        for w in wb:
            if w not in wa:
                raw = r.read(wr.index(w) + 1)
                rows.append({"window": w, "in": "new",
                             "observed_pct": round(100 * float((raw != r.nodata).mean()), 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# After a new date is downloaded: is it worth having?
#
# Why: the metadata check above scores a date with Cloud Score+ alone, over the AOI polygon. Once the file is on
# disk, three more things decide whether the date helps the series: how much of the AOI the scene actually covers
# (an AOI on a swath edge can be half empty, which is no data, not cloud), how much the series' own mask
# (``mask_experiment.VARIANTS``, default ``hyb40m1late``) keeps, and whether the kept pixels look like the season
# (median NDVI). One table row per date and a quick-look picture answer that before anyone rebuilds a series.
# ---------------------------------------------------------------------------------------------

#: Mask variant of the series the analysis reads now (``ANALYSIS_SERIES.txt`` points at an ``hyb40m1late`` folder).
SERIES_VARIANT = "hyb40m1late"


def date_quality(b2, b3, b4, b8, qa60, cs, variant: str = SERIES_VARIANT, cs_cut: float = 100 * CLEAR_CDF) -> dict:
    """Shares (percent of the given pixels, normally the AOI polygon) for one date's bands, already cut to the AOI.

    * ``no_data_pct``: pixels the scene does not cover (swath edge / outside the tile), by the series' data test
      (``ndvi_5day.data_mask``); these are missing, not cloudy.
    * ``cs_clear_pct``: pixels with data and Cloud Score+ ``clear`` >= ``cs_cut`` (60, as ``aoi_clear_pct``);
      ``None`` when the file's Cloud Score+ band is 0 everywhere (score did not exist at export, issue 32).
    * ``series_kept_pct``: pixels the series mask ``variant`` keeps (``ndvi_5day.clear_mask`` with its settings).
    * ``median_ndvi_kept``: median NDVI of the kept pixels (``None`` when none is kept).
    Pure numpy, no file access, so it can be tested on small arrays."""
    from .analysis import mask_experiment as me
    from .analysis import ndvi_5day as nd

    v = me.VARIANTS[variant]
    b2, b3, b4, b8, qa60, cs = (np.asarray(a, dtype="float32") for a in (b2, b3, b4, b8, qa60, cs))
    n = max(b4.size, 1)
    data = nd.data_mask(b3, b4, b8, v.get("b8_zero_water", False))
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = np.where(data, (b8 - b4) / (b8 + b4), np.nan)
    missing = nd.cloud_score_missing(cs, data)
    cs_min = None if (missing and v.get("cs_missing_unknown")) else v.get("cs_min")
    bits = 1 << 10 if v.get("qa60_mode") == "opaque" else (1 << 10) | (1 << 11)
    kept = nd.clear_mask(data, qa60, cs, b8, ndvi, cs_min, bits, v.get("keep_dark", False),
                         v.get("drop_haze", False), b2, b4)
    return {"no_data_pct": round(100 * float((~data).sum()) / n, 1),
            "cs_clear_pct": None if missing else round(100 * float((data & (cs >= cs_cut)).sum()) / n, 1),
            "series_kept_pct": round(100 * float(kept.sum()) / n, 1),
            "median_ndvi_kept": round(float(np.median(ndvi[kept])), 3) if kept.any() else None}


def describe_dates(aoi_id: int, dates, s2_dir: str = "data/s2_dates_masks",
                   png_dir: str | None = "processed/_batch/s2_2026/qgis_review/inspect",
                   variant: str = SERIES_VARIANT) -> pd.DataFrame:
    """:func:`date_quality` inside the AOI polygon for the given local per-date files, plus (with ``png_dir``) a
    quick-look ``aoi<N>_newdate_<date>.png`` per date: true colour (4-3-2) and 5-3-2 side by side, AOI outline in
    yellow, no-data pixels black. Reads local files only; nothing is exported."""
    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize

    from .optical_export import band_index

    cfg = season_config(aoi_id)
    root = config_mod.repo_root()
    rows = []
    for d in [str(x)[:10] for x in dates]:
        hits = sorted((root / s2_dir / f"aoi{aoi_id}").glob(f"*_S2_{d}.tif"))
        if not hits:
            rows.append({"date": d, "file": None})
            continue
        with rasterio.open(hits[0]) as ds:
            b = {k: ds.read(band_index(ds, k)).astype("float32") for k in ("B2", "B3", "B4", "B5", "B8", "QA60", "clear")}
            shapes = gpd.read_file(config_mod.aoi_path(cfg)).to_crs(ds.crs).geometry
            inside = rasterize(((g, 1) for g in shapes), out_shape=(ds.height, ds.width), transform=ds.transform,
                               fill=0, dtype="uint8").astype(bool)
            extent = (ds.bounds.left, ds.bounds.right, ds.bounds.bottom, ds.bounds.top)
        q = date_quality(*(b[k][inside] for k in ("B2", "B3", "B4", "B8", "QA60", "clear")), variant=variant)
        row = {"date": d, "file": str(hits[0].relative_to(root)), "size_mb": round(hits[0].stat().st_size / 1e6, 2), **q}
        if png_dir:
            row["png"] = str(_quicklook(aoi_id, d, b, shapes, extent, q, root / png_dir).relative_to(root))
        rows.append(row)
    return pd.DataFrame(rows)


def _quicklook(aoi_id, date, b, shapes, extent, q, out_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .review import _stretch

    empty = b["B4"] <= 0
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for a, (r, g, bl), title in zip(axes, (("B4", "B3", "B2"), ("B5", "B3", "B2")), ("true colour 4-3-2", "5-3-2")):
        img = np.dstack([_stretch(b[r]), _stretch(b[g]), _stretch(b[bl])])
        img[empty] = 0
        a.imshow(img, extent=extent, interpolation="nearest")
        shapes.boundary.plot(ax=a, color="yellow", linewidth=1)
        a.set_title(title, fontsize=10)
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"aoi{aoi_id} {date}: no data {q['no_data_pct']} %, Cloud Score+ clear {q['cs_clear_pct']} %, "
                 f"series mask keeps {q['series_kept_pct']} %, median NDVI kept {q['median_ndvi_kept']}", fontsize=10)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"aoi{aoi_id}_newdate_{date}.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    return p


def analysis_inputs(aoi_id: int, series_root: str, run_id: str | None = None, read_radar: bool = True) -> dict:
    """What the rule would read for an AOI: the radar run (and, with ``read_radar``, the last pass per track as
    ``radar_water.read_series`` actually returns it) and the raw Sentinel-2 dates of ``series_root`` (its date record).
    Why: after newer inputs were added beside the old ones, "the accepted AOIs still read the old inputs" must be
    shown, not assumed; and after a switch the same call shows the AOI now reads the new ones."""
    from .analysis import ndvi_5day as nd
    from .analysis import pixel_report as pr
    from .analysis import radar_water as rw

    loc = pr.locate(aoi_id, 0, season_key="monsoon2026", run_id=run_id)
    out = {"aoi": loc["aoi"], "radar_run": Path(loc["run"]).name}
    if read_radar:
        out["radar_last_pass"] = {t["track_id"]: str(pd.DatetimeIndex(dd).max().date())
                                  for t, (dd, _) in zip(loc["cfg"]["s1"]["tracks"], rw.read_series(aoi_id, run_id=run_id))}
    dates = nd.series_dates(series_root, loc["aoi"])
    out["series_root"] = str(series_root)
    out["series_dates"] = (f"{len(dates)} dates {dates[0]} .. {dates[-1]}" if dates
                           else "no date record: reads every local date")
    return out


def clear_dates_to_fetch(report: list[dict], min_clear: float = MOSTLY_CLEAR_PCT) -> dict[str, list[str]]:
    """From a ``check --json`` report: per AOI key, the new dates whose AOI is at least ``min_clear`` % clear (Cloud
    Score+) and whose Cloud Score+ is complete for every scene of the day (an incomplete day exports a ``clear``
    band of 0, issue 32: it is left for a later run)."""
    out = {}
    for r in report:
        ds = [d["date"][:10] for d in r["s2_new"]
              if d.get("aoi_clear_pct") is not None and d["aoi_clear_pct"] >= min_clear and d.get("cloud_score_complete")]
        if ds:
            out[r["aoi"]] = sorted(ds)
    return out


def fetch_dates(aoi_id: int, dates, season_key: str = "monsoon2026") -> list[dict]:
    """Starts the per-date exports of ``dates`` for one AOI exactly as the season's own S2 dates were made
    (``optical_export.export_image`` with ``BANDS_WITH_MASKS``, the AOI's grid, ``s2_dates_masks/<aoi>/``); a date
    already on GCS is skipped. Why (manager via the user, 12 Oct 2026): AOIs that had no clear September view get
    every newer date that is at least half clear."""
    from google.cloud import storage

    from . import auth
    from . import optical_export as oe

    cfg = season_config(aoi_id, season_key)
    key, bucket = cfg["aoi"]["key"], cfg["gcs"]["bucket"]
    prefix = cfg["gcs"]["base_folder"] + "/s2_dates_masks"
    grid_def = json.loads((config_mod.grid_dir(cfg) / "grid_def.json").read_text())
    w, s_, e, n = oe.grid_bounds_4326(grid_def)
    rect = {"type": "Polygon", "coordinates": [[[w, s_], [e, s_], [e, n], [w, n], [w, s_]]]}
    client = storage.Client(credentials=auth.credentials(cfg), project=cfg["auth"]["project"])
    existing = {b.name for b in client.list_blobs(bucket, prefix=f"{prefix}/{key}/")}
    todo = oe.dates_to_export(list(dates), lambda d: d[:7], existing, prefix, key)

    def submit_one(date):
        name = oe.object_name(prefix, key, date[:7], date)
        task = oe.export_image(date, grid_def, bucket, name, rect, oe.BANDS_WITH_MASKS)
        return {"aoi": key, "date": date, "gcs_uri": f"gs://{bucket}/{name}.tif", "task_id": task.id}

    return oe.submit_each(todo, submit_one, print)


#: Sub-folder of an AOI's delivery folder for the newer clear dates (user, 12 Oct 2026: a colleague wants them next
#: to the delivery). Not ``s2/``: ``rice_map_delivery.step_upload`` removes from ``s2/`` every date its MANIFEST does
#: not list, so a later upload would delete them there.
NEW_DATES_FOLDER = "s2_oct2026"


def deliver_new_dates(fetch: dict[str, list[str]], season_key: str = "monsoon2026") -> list[dict]:
    """Copies each fetched date (``clear_dates_to_fetch``) inside the bucket from ``s2_dates_masks/<aoi>/`` to the
    AOI's delivery folder ``<delivery>/<client name>/`` + :data:`NEW_DATES_FOLDER`, named as the client sees the AOI
    (``b2_aoi<N>`` for the second set). Server-side copy; a file already there is left as it is."""
    from google.cloud import storage

    from . import auth
    from .analysis import rice_map_delivery as rd

    rows = []
    client = None
    for key, dates in fetch.items():
        aoi = int(key[3:])
        cfg = season_config(aoi, season_key)
        if client is None:
            client = storage.Client(credentials=auth.credentials(cfg), project=cfg["auth"]["project"])
        b = client.bucket(cfg["gcs"]["bucket"])
        base = cfg["gcs"]["base_folder"]
        for d in dates:
            name = f"{key}_{d[:7]}_S2_{d}.tif"
            src = b.blob(f"{base}/s2_dates_masks/{key}/{name}")
            dst = f"{base}/{rd.DELIVERY}/{rd.bucket_name(aoi)}/{NEW_DATES_FOLDER}/{rd.bucket_name(aoi, name)}"
            if b.get_blob(dst) is None:
                b.copy_blob(src, b, dst)
                state = "copied"
            else:
                state = "already there"
            rows.append({"aoi": rd.bucket_name(aoi), "date": d, "gcs_uri": f"gs://{b.name}/{dst}", "state": state})
    return rows


def clear_on_date(date: str, aoi_folder: str = "data/aoi", threshold: float = CLEAR_CDF, source: str = "cs") -> pd.DataFrame:
    """Every AOI on ONE Sentinel-2 date: the share of the AOI the pass covers (``seen_pct``) and the share that Cloud
    Score+ calls clear (``clear_pct``, of the whole AOI), with ``clear_ac``. One Earth Engine request for all AOIs,
    no pixel is downloaded.

    Why (user, 31 Dec 2026): before a status update is run on a pass, the question is "with the cloud taken out, how
    many areas can this image really serve?"; asking AOI by AOI (:func:`clear_since`) takes minutes for 241 AOIs.

    ``source="scl"`` (user, 1 Jan 2027): Cloud Score+ arrives hours after the image; the image's own scene
    classification band is there at once. Clear = SCL classes 2, 4, 5, 6, 7, 11 (dark, vegetation, bare, water,
    unclassified, snow); not clear = no data, saturated, cloud shadow, clouds and cirrus (0, 1, 3, 8, 9, 10)."""
    import ee
    import geopandas as gpd

    from .analysis.rice_map_delivery import bucket_name
    from .optical_export import CLOUD_SCORE_COLLECTION, aoi_geojson_2d

    files = sorted(p for p in Path(aoi_folder).glob("aoi_*.gpkg") if p.stem.split("_")[1].isdigit())
    feats, acres = [], {}
    for p in files:
        g = gpd.read_file(p)
        key = int(p.stem.split("_")[1])
        acres[key] = float(g.to_crs(g.estimate_utm_crs()).area.sum() / 4046.8564224)
        feats.append(ee.Feature(ee.Geometry(aoi_geojson_2d(g)), {"aoi": key}))
    day = ee.Date(date)
    if source == "scl":
        from .optical_export import S2_COLLECTION

        m = ee.ImageCollection(S2_COLLECTION).filterDate(day, day.advance(1, "day")).select("SCL").mosaic()
        clear = m.remap([2, 4, 5, 6, 7, 11], [1, 1, 1, 1, 1, 1], 0)
    else:
        m = ee.ImageCollection(CLOUD_SCORE_COLLECTION).filterDate(day, day.advance(1, "day")).select("cs_cdf").mosaic()
        clear = m.gte(threshold)
    img = clear.unmask(0).rename("clear").addBands(m.mask().unmask(0).gt(0).rename("seen"))
    got = img.reduceRegions(ee.FeatureCollection(feats), ee.Reducer.mean(), 30).select(["aoi", "clear", "seen"], None, False)
    rows = [f["properties"] for f in got.getInfo()["features"]]
    t = pd.DataFrame(rows)
    if not (t["seen"].fillna(0) > 0).any():
        # the collection is filled tile by tile: the day can exist elsewhere while our tiles are still missing
        raise ValueError(f"no {source} image over the AOIs on {date} yet")
    t["aoi_id"] = [bucket_name(int(a)) for a in t["aoi"]]
    t["area_ac"] = [round(acres[int(a)], 3) for a in t["aoi"]]
    t["seen_pct"] = (100 * t["seen"].fillna(0)).round(1)
    t["clear_pct"] = (100 * t["clear"].fillna(0)).round(1)
    t["clear_ac"] = (t["area_ac"] * t["clear_pct"] / 100).round(3)
    return t[["aoi", "aoi_id", "area_ac", "seen_pct", "clear_pct", "clear_ac"]].sort_values("aoi").reset_index(drop=True)


SCL_COLOURS = ["000000", "ff0000", "2f2f2f", "643200", "00a000", "ffe65a", "0000ff", "808080", "c0c0c0", "ffffff",
               "64c8ff", "ff96ff"]  # SCL classes 0-11; 3 = shadow (brown), 8-9 = cloud (grey, white), 10 = cirrus (light blue)


def look_on_date(aois, date: str, out, size: int = 512) -> Path:
    """One row per AOI on one Sentinel-2 date: true colour, the image's SCL classes and the Cloud Score+ value side by
    side, straight from Earth Engine as small pictures (nothing is exported or kept).

    Why (1 Jan 2027): the SCL band and Cloud Score+ disagreed on 41 areas of one pass (SCL: almost no clear pixel;
    Cloud Score+: fully clear). Only the picture tells which test is right for that pass."""
    import io

    import ee
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import requests
    from PIL import Image

    from . import optical_export as oe

    day = ee.Date(date)
    s2 = ee.ImageCollection(oe.S2_COLLECTION).filterDate(day, day.advance(1, "day")).mosaic()
    cs = ee.ImageCollection(oe.CLOUD_SCORE_COLLECTION).filterDate(day, day.advance(1, "day")).select("cs_cdf").mosaic()
    fig, axes = plt.subplots(len(aois), 3, figsize=(12, 4 * len(aois)), squeeze=False)
    for row, a in zip(axes, aois):
        cfg = season_config(int(a))
        g = gpd.read_file(config_mod.aoi_path(cfg)).to_crs(4326)
        x0, y0, x1, y1 = g.total_bounds
        pad = 0.15 * max(x1 - x0, y1 - y0)
        box = ee.Geometry.Rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad])
        line = ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(ee.Geometry(oe.aoi_geojson_2d(g)))]), 1, 2) \
            .visualize(palette=["ffff00"])
        views = [("true colour", s2.visualize(bands=["B4", "B3", "B2"], min=0, max=3000)),
                 ("SCL (green/yellow/blue = clear; white, grey, light blue, brown = cloud, cirrus, shadow)",
                  s2.select("SCL").visualize(min=0, max=11, palette=SCL_COLOURS)),
                 ("Cloud Score+ (dark = cloud, white = clear)", cs.visualize(min=0, max=1))]
        for ax, (title, im) in zip(row, views):
            url = im.blend(line).getThumbURL({"region": box, "dimensions": size, "format": "png"})
            got = requests.get(url, timeout=120)
            if not got.ok:
                raise RuntimeError(got.text[:300])
            ax.imshow(Image.open(io.BytesIO(got.content)))
            ax.set_title(f"{cfg['aoi']['key']}  {date}\n{title}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return Path(out)


def pass_calendar(outline, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which Sentinel-2 passes crossed an outline (any vector file, e.g. all AOIs dissolved) between ``start`` and
    ``end``, and when each orbit comes next. Metadata only: no pixel is read.

    Why: before a status update is promised for a date, one must know which days the satellite really flew over the
    areas and which days it will fly next. An area is seen only by the orbits whose swath covers it, so the table is
    per relative orbit: its pass dates, the acres of the outline inside its swath, the tile cloud % of each pass, and
    the next expected dates (last pass + the orbit's own repeat, read from its pass dates, not assumed).

    Returns (passes, orbits): ``passes`` = one row per orbit and date (``acres`` under the swath, ``cloud_pct_min`` /
    ``cloud_pct_median`` of the tiles, ``satellite``); ``orbits`` = one row per orbit (``last``, ``repeat_days``,
    ``next_1``, ``next_2``, ``acres``)."""
    import ee
    import geopandas as gpd
    from shapely.geometry import shape
    from shapely.ops import unary_union

    from .optical_export import S2_COLLECTION

    g = gpd.read_file(outline).to_crs(4326)
    parts = g.explode(index_parts=False).reset_index(drop=True)
    acres = parts.to_crs(parts.estimate_utm_crs()).area / 4046.8564224
    pts = parts.representative_point()
    box = ee.Geometry.Rectangle([float(v) for v in g.total_bounds])
    col = ee.ImageCollection(S2_COLLECTION).filterBounds(box).filterDate(start, end)
    feats = ee.FeatureCollection(col.map(lambda i: ee.Feature(i.geometry(), {
        "t": i.get("system:time_start"), "orbit": i.get("SENSING_ORBIT_NUMBER"), "tile": i.get("MGRS_TILE"),
        "sat": i.get("SPACECRAFT_NAME"), "cloud": i.get("CLOUDY_PIXEL_PERCENTAGE")}))).getInfo()["features"]
    rows = []
    for f in feats:
        pr = f["properties"]
        rows.append({"date": pd.Timestamp(pr["t"], unit="ms").strftime("%Y-%m-%d"), "orbit": int(pr["orbit"]),
                     "satellite": pr["sat"], "cloud": float(pr["cloud"]), "geom": shape(f["geometry"])})
    t = pd.DataFrame(rows)
    out = []
    if not len(t):
        raise ValueError(f"no Sentinel-2 scene over the outline between {start} and {end}")
    # only tiles that hold at least one area count (the search box also returns tiles between the areas)
    t = t[[bool(pts.within(gm).any()) for gm in t["geom"]]]
    for (orbit, date), grp in t.groupby(["orbit", "date"]):
        swath = unary_union(list(grp["geom"]))
        inside = pts.within(swath).to_numpy()  # a whole area counts in or out by one inside point
        if inside.any():
            out.append({"orbit": orbit, "date": date, "satellite": "+".join(sorted(set(grp["satellite"]))),
                        "areas": int(inside.sum()), "acres": round(float(acres[inside].sum()), 1),
                        "cloud_pct_min": round(grp["cloud"].min(), 1), "cloud_pct_median": round(grp["cloud"].median(), 1)})
    passes = pd.DataFrame(out).sort_values(["date", "orbit"]).reset_index(drop=True)
    orbits = []
    stop = pd.Timestamp(end) - pd.Timedelta(days=1)  # predictions start after the last day searched
    for orbit, grp in passes.groupby("orbit"):
        # each satellite repeats an orbit on its own cycle; a satellite seen once in the window (an extra,
        # off-cycle pass) gives no cycle and is left out, so it cannot shift the expected dates
        nxt, rep = [], []
        for _sat, sg in grp.groupby("satellite"):
            d = pd.to_datetime(sg["date"]).sort_values()
            gap = d.diff().dt.days.dropna()
            if not len(gap):
                continue
            step = int(gap.median())
            rep.append(step)
            day = d.iloc[-1] + pd.Timedelta(days=step)
            while day <= stop:
                day += pd.Timedelta(days=step)
            nxt += [day, day + pd.Timedelta(days=step)]
        nxt = sorted(set(nxt))[:2] + [pd.NaT, pd.NaT]
        last = grp.sort_values("date").iloc[-1]
        orbits.append({"orbit": orbit, "acres": last["acres"], "passes": len(grp), "last": last["date"],
                       "repeat_days": "/".join(map(str, sorted(set(rep)))),
                       "next_1": nxt[0].strftime("%Y-%m-%d") if pd.notna(nxt[0]) else "",
                       "next_2": nxt[1].strftime("%Y-%m-%d") if pd.notna(nxt[1]) else ""})
    return passes, pd.DataFrame(orbits)


def plot_pass_calendar(passes: pd.DataFrame, orbits: pd.DataFrame, out, today: str | None = None) -> Path:
    """The pass calendar as one picture: a row per orbit, a dot per pass (colour = median tile cloud %), hollow dots
    for the next expected passes, a line on ``today``. Why: dates per orbit are read at a glance, a table is not."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 1.2 + 1.1 * len(orbits)))
    ys = {o: i for i, o in enumerate(orbits["orbit"])}
    d = pd.to_datetime(passes["date"])
    sc = ax.scatter(d, passes["orbit"].map(ys), c=passes["cloud_pct_median"], cmap="RdYlGn_r", vmin=0, vmax=60, s=260,
                    edgecolor="k", zorder=3)
    for x, y in zip(d, passes["orbit"].map(ys)):
        ax.annotate(x.strftime("%d %b"), (x, y), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=9)
    for r in orbits.itertuples():
        for n in (r.next_1, r.next_2):
            if not n:
                continue
            x = pd.Timestamp(n)
            ax.scatter([x], [ys[r.orbit]], s=260, facecolor="none", edgecolor="#0D47A1", lw=2, ls="--", zorder=3)
            ax.annotate(x.strftime("%d %b"), (x, ys[r.orbit]), xytext=(0, 14), textcoords="offset points", ha="center",
                        fontsize=9, color="#0D47A1")
    if today:
        ax.axvline(pd.Timestamp(today), color="k", ls=":")
        ax.annotate("today", (pd.Timestamp(today), len(ys) - 0.45), ha="center", fontsize=9)
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels([f"orbit {r.orbit}\n{r.acres:,.0f} ac" for r in orbits.itertuples()])
    ax.set_ylim(-0.6, len(ys) - 0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="x", alpha=0.3)
    fig.colorbar(sc, ax=ax, label="tile cloud % (median)", pad=0.01)
    ax.set_title("Sentinel-2 passes over the areas (filled) and the next expected passes (dashed)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return Path(out)


def main(argv=None) -> int:
    import argparse

    from . import auth

    p = argparse.ArgumentParser(prog="python -m sar_pipeline.newest_imagery", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "compare-radar", "compare-series", "inputs", "describe", "fetch-clear",
                                     "deliver-clear", "clear-since", "best-clear", "passes", "clear-on", "look"])
    p.add_argument("--outline", help="passes: vector file with the areas (see pass_calendar)")
    p.add_argument("--source", default="cs", choices=["cs", "scl"], help="clear-on: Cloud Score+ or the image's own SCL band")
    p.add_argument("--dest", help="best-clear: GCS folder under the base for the chosen images (none: only the table)")
    p.add_argument("--start", default="2026-09-01", help="clear-since: first date to list")
    p.add_argument("--own-mask", action="store_true", help="clear-since: also our own mask's clear share (local files)")
    p.add_argument("--report", help="fetch-clear: the JSON written by check --json; clear-since: a CSV it wrote")
    p.add_argument("--min-clear", type=float, default=MOSTLY_CLEAR_PCT, help="fetch-clear: AOI clear %% needed")
    p.add_argument("--dates", nargs="+", help="describe: the local per-date files to describe (YYYY-MM-DD)")
    p.add_argument("--series-root", default="processed/_batch/s2_2026_hyb40m1late",
                   help="inputs: the 5-day series folder to report on")
    p.add_argument("--run", help="inputs: an explicit radar run id (default: the pinned / analysis run)")
    p.add_argument("--aois", nargs="+", type=int, required=True)
    p.add_argument("--old", help="compare-*: the old radar run id / series root")
    p.add_argument("--new", help="compare-*: the new radar run id / series root")
    p.add_argument("--out", help="compare-*: write the table(s) to this CSV (AOI column added)")
    p.add_argument("--end", default=(pd.Timestamp.utcnow().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                   help="exclusive end of the search (default: tomorrow, UTC)")
    p.add_argument("--season", default="monsoon2026")
    p.add_argument("--json", help="also write the result to this JSON file")
    args = p.parse_args(argv)
    if args.step == "describe":
        if not args.dates:
            p.error("describe needs --dates")
        for a in args.aois:
            print(f"== aoi{a}")
            print(describe_dates(a, args.dates).to_string(index=False))
        return 0
    if args.step == "inputs":
        for a in args.aois:
            print(json.dumps(analysis_inputs(a, args.series_root, args.run)))
        return 0
    if args.step in ("compare-radar", "compare-series"):
        if not (args.old and args.new):
            p.error(f"{args.step} needs --old and --new")
        frames = []
        for a in args.aois:
            t = (compare_radar_runs(a, args.old, args.new, args.season) if args.step == "compare-radar"
                 else compare_series(a, args.old, args.new))
            frames.append(t.assign(aoi=f"aoi{a}"))
            print(f"== aoi{a}")
            print(t.to_string(index=False))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            pd.concat(frames, ignore_index=True).to_csv(args.out, index=False)
        return 0
    if args.step not in ("clear-since", "best-clear") or not args.report:
        auth.init_ee(season_config(args.aois[0], args.season))
    if args.step == "look":
        for d in args.dates:
            print(look_on_date(args.aois, d, Path(args.out).with_name(f"{Path(args.out).stem}_{d}.png")))
        return 0
    if args.step == "clear-on":
        best = None
        for d in args.dates:
            t = clear_on_date(d, source=args.source)
            c = t.set_index("aoi_id")["clear_pct"]
            best = c if best is None else pd.concat([best, c], axis=1).max(axis=1)
            if args.out:
                out = Path(args.out).with_name(f"{Path(args.out).stem}_{args.source}_{d}.csv")
                out.parent.mkdir(parents=True, exist_ok=True)
                t.to_csv(out, index=False)
            seen = t[t["seen_pct"] > 0]
            print(d, "AOIs under the pass:", len(seen), f"{seen['area_ac'].sum():,.0f} ac; clear {seen['clear_ac'].sum():,.0f} ac")
            for cut in (95, 80, 50):
                k = seen[seen["clear_pct"] >= cut]
                print(f"  clear >= {cut} %: {len(k)} AOIs, {k['area_ac'].sum():,.0f} ac")
        if len(args.dates) > 1:
            # the best of the dates per AOI: can these images together serve every area?
            ac = t.set_index("aoi_id")["area_ac"]
            for cut in (95, 80):
                print(f"best of {len(args.dates)} dates, clear >= {cut} %: {int((best >= cut).sum())} of {len(best)} AOIs, "
                      f"{ac[best >= cut].sum():,.0f} ac")
            print("below 95 % on every date:", best[best < 95].round(1).to_dict())
        return 0
    if args.step == "passes":
        passes, orbits = pass_calendar(args.outline, args.start, args.end)
        print(passes.to_string(index=False))
        print(orbits.to_string(index=False))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            passes.to_csv(args.out, index=False)
            orbits.to_csv(Path(args.out).with_name(Path(args.out).stem + "_orbits.csv"), index=False)
            print(plot_pass_calendar(passes, orbits, Path(args.out).with_suffix(".png"), pd.Timestamp.now("UTC").strftime("%Y-%m-%d")))
        return 0
    if args.step == "best-clear":
        from concurrent.futures import ThreadPoolExecutor

        from .analysis.qc_sowing import NO_CLEAR_SEPTEMBER

        cand = candidates(pd.read_csv(args.report), NO_CLEAR_SEPTEMBER)
        with ThreadPoolExecutor(32) as ex:
            list(ex.map(lambda g: download_dates(int(g[0][3:]), list(g[1]["date"])), cand.groupby("aoi")))
        best = choose(with_own_mask(cand), NO_CLEAR_SEPTEMBER)
        best.to_csv(Path(args.report).with_name(Path(args.report).stem + "_best.csv"), index=False)
        print(best.to_string(index=False))
        if args.dest:
            rows = package_best(best, args.dest, args.season)
            print(pd.Series([r["state"] for r in rows]).value_counts().to_dict())
        return 0
    if args.step == "clear-since":
        t = (pd.read_csv(args.report) if args.report else
             pd.concat([clear_since(a, args.start, args.end, args.season) for a in args.aois], ignore_index=True))
        col = "aoi_clear_pct"
        if args.own_mask:
            t, col = with_own_mask(t), "clear_pct_both"
        s = clear_summary(t, col=col)
        print(t.to_string(index=False))
        print(s.to_string(index=False))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            t.to_csv(args.out, index=False)
            s.to_csv(Path(args.out).with_name(Path(args.out).stem + "_summary.csv"), index=False)
        return 0
    if args.step == "deliver-clear":
        todo = clear_dates_to_fetch(json.loads(Path(args.report).read_text()), args.min_clear)
        todo = {k: v for k, v in todo.items() if int(k[3:]) in set(args.aois)}
        rows = deliver_new_dates(todo, args.season)
        print(json.dumps(rows, indent=1))
        print(f"{sum(r['state'] == 'copied' for r in rows)} copied, "
              f"{sum(r['state'] != 'copied' for r in rows)} already there")
        return 0
    if args.step == "fetch-clear":
        todo = clear_dates_to_fetch(json.loads(Path(args.report).read_text()), args.min_clear)
        rows = []
        for a in args.aois:
            if f"aoi{a}" in todo:
                rows += fetch_dates(a, todo[f"aoi{a}"], args.season)
        print(f"{len(rows)} exports started for {len(todo)} AOIs with a date >= {args.min_clear} % clear")
        print(json.dumps(rows, indent=1))
        return 0
    report = []
    for a in args.aois:
        r = check_aoi(a, args.end, args.season)
        print(f"== {r['aoi']}  radar run {r['radar_run']}  last passes {r['s1_last']}")
        print(r["s1_new"].to_string(index=False) if len(r["s1_new"]) else "   no new Sentinel-1 pass")
        print(f"   Sentinel-2 newest: local {r['s2_newest_local']}, GCS {r['s2_newest_gcs']}")
        print(r["s2_new"].to_string(index=False) if len(r["s2_new"]) else "   no new Sentinel-2 date")
        report.append({**{k: v for k, v in r.items() if k not in ("s1_new", "s2_new")},
                       "s1_new": json.loads(r["s1_new"].to_json(orient="records", date_format="iso")),
                       "s2_new": json.loads(r["s2_new"].to_json(orient="records", date_format="iso"))})
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
