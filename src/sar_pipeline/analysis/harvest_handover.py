"""Hand-over package of the harvest-status result for the manager's quality check.

Why (28 Nov 2026): the final layer (``harvest_status_all.gpkg``) names its areas by the internal number, and the
manager needs one self-explaining folder: the layer with the areas' real names, a shapefile copy, the acres per area, the
clear Sentinel-2 images the labels were read on (and the other clear ones from 1 October), and a short README. The
folder is built locally first, checked, and only then uploaded by a person who has looked at it.

Steps::

    python -m sar_pipeline.analysis.harvest_handover package [--folder handover_2026-11]
    python -m sar_pipeline.analysis.harvest_handover check   [--folder handover_2026-11]
    python -m sar_pipeline.analysis.harvest_handover upload  [--folder handover_2026-11] [--dest harvest_status_2026-11] --dry-run
    python -m sar_pipeline.analysis.harvest_handover upload  [--folder handover_2026-11] [--dest harvest_status_2026-11]

``package`` never overwrites: it stops when the folder exists. The GeoPackage is a byte copy of the input whose
attribute table is changed with SQLite, so every geometry is bit-identical (``check`` proves it by comparing the stored
geometry blobs row by row). The upload never deletes anything in the bucket.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import harvest_status as hs

STATUS_DIR = hs.OUT
SRC_GPKG = STATUS_DIR / "harvest_status_all.gpkg"
SRC_ACRES = STATUS_DIR / "acres_by_area.csv"
DEFAULT_FOLDER = "handover_2026-11"
DEFAULT_DEST = "harvest_status_2026-11"
TABLE = "harvest_status_all"
GPKG_NAME = "harvest_status_2026-11.gpkg"
ZIP_NAME = "harvest_status_2026-11_shp.zip"
INDEX_START = "2026-10-01"
SEND_MIN_CLEAR = 0.80
COLUMNS = ["aoi_id", "src_row", "predicted", "status", "area_ac", "img_date", "review"]
SHP_TEXT_LIMIT = 254

README = """\
Rice harvest status, mid-November 2026 ({n_areas} areas, {n_polygons} polygons, {acres_total} acres)
Each rice polygon delivered earlier is labelled standing or harvested on the image date in img_date.
predicted: 175 = standing (Remaining Rice), 82 = harvested. status: the same in words. area_ac: acres.
Totals: standing {acres_standing} ac ({pct_standing} %), harvested {acres_harvested} ac ({pct_harvested} %).
A polygon holding both classes was cut into one polygon per class; all others keep their original shape. src_row = row of the original polygon.
review (empty = clear case; check these first): "close to the cut level" = weakest labels; "dipped after the map date but not bare: check" = kept standing;
"cut earlier, green again" = cut in October, regrown, labelled harvested; "earlier crop in the series" = a crop before the monsoon rice, judged from the bare field on;
"image date outside 15-23 Nov" = no clear image in that window, date used is in img_date; "may be trees" / "may be water" = may not be rice; "fewer than 3 pixels" = too small to rely on.
Files: output/ (GeoPackage, shapefile zip, acres_by_area.csv); s2/<area>/ = clear Sentinel-2 images from 1 October (s2_index.csv lists them, is_reference marks the image the label was read on).
Sentinel-2 bands: 1 B2, 2 B3, 3 B4, 4 B5, 5 B8, 6 B11, 7 B12. True colour 3-2-1; 5-3-2 view = bands 4-2-1 (harvested fields look pale, standing rice dark green).
"""


# ------------------------------------------------------------------------------------------------ small helpers
def natural_key(s: str):
    """Sort key that orders ``aoi2`` before ``aoi10``. Why: the manager reads the area list top to bottom."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def area_names(cfg: dict, internals) -> dict[int, str]:
    """{internal id: aoi_id} from the polygon-to-area table. Why: the package speaks in the areas' own names."""
    names = {int(a): hs.aoi_name(int(a), cfg) for a in internals}
    bad = [a for a, n in names.items() if not n]
    if bad:
        raise KeyError(f"no aoi_id for areas {bad}")
    return names


def package_paths(folder: Path) -> dict[str, Path]:
    return {"gpkg": folder / "output" / GPKG_NAME, "zip": folder / "output" / ZIP_NAME,
            "acres": folder / "output" / "acres_by_area.csv", "index": folder / "s2_index.csv",
            "readme": folder / "README.txt"}


# ------------------------------------------------------------------------------------------------ GeoPackage
def _envelope(blob):
    """(xmin, xmax, ymin, ymax) from a GeoPackage geometry header, or None when it has no envelope. Why: the layer's
    spatial-index triggers call ST_MinX and friends on every UPDATE; SQLite has no such functions, so the same
    values are read from the blob header here (the blob itself is never changed)."""
    import struct

    if blob is None or len(blob) < 8 or blob[:2] != b"GP":
        return None
    flags = blob[3]
    kind = (flags >> 1) & 7
    if kind == 0:
        return None
    return struct.unpack("<4d" if flags & 1 else ">4d", blob[8:40])


def _register_spatial_stubs(con) -> None:
    """Defines ST_IsEmpty / ST_MinX / ST_MaxX / ST_MinY / ST_MaxY for the spatial-index triggers (see _envelope)."""
    def empty(b):
        return int(b is None or (len(b) > 3 and bool(b[3] & 0b00010000)))

    def pick(i):
        return lambda b: (lambda e: None if e is None else e[i])(_envelope(b))

    con.create_function("ST_IsEmpty", 1, empty)
    for name, i in (("ST_MinX", 0), ("ST_MaxX", 1), ("ST_MinY", 2), ("ST_MaxY", 3)):
        con.create_function(name, 1, pick(i))


def rename_area_column(src: Path, dst: Path, names: dict[int, str]) -> None:
    """Copies ``src`` byte for byte to ``dst`` and, with SQLite only, turns the integer column ``aoi`` into the text
    column ``aoi_id`` holding the area names. Why not a GIS rewrite: reading and writing the layer would re-serialise
    every geometry; here the geometry blobs are never read or written, so they stay identical. The column keeps its
    position (the table definition is edited in place, which is the documented way to rename a column's type)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copyfile(src, dst)
    con = sqlite3.connect(dst)
    try:
        sql = con.execute("select sql from sqlite_master where type='table' and name=?", (TABLE,)).fetchone()[0]
        if '"aoi" INTEGER' not in sql:
            raise ValueError(f"unexpected table definition: {sql}")
        version = con.execute("pragma schema_version").fetchone()[0]
        con.execute("pragma writable_schema=on")
        con.execute("update sqlite_master set sql=replace(sql, '\"aoi\" INTEGER', '\"aoi_id\" TEXT') "
                    "where type='table' and name=?", (TABLE,))
        con.execute(f"pragma schema_version={version + 1}")
        con.execute("pragma writable_schema=off")
        con.commit()
        con.close()
        con = sqlite3.connect(dst)                         # reopen: the edited schema is read fresh
        _register_spatial_stubs(con)
        con.execute("create temp table m(internal integer primary key, name text)")
        con.executemany("insert into m values (?,?)", list(names.items()))
        con.execute(f'update "{TABLE}" set aoi_id=(select name from m where internal=cast("{TABLE}".aoi_id as integer))')
        con.commit()
        if con.execute("pragma integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("integrity check failed on the new GeoPackage")
    finally:
        con.close()


def geometry_identity(src: Path, dst: Path) -> dict:
    """Row-by-row proof that ``dst`` keeps ``src``'s geometry blobs and every other column. Compares the stored
    geometry bytes and the attributes by fid inside SQLite; ``aoi_id`` must map from ``aoi`` one to one."""
    con = sqlite3.connect(dst)
    try:
        con.execute("attach database ? as s", (str(src),))        # only read from
        q = lambda w: con.execute(  # noqa: E731 - tiny local helper
            f'select count(*) from main."{TABLE}" n join s."{TABLE}" o on o.fid=n.fid where {w}').fetchone()[0]
        n_new = con.execute(f'select count(*) from main."{TABLE}"').fetchone()[0]
        n_old = con.execute(f'select count(*) from s."{TABLE}"').fetchone()[0]
        joined = q("1")
        out = {"rows_new": n_new, "rows_old": n_old, "rows_joined_by_fid": joined,
               "geometry_blob_differs": q("n.geom is not o.geom"),
               "other_columns_differ": q("n.src_row is not o.src_row or n.predicted is not o.predicted or "
                                         "n.status is not o.status or n.area_ac is not o.area_ac or "
                                         "n.img_date is not o.img_date or n.review is not o.review"),
               "area_not_one_to_one": con.execute(
                   f'select count(*) from (select o.aoi a, count(distinct n.aoi_id) c from main."{TABLE}" n join '
                   f's."{TABLE}" o on o.fid=n.fid group by o.aoi having c>1)').fetchone()[0]}
        has_rtree = con.execute("select count(*) from main.sqlite_master where name=?",
                                (f"rtree_{TABLE}_geom",)).fetchone()[0]
        out["rtree_rows_differ"] = 0 if not has_rtree else con.execute(
            f'select count(*) from (select * from main."rtree_{TABLE}_geom" except '
            f'select * from s."rtree_{TABLE}_geom")').fetchone()[0]
        out["identical"] = (out["rtree_rows_differ"] == 0 and n_new == n_old == joined and out["geometry_blob_differs"] == 0
                            and out["other_columns_differ"] == 0 and out["area_not_one_to_one"] == 0)
        return out
    finally:
        con.close()


def write_shapefile_zip(gpkg: Path, zip_path: Path) -> dict:
    """The layer as a zipped shapefile (EPSG:4326). Why: some of the manager's tools read only shapefiles. Column
    names are all <= 10 characters, so none is shortened; the text widths are checked against the 254 limit."""
    import geopandas as gpd

    g = gpd.read_file(gpkg).drop(columns=["fid"], errors="ignore")
    longest = int(g["review"].fillna("").str.len().max())
    if longest > SHP_TEXT_LIMIT:
        raise ValueError(f"review text of {longest} characters does not fit a shapefile field")
    bad = [c for c in COLUMNS if len(c) > 10]
    if bad:
        raise ValueError(f"column names too long for a shapefile: {bad}")
    work = zip_path.parent / ".shp_build"
    if work.exists():
        raise FileExistsError(work)
    work.mkdir()
    stem = zip_path.name[:-len("_shp.zip")]
    g.to_file(work / f"{stem}.shp", driver="ESRI Shapefile", encoding="UTF-8")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(work.iterdir()):
            z.write(p, p.name)
    for p in work.iterdir():                                # the build folder is ours, made a moment ago
        p.unlink()
    work.rmdir()
    return {"features": len(g), "longest_review": longest}


# ------------------------------------------------------------------------------------------------ tables
def acres_table(src: Path, names: dict[int, str]) -> pd.DataFrame:
    """Per-area acres with the areas' names and a TOTAL row. Why: the manager checks areas one by one and wants the
    sum to match the layer."""
    t = pd.read_csv(src)
    t["aoi_id"] = t["aoi"].map(names)
    cols = ["aoi_id", "img_date", "polygons_in", "polygons_out", "polygons_cut", "acres_in", "acres_standing",
            "acres_harvested"]
    t = t[cols].sort_values("aoi_id", key=lambda s: s.map(natural_key)).reset_index(drop=True)
    tot = {"aoi_id": "TOTAL", "img_date": ""}
    for c in cols[2:]:
        tot[c] = round(float(t[c].sum()), 3) if "acres" in c else int(t[c].sum())
    return pd.concat([t, pd.DataFrame([tot])], ignore_index=True)[cols]


def readme_text(n_areas: int, n_polygons: int, standing: float, harvested: float) -> str:
    """The README with only its numbers filled in. Why: the text is fixed by the manager; numbers come from data."""
    total = standing + harvested
    return README.format(n_areas=n_areas, n_polygons=f"{n_polygons:,}", acres_total=f"{total:,.3f}",
                         acres_standing=f"{standing:,.3f}", pct_standing=f"{100 * standing / total:.1f}",
                         acres_harvested=f"{harvested:,.3f}", pct_harvested=f"{100 * harvested / total:.1f}")


def area_index(args) -> list[dict]:
    """Index rows of one area: every image from 1 October with the share of the buyer polygons' pixels the project
    mask keeps. Why a worker per area: each image is read once and the areas are independent."""
    aoi, name, ref, cfg, rows = args
    import rasterio

    files = hs.image_dates(aoi, cfg.get("images") or hs.DEFAULT_IMAGES, INDEX_START, None)
    if not files:
        return []
    polys = hs.buyer_polygons(aoi, cfg, rows)
    with rasterio.open(files[0][1]) as src:
        transform, shape = src.transform, (src.height, src.width)
    lab = hs.label_image(polys.to_crs(hs.METRIC_CRS), transform, shape).ravel()
    ids = np.flatnonzero(lab > 0)
    _, dates, _, _, share = hs.read_series(files, ids)
    out = []
    for (d, p), s in zip(files, share):
        iso = str(d.date())
        is_ref = iso == ref
        s = None if not np.isfinite(s) else float(s)
        out.append({"aoi_id": name, "date": iso, "clear_share": None if s is None else round(s, 4),
                    "is_reference": is_ref, "send": bool(is_ref or (s is not None and s >= SEND_MIN_CLEAR)),
                    "local_path": str(p), "name_in_package": f"s2/{name}/{name}_S2_{iso}.tif",
                    "bytes": p.stat().st_size})
    return out


def build_index(cfg: dict, names: dict[int, str], refs: dict[int, str], workers: int) -> pd.DataFrame:
    rows = hs.area_rows(cfg)
    jobs = [(a, names[a], refs[a], cfg, rows[a]) for a in sorted(names)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(area_index, jobs))
    df = pd.DataFrame([r for part in res for r in part])
    rank = {n: i for i, n in enumerate(sorted(df["aoi_id"].unique(), key=natural_key))}
    return df.assign(_r=df["aoi_id"].map(rank)).sort_values(["_r", "date"]).drop(columns="_r").reset_index(drop=True)


def index_summary(idx: pd.DataFrame, areas) -> dict:
    """Images to send, their size and per-area counts. Why: the manager decides on the upload from these numbers."""
    snd = idx[idx["send"]]
    per = snd.groupby("aoi_id").size().reindex(sorted(set(areas), key=natural_key)).fillna(0).astype(int)
    return {"images_total": len(idx), "images_to_send": len(snd), "gb_to_send": round(snd["bytes"].sum() / 1e9, 3),
            "per_area_min": int(per.min()), "per_area_median": float(per.median()), "per_area_max": int(per.max()),
            "areas_with_fewer_than_2": per[per < 2].to_dict(),
            "references_missing_file": int((idx["is_reference"]).sum() != len(set(idx["aoi_id"])))}


# ------------------------------------------------------------------------------------------------ package
def package(folder_name: str = DEFAULT_FOLDER, config: str = str(hs.DEFAULT_CONFIG), workers: int = 12) -> dict:
    """Builds the whole local package (see the module docstring). Stops if the folder exists: nothing is overwritten."""
    folder = STATUS_DIR / folder_name
    if folder.exists():
        raise FileExistsError(f"{folder} exists; give --folder another name")
    cfg = hs.load_config(config)
    acres = pd.read_csv(SRC_ACRES)
    names = area_names(cfg, acres["aoi"])
    paths = package_paths(folder)
    (folder / "output").mkdir(parents=True)
    rename_area_column(SRC_GPKG, paths["gpkg"], names)
    shp = write_shapefile_zip(paths["gpkg"], paths["zip"])
    table = acres_table(SRC_ACRES, names)
    table.to_csv(paths["acres"], index=False)
    refs = {int(a): str(d) for a, d in zip(acres["aoi"], acres["img_date"])}
    idx = build_index(cfg, names, refs, workers)
    idx.to_csv(paths["index"], index=False)
    con = sqlite3.connect(paths["gpkg"])
    n_poly = con.execute(f'select count(*) from "{TABLE}"').fetchone()[0]
    sums = dict(con.execute(f'select status, sum(area_ac) from "{TABLE}" group by status').fetchall())
    con.close()
    text = readme_text(len(names), n_poly, sums["standing"], sums["harvested"])
    text.encode("ascii")                                   # plain ASCII, by request
    paths["readme"].write_text(text)
    return {"folder": str(folder), "shapefile": shp, "polygons": n_poly, "acres": sums,
            "index": index_summary(idx, names.values())}


# ------------------------------------------------------------------------------------------------ check
def check(folder_name: str = DEFAULT_FOLDER) -> dict:
    """Re-opens the local package and reports what is in it, so a reviewer need not trust the build."""
    folder = STATUS_DIR / folder_name
    p = package_paths(folder)
    con = sqlite3.connect(p["gpkg"])
    cols = [r[1] for r in con.execute(f'pragma table_info("{TABLE}")')]
    n = con.execute(f'select count(*) from "{TABLE}"').fetchone()[0]
    by = {k: (c, round(a, 3)) for k, c, a in con.execute(
        f'select status, count(*), sum(area_ac) from "{TABLE}" group by status')}
    longest = con.execute(f'select max(length(review)) from "{TABLE}"').fetchone()[0]
    con.close()
    ac = pd.read_csv(p["acres"])
    tot = ac[ac["aoi_id"] == "TOTAL"].iloc[0]
    body = ac[ac["aoi_id"] != "TOTAL"]
    with zipfile.ZipFile(p["zip"]) as z:
        zi = {i.filename: i.file_size for i in z.infolist()}
    import pyogrio

    with zipfile.ZipFile(p["zip"]) as z:
        info = pyogrio.read_info(f"/vsizip/{p['zip']}/{[k for k in zi if k.endswith('.shp')][0]}")
    idx = pd.read_csv(p["index"])
    readme = p["readme"].read_text()
    return {"features": n, "columns": cols, "status_count_acres": by, "longest_review_chars": longest,
            "acres_csv_total_row": {k: tot[k] for k in ("polygons_out", "acres_in", "acres_standing", "acres_harvested")},
            "acres_csv_rows_sum_matches_total": bool(
                abs(body["acres_standing"].sum() - tot["acres_standing"]) < 1e-3
                and abs(body["acres_harvested"].sum() - tot["acres_harvested"]) < 1e-3
                and body["polygons_out"].sum() == tot["polygons_out"]),
            "acres_csv_equals_layer": bool(abs(tot["acres_standing"] - by["standing"][1]) < 0.05
                                           and abs(tot["acres_harvested"] - by["harvested"][1]) < 0.05
                                           and tot["polygons_out"] == n),
            "geometry_identity": geometry_identity(SRC_GPKG, p["gpkg"]),
            "zip_contents": zi, "shapefile_features": info["features"], "shapefile_fields": list(info["fields"]),
            "readme_lines": len(readme.splitlines()), "readme_ascii": readme.isascii(),
            "s2_index": index_summary(idx, set(ac["aoi_id"]) - {"TOTAL"})}


# ------------------------------------------------------------------------------------------------ upload
def upload_list(folder: Path) -> list[tuple[str, Path, int]]:
    """(name inside the destination folder, local file, bytes) of everything to send: output/*, README, the index and
    every image marked ``send``."""
    p = package_paths(folder)
    items = [(f"output/{f.name}", f) for f in sorted((folder / "output").iterdir()) if f.is_file()]
    items += [("README.txt", p["readme"]), ("s2_index.csv", p["index"])]
    idx = pd.read_csv(p["index"])
    items += [(r.name_in_package, Path(r.local_path)) for r in idx[idx["send"]].itertuples()]
    return [(n, f, f.stat().st_size) for n, f in items]


def upload(folder_name: str = DEFAULT_FOLDER, dest: str = DEFAULT_DEST, dry_run: bool = False, threads: int = 32,
           bucket=None, base: str | None = None, key: str | None = None) -> dict:
    """Sends the package to ``<base folder>/<dest>/`` in the bucket and checks it. An object that already has the same
    size is skipped; nothing is ever deleted. ``bucket`` / ``base`` can be passed (tests use a fake bucket); otherwise
    they come from an area's config exactly as the rice-map delivery reads them. With ``dry_run`` the bucket is not
    touched at all."""
    folder = STATUS_DIR / folder_name
    items = upload_list(folder)
    if dry_run:
        return {"dry_run": True, "files": len(items), "gb": round(sum(s for _, _, s in items) / 1e9, 3)}
    if bucket is None:
        from . import rice_map_delivery as rmd

        first = int(pd.read_csv(SRC_ACRES)["aoi"].iloc[0])
        bucket, base = rmd._bucket(first, key)
    prefix = f"{base}/{dest}"
    have = {b.name: b.size for b in bucket.list_blobs(prefix=prefix + "/")}

    def up(it):
        name, f, size = it
        if have.get(f"{prefix}/{name}") == size:
            return 0
        bucket.blob(f"{prefix}/{name}").upload_from_filename(str(f))
        return 1

    with ThreadPoolExecutor(threads) as ex:
        sent = sum(ex.map(up, items))
    now = {b.name: b.size for b in bucket.list_blobs(prefix=prefix + "/")}
    bad = [n for n, _, s in items if now.get(f"{prefix}/{n}") != s]
    return {"dry_run": False, "files": len(items), "uploaded_now": sent, "skipped_same_size": len(items) - sent,
            "bytes_local": sum(s for _, _, s in items),
            "bytes_in_bucket_for_these": sum(now.get(f"{prefix}/{n}", 0) for n, _, _ in items),
            "missing_or_wrong_size": bad[:20], "n_bad": len(bad)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["package", "check", "upload"])
    p.add_argument("--folder", default=DEFAULT_FOLDER, help="package folder name under the harvest-status folder")
    p.add_argument("--dest", default=DEFAULT_DEST, help="upload: folder name under the bucket's base folder")
    p.add_argument("--dry-run", action="store_true", help="upload: only count what would be sent")
    p.add_argument("--config", default=str(hs.DEFAULT_CONFIG))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args(argv)
    if a.step == "package":
        r = package(a.folder, a.config, a.workers)
    elif a.step == "check":
        r = check(a.folder)
    else:
        r = upload(a.folder, a.dest, a.dry_run)
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
