"""Standing or harvested, on a reference day, for every polygon of a buyer's rice layer.

Why this module exists
----------------------
A buyer holds a layer of rice polygons (EPSG:4326, single-part, attribute ``predicted`` = 7) that were standing rice
at the start of October. For a reference day in mid-November they want each polygon labelled STANDING or HARVESTED.
Their polygons are DISSOLVED groups of fields: one polygon can hold several real fields, and some of those fields may
be cut while their neighbours still stand. Deciding per pixel is too noisy, deciding per whole polygon hides the
mixed ones. So (project owner's decisions, kept as they are):

1. A buyer polygon is divided into PARTS along the real field boundaries (a separate field layer per area). What is
   left between fields is attached to the neighbouring part with the longest shared boundary, so the parts tile the
   polygon exactly. Without a field layer the polygon is one part.
2. Each part is labelled as one unit from the median NDVI of its interior pixels on clear dates, with the project's
   ground-checked field rule :func:`sar_pipeline.analysis.crop_stage.field_status` (used as it is, never re-tuned).
   Radar is not used.
3. Where all parts of a polygon agree, the polygon is written back with its EXACT original geometry object. Where they
   differ, it is cut into one polygon per label (same-label neighbours merged again, single-part pieces).
4. Output codes are the official Harvest Monitoring codes: 175 = standing ("Remaining Rice"), 82 = harvested.
5. Image zones (owner, 28 Nov 2026): in some areas the field layer holds each large polygon as ONE field, yet part
   of it may be cut. Every part larger than ZONE_MIN_PART_ACRES is therefore examined: each pixel gets a provisional
   label from the same rule on its 3x3-smoothed NDVI series (only the part's own clear pixels), 4-connected groups of
   equal label become zones, zones under ZONE_MIN_ACRES are absorbed by their neighbour, and a part left with two or
   more zones is replaced by them. Each zone is then labelled like any other part, from its own median curve, so
   the provisional pixel map only draws outlines. ``--no-zones`` switches this off.
6. A buyer polygon that is a single part has nobody to inherit a label from, so it is judged on whatever pixels it
   has (at least one); parts with siblings need MIN_PART_PIXELS pixels, else they inherit.
7. Clear views come from the project's haze-tested mask (``ndvi_5day.clear_mask`` with the options of
   ``mask_experiment.VARIANTS[crop_stage.VARIANT]``, see :func:`project_clear`), for every pixel, every date and the
   reference day; Cloud Score+ alone let a thin-cirrus scene read as a harvest (audit, 28 Nov 2026).
8. Every polygon was standing rice on MAP_DATE. So (owner, 28 Nov 2026): a curve whose maximum lies before its
   lowest view before MAP_DATE belongs to an earlier crop first and is judged from that bare field on
   (TRIM_EARLIER_PEAK); a part the rule calls standing that fell below its own cut level on two consecutive views
   after MAP_DATE, having stood at its canopy level before, was cut and is green again: harvested (EARLIER_CUT,
   EARLIER_CUT_AFTER_CANOPY). Two review flags (labels unchanged) mark possible water and possible trees.

Inputs (paths come from a small local JSON file, default ``secrets/harvest_status_local.json``, never from this file,
because they contain private names)::

    {
      "buyer_polygons": "<path to the buyer's polygon layer>",
      "polygon_aoi":    "<parquet: index = row number in that layer, column 'internal' = area id>",
      "images":         "data/s2_dates_masks",                       (optional, this is the default)
      "fields_root":    "processed/_batch/s2_2026/rice_map_2026-10-05_qc",   (optional, default)
      "field_layers":   {"<area id>": "<explicit field layer path>"}  (optional overrides)
      "ref_days":       {"<area id>": "YYYY-MM-DD"}                   (optional fixed reference days, used when
                                                                       no --ref-day is given)
    }

Per-date Sentinel-2 images: ``<images>/aoi<ID>/aoi<ID>_<YYYY-MM>_S2_<YYYY-MM-DD>.tif`` with band descriptions B4, B8
and ``clear`` (cloud score x 100; >= 60 = clear); reflectance x 10000, 0 = no data.

Outputs (``processed/_batch/s2_2026/harvest_status/aoi<ID>/``):

* ``aoi<ID>_harvest_status.gpkg`` - delivery layer, EPSG:4326, columns ``src_row``, ``predicted``, ``status``,
  ``area_ac``, ``img_date``, ``review``;
* ``aoi<ID>_parts.parquet`` - one row per part (what a reviewer reads): buyer row, field id, pixels, the NDVI views,
  rule status, final label, ``drop_share``, review, geometry (EPSG:32646);
* ``aoi<ID>_parts.gpkg`` - the same parts as polygons (EPSG:4326) with the median NDVI of the area's last 8 clear
  dates as columns ``n_MMDD``, for a reviewer clicking parts in QGIS;
* ``aoi<ID>_summary.json`` - counts, acres, reference day, zones, geometry checks, timing.

Run (from the repository root)::

    python -m sar_pipeline.analysis.harvest_status run --aois 1246 --ref-day 2026-11-15
    python -m sar_pipeline.analysis.harvest_status run --aois all            # every area, process pool
    python -m sar_pipeline.analysis.harvest_status merge
    python -m sar_pipeline.analysis.harvest_status run --aois 1246 --no-zones --out <other output root>
    python -m sar_pipeline.analysis.harvest_status check --aoi 1246 --truth <accepted field layer .gpkg> \
        [--hand-set <field ids>] [--baseline <output root of another run>]
    python -m sar_pipeline.analysis.harvest_status pieces --aoi 1233 --dates 2026-11-14 2026-11-22 --min-acres 5
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .crop_stage import CUT_SHARE, LAST_VIEWS, MIN_CLEAR_SHARE, field_status, load_fields  # noqa: F401 (LAST_VIEWS doc)

# ----------------------------------------------------------------------------------------------- constants
#: Official Harvest Monitoring code for a standing crop ("Remaining Rice").
STANDING_CODE = 175
#: Official Harvest Monitoring code for a harvested crop ("Harvested").
HARVESTED_CODE = 82
CODE = {"standing": STANDING_CODE, "harvested": HARVESTED_CODE}

ACRE = 4046.8564224                 # m2 per acre
METRIC_CRS = 32646                  # all geometry work and every area measure happen in this CRS
DELIVERY_CRS = 4326                 # the buyer's CRS, also the delivery CRS
OUT = Path("processed/_batch/s2_2026/harvest_status")
DEFAULT_CONFIG = Path("secrets/harvest_status_local.json")
DEFAULT_IMAGES = Path("data/s2_dates_masks")
DEFAULT_FIELDS_ROOT = Path("processed/_batch/s2_2026/rice_map_2026-10-05_qc")

#: A field gives a part of a buyer polygon only when it overlaps the polygon by at least this many m2; a thinner
#: touch is a boundary mismatch between the two layers, not a field inside the polygon.
MIN_OVERLAP_M2 = 100.0
#: A single-part piece smaller than this (m2) left by a cut is not a field piece: floating-point dust from the unions
#: (1e-7 to 3e-6 m2) or a sliver at a pixel corner of an image zone (0.76 m2 seen; a pixel is 100 m2). It is joined
#: to the neighbouring piece it shares the longest edge with, so no area is lost. A crumb that shares no edge with
#: any piece (it touches only at a pixel corner, 0.39 m2 seen) stays its own piece (``small_clipped``); only one
#: under DUST_M2 that touches nothing along an edge is dropped and its area reported (``crumbs_m2``).
CRUMB_M2 = 1.0
DUST_M2 = 0.01
#: A piece created by cutting that is smaller than this (acres) gets ``review = small_clipped``.
SMALL_PIECE_AC = 0.1
#: A polygon larger than this (acres) that could not be divided (no field layer) gets a review note.
NOT_DIVIDED_AC = 2.0
#: A part with fewer pixels than this has no usable curve (its median would be one or two edge pixels).
MIN_PART_PIXELS = 3
#: Image zones: a part larger than this (acres) that no field boundary divides is examined for zones of different
#: harvest state (owner, 28 Nov 2026: some large single-field polygons are partly cut).
ZONE_MIN_PART_ACRES = 1.0
#: A zone smaller than this (acres; 0.25 ac = 10 pixels of 10 m, so a zone needs at least 10 pixels) is absorbed by
#: the neighbouring zone it shares most pixel edges with.
ZONE_MIN_ACRES = 0.25
ZONE_MIN_PIXELS = int(round(ZONE_MIN_ACRES * ACRE / 100.0))
#: ``clear`` band value (cloud score x 100) used only by the quick-look pictures. The status itself uses the project's
#: haze-tested mask (:func:`project_clear`), NOT this value alone: a thin-cirrus scene scored 80-90 by Cloud Score+
#: passed it and read as a harvest (audit, 28 Nov 2026, area 1 on 20 Nov).
CLEAR_MIN = 60
#: A part whose ``drop_share`` lies within this fraction of CUT_SHARE (either side) is "close to the cut level".
CLOSE_BAND = 0.4
#: First image date read. Why March (28 Nov 2026): under monsoon cloud a field's first clear view from June is often
#: already its canopy, so the rule sees no rise and says "no data"; the clear dry-season views give the bare level.
#: The ground-checked pilot run read its series from March too.
SERIES_START = "2026-03-01"
#: Default reference day: latest date in this window with >= REF_MIN_CLEAR of the area's valid pixels clear ...
REF_WINDOW = ("2026-11-15", "2026-11-23")
REF_MIN_CLEAR = 0.8
#: ... else the clearest date in this wider window (and a review note on every part).
REF_FALLBACK = ("2026-11-01", "2026-11-23")
#: Day numbers are counted from this day, as crop_stage does.
DAY0 = pd.Timestamp("2026-01-01")

#: Grid (m) a polygon's geometry is snapped to, ONLY for a polygon whose geometry work failed once (GEOS
#: "TopologyException"); 1 mm changes no pixel and no reported acre.
SNAP_GRID_M = 0.001
REVIEW_GEOMETRY = "not divided (geometry)"
REVIEW_ZONE_GEOMETRY = "zones not made (geometry)"
REVIEW_SMALL = "small_clipped"
REVIEW_NOT_DIVIDED = "not divided (no field layer)"
REVIEW_NO_VIEW = "no clear view: not classified"
REVIEW_INHERITED = "no clear view: label of the rest of the polygon"
REVIEW_CLOSE = "close to the cut level"
REVIEW_FEW_PIXELS = f"fewer than {MIN_PART_PIXELS} pixels"
REVIEW_OUTSIDE = "image date outside 15-23 Nov"
FILE_RE = re.compile(r"_S2_(\d{4}-\d{2}-\d{2})\.tif$")


# ----------------------------------------------------------------------------------------------- inputs
def load_config(path=DEFAULT_CONFIG) -> dict:
    """The local JSON config. Why: the buyer's file names contain private names, so they may never be written in
    this public module; they live in a git-ignored file and are passed in from there."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"local config {p} not found (see the module docstring for its keys)")
    cfg = json.loads(p.read_text())
    for k in ("buyer_polygons", "polygon_aoi"):
        if k not in cfg:
            raise KeyError(f"local config {p} lacks '{k}'")
    return cfg


def area_rows(cfg: dict) -> dict[int, np.ndarray]:
    """{area id: sorted buyer row numbers}. Why: the buyer layer is one big file for all areas; the lookup table
    says which rows belong to which area so each area reads only its own rows."""
    t = pd.read_parquet(cfg["polygon_aoi"])
    return {int(k): np.sort(v.to_numpy()) for k, v in t.groupby("internal").groups.items()}


def buyer_polygons(aoi: int, cfg: dict, rows: np.ndarray | None = None):
    """The buyer polygons of one area, untouched, EPSG:4326, indexed by their row number (``src_row``) in the
    buyer file. Why random access by row (fid): the file holds ~200,000 polygons and one area needs a few thousand;
    the original geometry objects read here are the ones written back for polygons that are not cut."""
    import pyogrio

    if rows is None:
        rows = area_rows(cfg)[int(aoi)]
    g = pyogrio.read_dataframe(cfg["buyer_polygons"], fids=np.asarray(rows, dtype="int64"))
    g.index = pd.Index(np.asarray(rows, dtype="int64"), name="src_row")
    if g.crs is None or g.crs.to_epsg() != DELIVERY_CRS:
        raise ValueError(f"buyer polygons are in {g.crs}, expected EPSG:{DELIVERY_CRS}")
    return g


def aoi_name(aoi: int, cfg: dict | None) -> str | None:
    """The area's ``aoi_id`` (its folder / file name) from the polygon-to-area table, or None. Why: folders of the
    reviewed field layers carry this name, while the module works with the internal number."""
    path = (cfg or {}).get("polygon_aoi")
    if not path or not Path(path).is_file():
        return None
    t = pd.read_parquet(path, columns=["aoi_id", "internal"])
    hit = t.loc[t["internal"] == int(aoi), "aoi_id"]
    return str(hit.iloc[0]) if len(hit) else None


def field_layer(aoi: int, cfg: dict | None = None):
    """The real field boundaries of one area (EPSG:32646, one row per ``field_id``, rice rows only) or None.

    Why: the buyer polygons are dissolved groups; the field layer is what lets a big polygon be divided into the
    fields it really holds. Where to look: an explicit path in ``cfg["field_layers"][<area id>]`` first (a hand-
    cleaned layer), else the file ``<aoi_id>_fields_qc.gpkg`` found anywhere below ``<fields_root>`` (sub-folders
    vary, e.g. ``first_set/<aoi_id>/`` or ``<run name>/second_set/<aoi_id>/``; two different matches are an error)
    where ``aoi_id`` is the area's name in the polygon-to-area table (e.g. ``aoi1``, ``b2_aoi233``; the reviewed
    layers are named by it, not by the internal number); ``aoi<ID>`` is tried when the table has no name.
    Pieces of one field (same ``field_id``) are joined into one geometry; rows with ``major_class`` other than
    ``rice`` are dropped when that column exists. Returns None when the area has no field layer (then every
    polygon is one part)."""
    cfg = cfg or {}
    over = (cfg.get("field_layers") or {}).get(str(int(aoi)))
    if over:
        path = Path(over)
        if not path.is_file():
            raise FileNotFoundError(f"field layer override for area {aoi} not found: {path}")
    else:
        root = Path(cfg.get("fields_root") or DEFAULT_FIELDS_ROOT)
        hits = []
        for name in dict.fromkeys([aoi_name(aoi, cfg), f"aoi{int(aoi)}"]):
            if name and not hits:
                hits = sorted({str(Path(h).resolve()) for h in
                               glob.glob(str(root / "**" / f"{name}_fields_qc.gpkg"), recursive=True)})
        if not hits:
            return None
        if len(hits) > 1:
            raise RuntimeError(f"area {aoi}: more than one field layer found: {hits}")
        path = Path(hits[0])
    f = load_fields(path)                       # gives an id to hand-drawn fields that have none
    if "major_class" in f.columns:
        f = f[f["major_class"].astype(str) == "rice"]
    f = f.to_crs(METRIC_CRS)
    f = f[~f.geometry.is_empty & f.geometry.notna()]
    out = f.dissolve(by="field_id", as_index=False)[["field_id", "geometry"]]
    out["geometry"] = [_polygonal(g) for g in out.geometry]
    out = out[~out.geometry.is_empty].sort_values("field_id").reset_index(drop=True)
    return out


# ----------------------------------------------------------------------------------------------- geometry
def _polygonal(g):
    """Only the polygon parts of ``g`` after ``make_valid`` (or an empty polygon). Why: intersections and
    differences return lines and points where boundaries touch; those have no area and must not become parts."""
    import shapely
    from shapely.geometry import MultiPolygon, Polygon

    if g is None or g.is_empty:
        return Polygon()
    if not g.is_valid:
        g = shapely.make_valid(g)
    if isinstance(g, (Polygon, MultiPolygon)):
        return g
    polys = [p for p in shapely.get_parts(g) if isinstance(p, (Polygon, MultiPolygon)) and not p.is_empty]
    if not polys:
        return Polygon()
    return shapely.union_all(polys)


def _snap(g):
    """``g`` made valid and snapped to SNAP_GRID_M. Why: near-coincident vertices of two layers (or of a pixel
    outline and a buyer outline) can make GEOS overlay fail; on a 1 mm grid they coincide or separate cleanly. Used
    only for the one polygon that failed, never for a whole area."""
    import shapely

    return _polygonal(shapely.set_precision(_polygonal(g), SNAP_GRID_M))


def _shared_length(a, b) -> float:
    """Length of the boundary that ``a`` and ``b`` share. Why the small buffer: two polygons cut from the same
    operations share edges only up to floating-point noise, so an exact line intersection can come out empty."""
    return float(a.buffer(1e-3).intersection(b.boundary).length)


def make_parts(poly, fields, sindex=None, snap: bool = False) -> list[tuple[str | None, object]]:
    """Divide one buyer polygon (EPSG:32646) into parts along the field boundaries: ``[(field_id, geometry), ...]``.

    Why: the polygon is a dissolved group of fields; each field is labelled as one unit. How:

    * every field overlapping the polygon by >= MIN_OVERLAP_M2 gives ``polygon ∩ field``; fields are taken in
      ``field_id`` order and each one only gets what earlier fields did not take, so parts never overlap even when
      two fields overlap each other;
    * the rest of the polygon (gaps between fields, strips along the edge) is split into its connected pieces and
      each piece is attached to the part with the longest shared boundary (the nearest part when it touches none),
      so the parts tile the polygon completely;
    * fewer than two parts -> the polygon itself is the one part (with the field id when exactly one field).

    ``fields`` is a GeoDataFrame with ``field_id`` and geometry (or None); ``sindex`` an optional spatial index of it.
    ``snap``: work on copies snapped to SNAP_GRID_M (the retry after a GEOS failure).
    """
    import shapely

    poly = _snap(poly) if snap else _polygonal(poly)
    if fields is None or len(fields) == 0 or poly.is_empty:
        return [(None, poly)]
    idx = (sindex if sindex is not None else fields.sindex).query(poly, predicate="intersects")
    cand = fields.iloc[np.sort(idx)].sort_values("field_id")
    pieces: list[list] = []
    for fid, fg in zip(cand["field_id"], cand.geometry):
        piece = _polygonal(poly.intersection(_snap(fg) if snap else fg))
        if piece.is_empty or piece.area < MIN_OVERLAP_M2:
            continue
        # only what earlier fields did not take (overlapping fields); only earlier pieces that touch it are used
        earlier = [g for _, g in pieces if g.intersects(piece)]
        if earlier:
            piece = _polygonal(piece.difference(shapely.union_all(earlier)))
            if piece.is_empty or piece.area < MIN_OVERLAP_M2:
                continue
        pieces.append([str(fid), piece])
    if len(pieces) < 2:
        return [(pieces[0][0] if pieces else None, poly)]
    return attach_leftovers(poly, pieces)


def attach_leftovers(poly, pieces) -> list[tuple]:
    """Make ``pieces`` (``[[key, geometry], ...]``, disjoint, inside ``poly``) tile ``poly`` exactly: every connected
    piece of ``poly`` that no piece covers is added to the piece with the longest shared boundary (the nearest one
    when it touches none). Why: field outlines (and pixel outlines of image zones) never follow the buyer's outline
    exactly; the gaps and edge strips must still belong to some part so no area is lost. Returns ``[(key, geom)]``."""
    import shapely

    pieces = [[k, g] for k, g in pieces]
    geoms = np.array([g for _, g in pieces], dtype=object)
    rest = _polygonal(poly.difference(shapely.union_all(geoms)))
    comps = [c for c in ([] if rest.is_empty else shapely.get_parts(rest)) if not c.is_empty and c.area > 0]
    if comps:
        # Each leftover piece goes to the part (as cut from its field, before any leftover was added) with the
        # longest shared boundary. Leftover pieces are separate connected areas, so they can touch each other only
        # at a point: deciding against the original parts loses nothing and keeps the work vectorised.
        comps = np.array(comps, dtype=object)
        cbuf = shapely.buffer(comps, 1e-3)              # see _shared_length: tolerance for floating-point edges
        tree = shapely.STRtree(geoms)
        ci, pj = tree.query(cbuf, predicate="intersects")
        shared = shapely.length(shapely.intersection(cbuf[ci], shapely.boundary(geoms[pj])))
        best = np.full(len(comps), -1)
        best_len = np.zeros(len(comps))
        for c, j, ln in zip(ci, pj, shared):
            if ln > best_len[c] or (ln == best_len[c] and ln > 0 and j < best[c]):
                best[c], best_len[c] = j, ln
        lonely = np.flatnonzero(best < 0)
        if len(lonely):
            qi, qj = tree.query_nearest(comps[lonely], all_matches=False)
            best[lonely[qi]] = qj
        for j in range(len(pieces)):
            mine = list(comps[best == j])
            if mine:
                pieces[j][1] = _polygonal(shapely.union_all([pieces[j][1]] + mine))
    return [(k, g) for k, g in pieces]


def area_parts(polys_m, fields, stats: dict | None = None):
    """Parts of every buyer polygon of one area: GeoDataFrame ``src_row, part, field_id, geom_note, geometry``
    (EPSG:32646), in buyer-row then part order (deterministic). Why one table: the pixels of all parts are then
    rasterized once.

    One bad polygon never fails the area: when GEOS fails on it, the polygon is tried again on snapped copies
    (SNAP_GRID_M); when that fails too, it is one undivided part with ``geom_note = REVIEW_GEOMETRY``. ``stats``
    (optional dict) counts ``parts_retry`` and ``parts_fallback``."""
    import geopandas as gpd
    from shapely.errors import GEOSException

    stats = stats if stats is not None else {}
    stats.setdefault("parts_retry", 0)
    stats.setdefault("parts_fallback", 0)
    sidx = fields.sindex if fields is not None and len(fields) else None
    rows = []
    for src, g in zip(polys_m.index, polys_m.geometry):
        note = ""
        try:
            got = make_parts(g, fields, sidx)
        except GEOSException:
            stats["parts_retry"] += 1
            try:
                got = make_parts(g, fields, sidx, snap=True)
            except GEOSException:
                stats["parts_fallback"] += 1
                got, note = [(None, g)], REVIEW_GEOMETRY
        for k, (fid, pg) in enumerate(got):
            rows.append({"src_row": int(src), "part": k, "field_id": fid, "geom_note": note, "geometry": pg})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=METRIC_CRS)


def tiling_errors(poly, part_geoms) -> dict:
    """How far ``part_geoms`` are from tiling ``poly`` exactly (m2): area of overlaps between parts and of the
    symmetric difference between their union and the polygon. Why: the cut must neither lose nor double any area."""
    import shapely
    from shapely.errors import GEOSException

    try:
        return _tiling(poly, list(part_geoms))
    except GEOSException:                      # measure on valid copies (the check must not fail the area)
        return _tiling(shapely.make_valid(poly), [shapely.make_valid(g) for g in part_geoms])


def _tiling(poly, gs) -> dict:
    import shapely

    overlap = 0.0
    if len(gs) > 1:
        tree = shapely.STRtree(gs)
        a, b = tree.query(gs, predicate="intersects")
        for i, j in zip(a, b):
            if i < j:
                overlap += float(gs[i].intersection(gs[j]).area)
    u = shapely.union_all(gs)
    return {"overlap_m2": overlap, "union_diff_m2": float(shapely.symmetric_difference(u, _polygonal(poly)).area)}


# ----------------------------------------------------------------------------------------------- pixels
def label_image(parts_m, transform, shape) -> np.ndarray:
    """Raster (``shape``) of part numbers 1..n on the image grid (0 = no part), pixel centre inside. Why one image
    for all parts: each satellite image is then read once per area and grouped, not once per part."""
    from rasterio.features import rasterize

    if not len(parts_m):
        return np.zeros(shape, dtype="int32")
    return rasterize(((g, i + 1) for i, g in enumerate(parts_m.geometry) if not g.is_empty), out_shape=shape,
                     transform=transform, fill=0, dtype="int32", all_touched=False)


def interior_mask(lab: np.ndarray) -> np.ndarray:
    """Pixels whose four neighbours carry the same label (image edge excluded), as ``crop_stage.field_pixels``
    defines interior. Why: edge pixels mix the field with bunds, roads and the neighbour's crop."""
    h, w = lab.shape
    same = np.ones((h, w), dtype=bool)
    same[1:, :] &= lab[1:, :] == lab[:-1, :]
    same[:-1, :] &= lab[:-1, :] == lab[1:, :]
    same[:, 1:] &= lab[:, 1:] == lab[:, :-1]
    same[:, :-1] &= lab[:, :-1] == lab[:, 1:]
    same[[0, -1], :] = False
    same[:, [0, -1]] = False
    return same & (lab > 0)


def used_pixels(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(flat pixel ids, their part number, pixels per part)`` of the pixels each part is judged on: its interior
    pixels, or all its pixels when it has no interior one (same choice as ``crop_stage.stage``). The third array
    (index = part number) counts ALL pixels of each part."""
    flat = lab.ravel()
    inner = interior_mask(lab).ravel()
    n = int(flat.max()) if flat.size else 0
    n_all = np.bincount(flat, minlength=n + 1)
    n_inner = np.bincount(flat[inner], minlength=n + 1)
    use = (flat > 0) & (inner | (n_inner[flat] == 0))
    ids = np.flatnonzero(use)
    return ids, flat[ids], n_all


def image_dates(aoi: int, folder=DEFAULT_IMAGES, start: str = SERIES_START, end: str | None = None):
    """Sorted ``[(date, path)]`` of one area's per-date images from ``start`` up to ``end`` (inclusive). Why from
    June: the rule needs the empty field before this crop's green-up, but not the previous season."""
    rows = []
    for p in Path(folder, f"aoi{int(aoi)}").glob(f"aoi{int(aoi)}_*_S2_*.tif"):
        m = FILE_RE.search(p.name)
        if not m:
            continue
        d = pd.Timestamp(m.group(1))
        if d >= pd.Timestamp(start) and (end is None or d <= pd.Timestamp(end)):
            rows.append((d, p))
    return sorted(rows)


def mask_options() -> dict:
    """The options of the project's ground-checked clear mask: ``mask_experiment.VARIANTS[crop_stage.VARIANT]``, the
    mask the accepted pilot run read its series with (``ndvi_5day.read_dates``). Why not ``read_dates`` itself: it
    locates and syncs the pipeline's per-area folders (``pixel_report.locate`` / ``sync_s2``), which the buyer's areas
    do not all have; the mask functions it calls work on band arrays and are reused here unchanged."""
    from .crop_stage import VARIANT
    from .mask_experiment import VARIANTS

    opt = dict(VARIANTS[VARIANT])
    if opt.get("cs_relative"):
        raise NotImplementedError("a per-pixel Cloud Score+ limit (cs_relative) needs a first pass over all dates")
    return opt


def project_clear(bands: dict, opt: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(data, ndvi, ok)`` of one image with the project's mask, exactly as ``ndvi_5day.read_dates`` builds them for
    one date: ``ndvi_5day.data_mask`` (data present; B8 = 0 over water kept as NDVI -1 when ``b8_zero_water``),
    ``ndvi_5day.cloud_score_missing`` (a date without Cloud Score+ is judged without it when ``cs_missing_unknown``)
    and ``ndvi_5day.clear_mask`` (QA60 cloud bits, Cloud Score+ limit with dark water / wet soil kept, and the blue-band
    haze test). ``bands``: arrays B2, B3, B4, B8, QA60, clear (float)."""
    from . import ndvi_5day as nd

    opt = opt or mask_options()
    bits = (1 << 10) | (1 << 11) if opt.get("qa60_mode", nd.QA60_MODE) == "both" else (1 << 10)
    b2, b3, b4, b8, qa, cs = (bands[k] for k in ("B2", "B3", "B4", "B8", "QA60", "clear"))
    data = nd.data_mask(b3, b4, b8, opt.get("b8_zero_water", False))
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = np.where(data, (b8 - b4) / (b8 + b4), np.nan)
    cs_min = opt.get("cs_min")
    if opt.get("cs_missing_unknown") and nd.cloud_score_missing(cs, data):
        cs_min = None
    ok = nd.clear_mask(data, qa, cs, b8, ndvi, cs_min, bits, opt.get("keep_dark", False), opt.get("drop_haze", False),
                       b2, b4)
    return data, ndvi, ok


def read_series(files, pixel_ids=None):
    """Read every image once and apply the project mask (:func:`project_clear`). Returns ``(grid, dates, ndvi, clear,
    clear_share)``: ``ndvi`` / ``clear`` are (n_dates, n_pixels) for ``pixel_ids`` (all pixels when None),
    ``clear_share`` = share of the pixels with data among ``pixel_ids`` (the buyer polygons' pixels; the whole image
    when None) that the mask keeps, for choosing the reference day. Fails when the images do not share one grid. Why
    keep only the used pixels: memory stays small however many dates an area has."""
    import rasterio

    opt = mask_options()
    need = ("B2", "B3", "B4", "B8", "QA60", "clear")
    grid, dates, nd, cl, share = None, [], [], [], []
    for d, p in files:
        with rasterio.open(p) as src:
            g = (src.crs.to_string() if src.crs else None, tuple(src.transform)[:6], src.width, src.height)
            if grid is None:
                grid = {"crs": src.crs, "transform": src.transform, "shape": (src.height, src.width), "key": g}
            elif g != grid["key"]:
                raise ValueError(f"{p.name}: grid {g} differs from the first image's {grid['key']}")
            names = list(src.descriptions)
            try:
                idx = [names.index(b) + 1 for b in need]
            except ValueError as e:
                raise ValueError(f"{p.name}: band descriptions {names} lack one of {need}") from e
            bands = dict(zip(need, src.read(idx).astype("float32")))
        valid, ndvi, clear = (a.ravel() for a in project_clear(bands, opt))
        if pixel_ids is not None:
            ndvi, clear, valid = ndvi[pixel_ids], clear[pixel_ids], valid[pixel_ids]
        nv = int(valid.sum())
        share.append(clear.sum() / nv if nv else np.nan)
        dates.append(d)
        nd.append(ndvi.astype("float32"))
        cl.append(clear)
    if grid is None:
        raise FileNotFoundError("no images")
    return grid, pd.DatetimeIndex(dates), np.array(nd), np.array(cl, dtype=bool), np.array(share, dtype=float)


def reference_day(dates, clear_share) -> tuple[pd.Timestamp, bool]:
    """``(reference day, inside the main window)``. Why: the status must be read on a clear image. Order:

    1. the latest date of 15-23 Nov with at least REF_MIN_CLEAR of the area's polygon pixels clear;
    2. else the latest date of 1-23 Nov with at least REF_MIN_CLEAR clear (flagged as outside the window);
    3. else the clearest date of 1-23 Nov, the latest one on a tie (flagged).

    ``clear_share`` is measured over the pixels inside the buyer polygons, so a cloud outside the fields does not
    reject a date."""
    d = pd.DatetimeIndex(dates)
    s = np.asarray(clear_share, float)
    good = np.nan_to_num(s) >= REF_MIN_CLEAR
    for (lo, hi), main in ((REF_WINDOW, True), (REF_FALLBACK, False)):
        ok = (d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi)) & good
        if ok.any():
            return d[np.flatnonzero(ok)[-1]], main
    lo, hi = (pd.Timestamp(x) for x in REF_FALLBACK)
    w = np.flatnonzero((d >= lo) & (d <= hi) & np.isfinite(s))
    if not len(w):
        raise ValueError("no image between 1 and 23 Nov to read the status on")
    best = w[s[w] == s[w].max()][-1]                # the latest of equal maxima
    return d[best], False


def part_curves(part_of_pixel, n_parts, ndvi, clear) -> tuple[np.ndarray, np.ndarray]:
    """Per part and date: median NDVI over its clear used pixels, and the share of its used pixels that are clear.
    Both (n_parts, n_dates), part number p at row p-1. Why grouped: one pass over a (pixels x dates) table instead
    of a loop over parts."""
    vals = np.where(clear, ndvi, np.nan).T                                     # (pixels, dates)
    df = pd.DataFrame(vals)
    df["p"] = part_of_pixel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = df.groupby("p").median().reindex(range(1, n_parts + 1)).to_numpy()
    sh = pd.DataFrame(clear.T.astype(float)).assign(p=part_of_pixel).groupby("p").mean()
    sh = sh.reindex(range(1, n_parts + 1)).fillna(0.0).to_numpy()
    return med, sh


# ----------------------------------------------------------------------------------------------- image zones
_FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])      # 4-connectivity for scipy.ndimage.label


def smooth_series(vals: np.ndarray) -> np.ndarray:
    """Per date, the median of each pixel's 3x3 neighbourhood, NaN ignored. ``vals`` is (dates, h, w) with NaN
    wherever a pixel is cloudy or not in the part, so other parts and the outside never mix in. Why: a single
    pixel's NDVI is noisy (haze, mixed edges); its small neighbourhood inside the same part is steadier, while still
    following the edge of a cut block."""
    from numpy.lib.stride_tricks import sliding_window_view

    pad = np.pad(vals, ((0, 0), (1, 1), (1, 1)), constant_values=np.nan)
    win = sliding_window_view(pad, (3, 3), axis=(1, 2))            # (dates, h, w, 3, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(win.reshape(*win.shape[:3], 9), axis=-1)


def pixel_labels(days: np.ndarray, smooth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Provisional label per pixel of the part (1 standing, 2 harvested, 0 no data, -1 outside the part) from the
    project rule on the pixel's smoothed series. Why: ONLY to draw zone outlines; the label each zone finally gets
    comes from the zone's own median curve, like any part."""
    out = np.full(mask.shape, -1, dtype="int8")
    code = {"standing": 1, "harvested": 2}
    for r, c in zip(*np.nonzero(mask)):
        v = smooth[:, r, c]
        ok = np.isfinite(v)
        out[r, c] = code.get(field_status(days[ok], v[ok])["status"], 0)
    return out


def _edge_pairs(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zone ids on both sides of every pixel edge between two different zones (0 = outside, left out)."""
    a = np.concatenate([z[:, :-1].ravel(), z[:-1, :].ravel()])
    b = np.concatenate([z[:, 1:].ravel(), z[1:, :].ravel()])
    keep = (a != b) & (a > 0) & (b > 0)
    return a[keep], b[keep]


def _merge_into_neighbour(z: np.ndarray, k: int) -> bool:
    """Give zone ``k`` to the neighbouring zone it shares most pixel edges with (lowest id on a tie). A zone that
    touches no other zone (a separate piece of a multi-part field, or one joined only at a corner) goes to the zone
    with the nearest pixel. False only when no other zone exists."""
    from scipy import ndimage

    a, b = _edge_pairs(z)
    other = np.concatenate([b[a == k], a[b == k]])
    if len(other):
        ids, cnt = np.unique(other, return_counts=True)
        z[z == k] = ids[np.argmax(cnt)]                          # argmax = first maximum = lowest id
        return True
    rest = (z > 0) & (z != k)
    if not rest.any():
        return False
    dist, (ri, ci) = ndimage.distance_transform_edt(~rest, return_indices=True)
    mine = np.flatnonzero((z == k).ravel())
    best = mine[np.argmin(dist.ravel()[mine])]                   # first minimum in row-major order
    z[z == k] = z.ravel()[ri.ravel()[best] * z.shape[1] + ci.ravel()[best]]
    return True


def zone_map(prov: np.ndarray, min_pixels: int = ZONE_MIN_PIXELS) -> np.ndarray:
    """Zones (ids 1..n, 0 outside) from the provisional pixel labels of one part.

    * 4-connected groups of equal label (standing / harvested);
    * each group of no-data pixels joins the neighbouring group it touches most;
    * a zone with fewer than ``min_pixels`` pixels is absorbed by the neighbour it shares most edges with,
      smallest first, again and again until none is left.

    Why: the pixel map is speckled; only blocks of at least a quarter acre are real enough to cut a polygon for.
    Deterministic: ties go to the lowest id; ids are renumbered in row-major order of their first pixel."""
    from scipy import ndimage

    z = np.zeros(prov.shape, dtype="int32")
    nxt = 0
    nodata_ids = []
    for val in (1, 2, 0):
        lab, n = ndimage.label(prov == val, structure=_FOUR)
        z[lab > 0] = lab[lab > 0] + nxt
        if val == 0:
            nodata_ids = list(range(nxt + 1, nxt + n + 1))
        nxt += n
    if len(nodata_ids) == nxt:                    # the whole part has no data: one zone
        return (prov >= 0).astype("int32")
    for k in nodata_ids:
        _merge_into_neighbour(z, k)
    stuck: set = set()
    while True:
        ids, cnt = np.unique(z[z > 0], return_counts=True)
        small = [(c, i) for i, c in zip(ids, cnt) if c < min_pixels and i not in stuck]
        if not small or len(ids) < 2:
            break
        c, k = min(small)
        if not _merge_into_neighbour(z, int(k)):
            stuck.add(k)
    flat = z.ravel()
    ids, first = np.unique(flat[flat > 0], return_index=True)
    order = ids[np.argsort(np.flatnonzero(flat > 0)[first])]
    remap = np.zeros(int(z.max()) + 1, dtype="int32")
    remap[order] = np.arange(1, len(order) + 1)
    return remap[z]


def zone_geometries(part_geom, z: np.ndarray, transform) -> list[tuple[int, object]]:
    """Zone outlines tiling ``part_geom`` exactly: the zone's pixels polygonized on the image grid, clipped to the
    part, and the slivers between pixel edges and the part outline attached by :func:`attach_leftovers`. Why: the
    parts must keep tiling the buyer polygon; pixel squares alone stick out of it and leave gaps along its edge."""
    import shapely
    from rasterio.features import shapes
    from shapely.geometry import shape

    by = {}
    for geom, v in shapes(z.astype("int32"), mask=z > 0, transform=transform, connectivity=4):
        by.setdefault(int(v), []).append(shape(geom))
    pieces = []
    for k in sorted(by):
        g = _polygonal(shapely.union_all(by[k]).intersection(part_geom))
        if not g.is_empty and g.area > 0:
            pieces.append([k, g])
    if len(pieces) < 2:
        return [(pieces[0][0] if pieces else 1, part_geom)]
    return attach_leftovers(part_geom, pieces)


def split_zones(parts, lab, transform, stored_ids, days, ndvi, clear, min_part_acres: float | None = None):
    """Replace every part larger than ``min_part_acres`` that has two or more image zones by its zones.

    ``lab`` = label image of ``parts`` (part number = row position + 1); ``stored_ids`` = sorted flat pixel ids whose
    ``ndvi`` / ``clear`` columns were read (all pixels of all parts); ``days`` = day numbers of the dates up to the
    reference day. Returns the new parts table (zone parts carry ``zone`` 1..n, ``from_zone`` True and the parent's
    ``field_id``) and counts. Why: some large polygons are one delineated field but are partly cut; without field
    boundaries the image itself shows where the cut block is."""
    import geopandas as gpd
    from rasterio.windows import Window
    from rasterio.windows import transform as win_transform
    from scipy import ndimage

    from shapely.errors import GEOSException

    min_part_acres = ZONE_MIN_PART_ACRES if min_part_acres is None else min_part_acres
    stats = {"parts_examined": 0, "parts_divided": 0, "zones_made": 0, "pixel_rule_calls": 0, "zones_retry": 0,
             "zones_fallback": 0}
    boxes = ndimage.find_objects(lab)
    rows = []
    w = lab.shape[1]
    for i, r in enumerate(parts.itertuples(index=False)):
        base = {k: getattr(r, k) for k in parts.columns if k != "geometry"}
        sl = boxes[i] if i < len(boxes) else None
        if r.area_ac <= min_part_acres or sl is None or getattr(r, "geom_note", "") == REVIEW_GEOMETRY:
            rows.append({**base, "zone": 0, "from_zone": False, "geometry": r.geometry})
            continue
        stats["parts_examined"] += 1
        mask = lab[sl] == i + 1
        rr, cc = np.nonzero(mask)
        flat = (rr + sl[0].start) * w + (cc + sl[1].start)
        col = np.searchsorted(stored_ids, flat)
        vals = np.full((len(days),) + mask.shape, np.nan, dtype="float32")
        vals[:, rr, cc] = np.where(clear[:, col], ndvi[:, col], np.nan)
        prov = pixel_labels(days, smooth_series(vals), mask)
        stats["pixel_rule_calls"] += int(mask.sum())
        z = zone_map(prov)
        if int(z.max()) < 2:
            rows.append({**base, "zone": 0, "from_zone": False, "geometry": r.geometry})
            continue
        tr = win_transform(Window(sl[1].start, sl[0].start, mask.shape[1], mask.shape[0]), transform)
        try:
            geoms = zone_geometries(r.geometry, z, tr)
        except GEOSException:
            stats["zones_retry"] += 1
            try:
                geoms = zone_geometries(_snap(r.geometry), z, tr)
            except GEOSException:
                stats["zones_fallback"] += 1
                base["geom_note"] = _join_notes([base.get("geom_note", ""), REVIEW_ZONE_GEOMETRY])
                geoms = []
        if len(geoms) < 2:
            rows.append({**base, "zone": 0, "from_zone": False, "geometry": r.geometry})
            continue
        stats["parts_divided"] += 1
        stats["zones_made"] += len(geoms)
        for k, (zk, g) in enumerate(geoms):
            rows.append({**base, "zone": k + 1, "from_zone": True, "geometry": g})
    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=parts.crs)
    out["part"] = out.groupby("src_row").cumcount()
    out["area_ac"] = out.geometry.area / ACRE
    return out.reset_index(drop=True), stats


# ----------------------------------------------------------------------------------------------- labels
#: Views before this day belong to the dry season (the crop before the monsoon rice), for the diagnosis below.
DRY_SEASON_END = "2026-06-01"


def no_data_cause(vals, dates=None) -> str:
    """Why :func:`crop_stage.field_status` said "no data" for a curve (diagnosis only, the label is not changed).
    The rule needs at least 6 views (``ndvi_harvest``), more than LAST_VIEWS views, and a peak after the first view
    (a curve whose first view is its highest shows no rise from an empty field). A first-view peak is split by the
    date of that view: in the dry season it is the previous crop (the rice rise comes later but stays lower);
    later it means the first clear view already shows the canopy."""
    v = np.asarray(vals, float)
    if len(v) == 0:
        return "no clear view"
    if len(v) < 6:
        return "fewer than 6 views"
    if int(np.argmax(v)) == 0:
        if dates is not None and len(dates) and str(dates[0]) < DRY_SEASON_END:
            return "peak at the first view (dry-season crop)"
        return "peak at the first view (first clear view is the canopy)"
    return "other"


#: Every buyer polygon was standing rice on the date of the delivered rice map, early October 2026. So the lowest
#: clear view of a field before this day is the bare or flooded field before the crop that stood on the map date.
MAP_DATE = "2026-10-01"
REVIEW_TRIMMED = "earlier crop in the series: curve from the bare field"


def earlier_peak(vals, dates, before: str = MAP_DATE) -> bool:
    """True when the curve's highest view lies before its lowest view before ``before`` (MAP_DATE): the peak belongs
    to an earlier crop (for example a dry-season crop green in March, on its 1st, 2nd or 3rd view), and the rice of
    the map date grew after that bare field. Such a curve is judged from the bare field on (TRIM_EARLIER_PEAK)."""
    v = np.asarray(vals, float)
    early = np.flatnonzero(np.asarray(dates, dtype=str) < before)
    return len(v) >= 6 and len(early) > 0 and int(np.argmax(v)) < int(early[np.argmin(v[early])])


def first_view_peak(vals) -> bool:
    """True when the curve's highest view is its first one (enough views otherwise): the narrower trim condition of
    the older runs (TRIM_EARLIER_PEAK off), kept to reproduce them."""
    v = np.asarray(vals, float)
    return len(v) >= 6 and int(np.argmax(v)) == 0


def trimmed_status(days, vals, dates, before: str = MAP_DATE) -> tuple[dict, str | None]:
    """The project rule on the curve cut to start at its LOWEST view before ``before`` (default MAP_DATE): the bare
    or flooded field between the earlier crop and the rice that stood on the map date. Returns the rule's result and
    the trim date (None when no view lies before ``before``). Why anchored on the map date: every polygon was
    standing rice then, a fact, so no tuned season date is needed. Same rule, same constants."""
    v = np.asarray(vals, float)
    dd = np.asarray(dates, dtype=str)
    early = np.flatnonzero(dd < before)
    if not len(early):
        return {"status": "no data", "harvest_from": np.nan, "harvest_to": np.nan, "drop_share": np.nan}, None
    k = int(early[np.argmin(v[early])])
    return field_status(np.asarray(days, float)[k:], v[k:]), str(dd[k])


#: Relabel a standing part harvested when it was below its own cut level on two consecutive clear views after
#: MAP_DATE (switch; CLI ``--no-earlier-cut``). Why (audit, 28 Nov 2026, area 70): a field cut in October that is
#: green again in November is a new crop or regrowth; the rice the buyer mapped on the map date is harvested.
EARLIER_CUT = True
REVIEW_EARLIER_CUT = "cut earlier, green again (regrowth or new crop)"
REVIEW_DIP = "dipped after the map date but not bare: check"
#: The rule (owner, 28 Nov 2026): a part's curve starts at its lowest view before MAP_DATE whenever the series
#: maximum lies before that view, i.e. the highest greenness belongs to an earlier crop (area 1: 1,508 parts, 927 ac,
#: had their March peak on the 2nd or 3rd view, which left the rule a rise of ~0.01 and called them harvested).
#: False reproduces the older runs (trim only when the rule found nothing and the maximum was the first view;
#: CLI ``--no-trim-earlier-peak``).
TRIM_EARLIER_PEAK = True
#: The rule (owner, 28 Nov 2026): the two low views of an earlier cut must follow a view at or above the curve's
#: canopy level, i.e. the crop had stood before it fell; without it a crop still growing in early October counted as
#: cut (pilot: 8 fields, 7.7 ac, all on 3 Oct at 0.4-0.6 on their way to 0.8). CLI ``--no-canopy-guard``.
EARLIER_CUT_AFTER_CANOPY = True
REVIEW_WATER = "very low greenness on the image date: may be water"
REVIEW_TREES = "green all season: may be trees"
#: NDVI below which a view on the reference day is "very low greenness" (owner's audit definition, 28 Nov 2026).
WATER_NDVI = 0.2


def cut_level(days, vals) -> dict | None:
    """The levels :func:`crop_stage.field_status` judges a curve by: ``canopy``, ``rise``, ``now``, the cut level
    ``cut = canopy - CUT_SHARE * rise`` and ``drop_share``; None when the rule has no answer for the curve. Why here:
    the earlier-cut step must compare older views with the SAME cut level, and ``field_status`` does not return it.
    These lines restate ``field_status``'s own definitions; :func:`run_area` checks on every part that the
    ``drop_share`` computed here equals the rule's, so a change in ``crop_stage`` fails loudly instead of drifting."""
    from .crop_stage import ndvi_harvest

    days, v = np.asarray(days, float), np.asarray(vals, float)
    g = ndvi_harvest(days, v)
    if g is None or len(v) <= LAST_VIEWS:
        return None
    ipk = int(np.argmax(v))
    empty = float(np.min(v[:ipk])) if ipk else float(np.min(v))
    rise = float(v[ipk]) - empty
    body = (days >= g[0]) & (np.arange(len(v)) < len(v) - LAST_VIEWS) & (v >= empty + rise / 2)
    canopy = float(np.median(v[body])) if body.any() else float(v[ipk])
    now = float(np.median(v[-LAST_VIEWS:]))
    if rise > 0 and (v[-2] - v[-1]) / rise > CUT_SHARE:
        now = min(now, float(v[-1]))
    return {"canopy": canopy, "rise": rise, "empty": empty, "now": now, "cut": canopy - CUT_SHARE * rise,
            "drop_share": (canopy - now) / rise if rise > 0 else np.nan}


def earlier_cut(vals, dates, cut: float, after: str = MAP_DATE, canopy: float | None = None,
                bare: float | None = None) -> tuple[str | None, str | None]:
    """``(date, kind)`` of an earlier cut: two CONSECUTIVE clear views after ``after`` that both lie below ``cut``
    (and, with ``canopy``, follow a view at or above it), else ``(None, None)``.

    ``kind`` (owner, 28 Nov 2026: only a field that really went bare was cut): ``"bare"`` when both views are at or
    below ``bare`` (the half-way level between the curve's empty level and its canopy), else ``"dip"`` (below the cut
    level, not bare: the label stays, a review note asks for a look). A bare pair anywhere wins over an earlier dip;
    the date is that of the first view of the deciding pair. Why two views: one low view can be haze the mask missed.
    A harvest cannot be undone, so a part that went bare after the map date is harvested even if green again now."""
    v = np.asarray(vals, float)
    dd = np.asarray(dates, dtype=str)
    idx = np.flatnonzero(dd > after)
    dip = None
    for a, b in zip(idx[:-1], idx[1:]):
        if v[a] < cut and v[b] < cut and (canopy is None or bool((v[:a] >= canopy).any())):
            if bare is None or (v[a] <= bare and v[b] <= bare):
                return str(dd[a]), "bare"
            dip = dip or str(dd[a])
    return (dip, "dip") if dip else (None, None)


def close_to_cut(drop_share) -> bool:
    """True when ``drop_share`` lies within CLOSE_BAND of CUT_SHARE on either side. Why: such a part could flip
    with one hazy view; a reviewer should look at it first (same idea as ``crop_stage.stage``)."""
    return bool(np.isfinite(drop_share) and abs(drop_share - CUT_SHARE) <= CLOSE_BAND * CUT_SHARE)


def resolve_labels(status: list[str], areas: list[float]) -> tuple[list[str | None], list[str]]:
    """Final label of each part of ONE buyer polygon, and a review note per part. A part with "no data" takes the
    area-weighted majority label of the polygon's other parts (a tie goes to standing, the October state); when no
    part has data the labels are None (the caller writes the polygon as standing with a review note). Why: a sliver
    or an always-cloudy part has no curve of its own, and its neighbours in the same dissolved group are the best
    evidence."""
    have = [i for i, s in enumerate(status) if s in CODE]
    if not have:
        return [None] * len(status), [REVIEW_NO_VIEW] * len(status)
    w = {"standing": 0.0, "harvested": 0.0}
    for i in have:
        w[status[i]] += float(areas[i])
    major = "harvested" if w["harvested"] > w["standing"] else "standing"
    labels, notes = [], []
    for s in status:
        if s in CODE:
            labels.append(s)
            notes.append("")
        else:
            labels.append(major)
            notes.append(REVIEW_INHERITED)
    return labels, notes


def _join_notes(notes) -> str:
    seen = []
    for n in notes:
        for x in str(n).split("; "):
            if x and x not in seen:
                seen.append(x)
    return "; ".join(seen)


def polygon_output(src_row: int, original, poly_m, parts: list[dict]) -> tuple[list[dict], dict]:
    """Output rows for one buyer polygon from its labelled parts (``label``, ``review``, ``geometry`` in EPSG:32646).

    Why: the owner's rule - all parts agree -> the ORIGINAL geometry object, untouched (same vertices); labels
    differ -> one polygon per label, dissolved, split into single-part pieces, small pieces flagged. Returns the rows
    (geometry in EPSG:4326 for cut pieces after reprojection, the original object otherwise) and the tiling check
    of the cut pieces (zeros for an unsplit polygon)."""
    labels = [p["label"] if p["label"] in CODE else None for p in parts]     # None / NaN = no label at all
    area_ac = lambda g: round(float(g.area) / ACRE, 3)  # noqa: E731
    if len(set(labels)) == 1:
        lab = labels[0] if labels[0] is not None else "standing"
        return [{"src_row": src_row, "status": lab, "area_ac": area_ac(poly_m),
                 "review": _join_notes(p["review"] for p in parts), "geometry": original, "cut": False}], \
            {"overlap_m2": 0.0, "union_diff_m2": 0.0, "crumbs_m2": 0.0}
    from shapely.errors import GEOSException

    try:
        return _cut(src_row, poly_m, parts)
    except GEOSException:
        pass
    try:                                       # retry on copies snapped to a 1 mm grid, this polygon only
        rows, check = _cut(src_row, _snap(poly_m), [{**p, "geometry": _snap(p["geometry"])} for p in parts])
        check["retry"] = 1
        return rows, check
    except GEOSException:
        pass
    # last resort: the polygon is written whole (exact original geometry) with the area-weighted majority label
    w = {"standing": 0.0, "harvested": 0.0}
    for p, lab in zip(parts, labels):
        w[lab or "standing"] += float(p["geometry"].area)
    lab = "harvested" if w["harvested"] > w["standing"] else "standing"
    return [{"src_row": src_row, "status": lab, "area_ac": area_ac(poly_m),
             "review": _join_notes([p["review"] for p in parts] + [REVIEW_GEOMETRY]), "geometry": original,
             "cut": False}], {"overlap_m2": 0.0, "union_diff_m2": 0.0, "crumbs_m2": 0.0, "retry": 1, "fallback": 1}


def _cut(src_row: int, poly_m, parts: list[dict]) -> tuple[list[dict], dict]:
    """The cut branch of :func:`polygon_output`: one single-part piece per connected area of each label, in
    EPSG:4326. A piece that the reprojection leaves invalid (two vertices a few nanometres apart cross after
    rounding) is made valid there; if that splits it, each polygon part becomes its own row and dust under
    CRUMB_M2 is dropped. Why repair here: a cut piece is new geometry, unlike an unsplit polygon."""
    import geopandas as gpd
    import shapely

    area_ac = lambda g: round(float(g.area) / ACRE, 3)  # noqa: E731
    rows, metric, crumbs, small = [], [], 0.0, []
    for lab in ("standing", "harvested"):
        mine = [p for p in parts if p["label"] == lab]
        if not mine:
            continue
        u = _polygonal(shapely.union_all([p["geometry"] for p in mine]))
        for piece in sorted(shapely.get_parts(u), key=lambda g: (-g.area, g.centroid.x, g.centroid.y)):
            if piece.is_empty:
                continue
            if piece.area < CRUMB_M2:
                small.append(piece)
                continue
            near = [p["review"] for p in mine if p["geometry"].intersection(piece).area > 0]
            rows.append({"src_row": src_row, "status": lab, "review": _join_notes(near), "geometry": piece,
                         "cut": True})
    for c in small:                            # crumbs join the piece they share the longest edge with
        shared = [_shared_length(c, r["geometry"]) for r in rows]
        k = int(np.argmax(shared)) if shared else -1
        joined = _polygonal(shapely.union(rows[k]["geometry"], c)) if k >= 0 and shared[k] > 1e-2 else None
        if joined is not None and joined.geom_type == "Polygon":
            rows[k]["geometry"] = joined
        elif c.area >= DUST_M2:
            lab = next(p["label"] for p in parts if p["geometry"].intersection(c).area > 0) if any(
                p["geometry"].intersection(c).area > 0 for p in parts) else "standing"
            rows.append({"src_row": src_row, "status": lab, "review": "", "geometry": c, "cut": True})
        else:
            crumbs += float(c.area)
    for r in rows:
        r["area_ac"] = area_ac(r["geometry"])
        if r["geometry"].area / ACRE < SMALL_PIECE_AC:
            r["review"] = _join_notes([r["review"], REVIEW_SMALL])
        metric.append(r["geometry"])
    check = tiling_errors(poly_m, metric)
    check["crumbs_m2"] = crumbs
    out = gpd.GeoSeries([r["geometry"] for r in rows], crs=METRIC_CRS).to_crs(DELIVERY_CRS)
    final, repaired = [], 0
    for r, g in zip(rows, out):
        if g.is_valid:
            final.append({**r, "geometry": g})
            continue
        repaired += 1
        bits = [b for b in shapely.get_parts(_polygonal(g)) if not b.is_empty]
        back = gpd.GeoSeries(bits, crs=DELIVERY_CRS).to_crs(METRIC_CRS)
        for b, bm in zip(bits, back):
            if bm.area < CRUMB_M2:
                crumbs += float(bm.area)
                continue
            final.append({**r, "geometry": b, "area_ac": area_ac(bm)})
    check["crumbs_m2"] = crumbs
    check["repaired_after_reprojection"] = repaired
    return final, check


# ----------------------------------------------------------------------------------------------- one area
def out_dir(aoi: int, out_root=OUT) -> Path:
    return Path(out_root) / f"aoi{int(aoi)}"


def run_area(aoi: int, cfg: dict, ref_day: str | None = None, out_root=OUT, rows=None, zones: bool = True,
             earlier: bool | None = None, switches: dict | None = None) -> dict:
    """Label every buyer polygon of one area and write the outputs; returns the summary. Steps: parts from the
    field layer -> one label image -> every image read once (all pixels of all parts) -> reference day -> image
    zones inside large parts (``zones``) -> part curves -> rule per part -> no-data parts inherit -> polygons
    written back whole or cut. Why one function per area: areas are independent, so many run side by side in a
    process pool."""
    import geopandas as gpd

    t0 = time.time()
    timing = {}
    aoi = int(aoi)
    buyer = buyer_polygons(aoi, cfg, rows)
    polys_m = buyer.to_crs(METRIC_CRS)            # a reprojected COPY for geometry work; `buyer` stays untouched
    fields = field_layer(aoi, cfg)
    timing["read_vectors_s"] = time.time() - t0

    t = time.time()
    gstats: dict = {}
    parts = area_parts(polys_m.geometry, fields, gstats)
    parts["area_ac"] = parts.geometry.area / ACRE
    timing["parts_s"] = time.time() - t

    t = time.time()
    # a per-area reference day from the local config ("ref_days": {"<area id>": "YYYY-MM-DD"}) when none is given;
    # images are read up to the later of that day and the default window's end
    ref_day = ref_day or {str(k): v for k, v in (cfg.get("ref_days") or {}).items()}.get(str(aoi))
    end = max(pd.Timestamp(ref_day), pd.Timestamp(REF_FALLBACK[1])) if ref_day else pd.Timestamp(REF_FALLBACK[1])
    files = image_dates(aoi, cfg.get("images") or DEFAULT_IMAGES, SERIES_START, str(end.date()))
    if not files:
        raise FileNotFoundError(f"area {aoi}: no images in {cfg.get('images') or DEFAULT_IMAGES}")
    import rasterio

    with rasterio.open(files[0][1]) as src:
        transform, shape = src.transform, (src.height, src.width)
        if src.crs is None or src.crs.to_epsg() != METRIC_CRS:
            raise ValueError(f"{files[0][1].name}: CRS {src.crs}, expected EPSG:{METRIC_CRS}")
    lab = label_image(parts, transform, shape)
    stored = np.flatnonzero(lab.ravel() > 0)              # every pixel of every part, read once
    grid, dates, ndvi, clear, share = read_series(files, stored)
    timing["read_images_s"] = time.time() - t

    t = time.time()
    if ref_day:
        ref = pd.Timestamp(ref_day)
        if ref not in dates:
            raise ValueError(f"area {aoi}: no image on the reference day {ref.date()}")
        inside = pd.Timestamp(REF_WINDOW[0]) <= ref <= pd.Timestamp(REF_WINDOW[1])
    else:
        ref, inside = reference_day(dates, share)
    keep = dates <= ref
    dates, ndvi, clear, share = dates[keep], ndvi[keep], clear[keep], share[keep]
    days = (dates - DAY0).days.to_numpy().astype(float)
    timing["ref_day_s"] = time.time() - t

    t = time.time()
    zstats = {"parts_examined": 0, "parts_divided": 0, "zones_made": 0, "pixel_rule_calls": 0, "zones_retry": 0,
              "zones_fallback": 0}
    if zones:
        parts, zstats = split_zones(parts, lab, transform, stored, days, ndvi, clear)
        if zstats["parts_divided"]:
            lab = label_image(parts, transform, shape)
    else:
        parts["zone"], parts["from_zone"] = 0, False
    timing["zones_s"] = time.time() - t

    t = time.time()
    ids, part_of, n_all = used_pixels(lab)
    col = np.searchsorted(stored, ids)
    col = np.minimum(col, len(stored) - 1)
    known = stored[col] == ids                            # a pixel of the new parts that was not read (expected: none)
    zstats["pixels_not_read"] = int((~known).sum())
    ids, part_of, col = ids[known], part_of[known], col[known]
    med, sh = part_curves(part_of, len(parts), ndvi[:, col], clear[:, col])
    n_used = np.bincount(part_of, minlength=len(parts) + 1)[1:]
    pix_all = n_all[1:len(parts) + 1] if len(n_all) > 1 else np.zeros(len(parts), int)
    pix_all = np.pad(pix_all, (0, len(parts) - len(pix_all)))

    status, drop, vdates, vvals = [], [], [], []
    earlier_cut_on = EARLIER_CUT if earlier is None else bool(earlier)
    sw = switches or {}
    trim_peak_on = bool(sw.get("trim_earlier_peak", TRIM_EARLIER_PEAK))
    after_canopy_on = bool(sw.get("canopy_guard", EARLIER_CUT_AFTER_CANOPY))
    few = np.zeros(len(parts), dtype=bool)
    # a polygon that is one part has nobody to inherit from: it is judged on whatever pixels it has (at least one)
    lone = parts.groupby("src_row")["part"].transform("size").to_numpy() == 1
    causes = []
    trimmed = np.zeros(len(parts), dtype=bool)
    trim_date = [None] * len(parts)
    cut_from = [None] * len(parts)                 # first low view of an earlier cut (relabelled parts)
    dip_from = [None] * len(parts)                 # first low view of a dip that did not go bare (label kept)
    cut_kind = [None] * len(parts)
    flags = [[] for _ in range(len(parts))]
    for i in range(len(parts)):
        ok = (sh[i] >= MIN_CLEAR_SHARE) & np.isfinite(med[i])
        vdates.append([str(x.date()) for x in dates[ok]])
        vvals.append([round(float(x), 4) for x in med[i][ok]])
        few[i] = pix_all[i] < MIN_PART_PIXELS
        if few[i] and not (lone[i] and pix_all[i] >= 1):
            r = {"status": "no data", "drop_share": np.nan}
            causes.append("no pixel" if pix_all[i] == 0 else f"fewer than {MIN_PART_PIXELS} pixels")
        else:
            r = field_status(days[ok], med[i][ok])
            if (earlier_peak(med[i][ok], vdates[i]) if trim_peak_on
                    else r["status"] not in CODE and first_view_peak(med[i][ok])):
                r2, td = trimmed_status(days[ok], med[i][ok], vdates[i])
                if r2["status"] in CODE or r["status"] not in CODE:   # the trimmed curve decides (or nothing does)
                    trimmed[i], trim_date[i] = True, td
                    if r2["status"] in CODE:
                        r = r2
            causes.append(no_data_cause(med[i][ok], vdates[i]) if r["status"] not in CODE else "")
            if r["status"] in CODE:
                # the curve the rule decided on (from the trim date for a trimmed part) and its own cut level
                k0 = vdates[i].index(trim_date[i]) if trimmed[i] else 0
                cv, cd = med[i][ok][k0:], vdates[i][k0:]
                lv = cut_level(days[ok][k0:], cv)
                if lv is None or not np.isclose(lv["drop_share"], r["drop_share"], equal_nan=True, rtol=0, atol=1e-9):
                    raise RuntimeError(f"cut_level disagrees with crop_stage.field_status on part {i}")
                if r["status"] == "standing" and earlier_cut_on:
                    when, kind = earlier_cut(cv, cd, lv["cut"], canopy=lv["canopy"] if after_canopy_on else None,
                                             bare=lv["empty"] + (lv["canopy"] - lv["empty"]) / 2)
                    cut_kind[i] = kind
                    if kind == "bare":
                        cut_from[i] = when
                        r = {**r, "status": "harvested"}
                        flags[i].append(REVIEW_EARLIER_CUT)
                    elif kind == "dip":
                        dip_from[i] = when
                        flags[i].append(REVIEW_DIP)
                if r["status"] == "standing":
                    allv = med[i][ok]
                    half = (np.min(allv) + np.max(allv)) / 2
                    late = allv[np.asarray(vdates[i]) > MAP_DATE]
                    if vdates[i][-1] == str(ref.date()) and allv[-1] < WATER_NDVI and (not len(late) or late.max() < half):
                        flags[i].append(REVIEW_WATER)
        status.append(r["status"])
        drop.append(float(r["drop_share"]))
    parts["pixels"] = pix_all.astype(int)
    parts["used_pixels"] = n_used.astype(int)
    parts["n_views"] = [len(v) for v in vvals]
    parts["rule_status"] = status
    parts["no_data_cause"] = causes
    parts["trimmed"] = trimmed
    parts["trim_date"] = trim_date
    parts["earlier_cut_from"] = cut_from
    parts["dip_from"] = dip_from
    parts["drop_share"] = drop
    parts["ndvi_dates"] = vdates
    parts["ndvi"] = vvals

    # "green all season": a standing part whose LOWEST clear view (March to the reference day, with dry-season views
    # seen) stays above the half-way level between the area's typical bare level (median of all parts' lowest
    # views) and the part's own peak.
    lows = [min(v) for v in vvals if len(v)]
    area_bare = float(np.median(lows)) if lows else np.nan
    for i in range(len(parts)):
        v = vvals[i]
        if status[i] == "standing" and len(v) >= 6 and any(d < DRY_SEASON_END for d in vdates[i]):
            if min(v) > (area_bare + max(v)) / 2:
                flags[i].append(REVIEW_TREES)

    labels, notes = [None] * len(parts), [""] * len(parts)
    for src, grp in parts.groupby("src_row", sort=True):
        ix = grp.index.to_list()
        lb, nt = resolve_labels([status[i] for i in ix], [parts.at[i, "area_ac"] for i in ix])
        for i, a, b in zip(ix, lb, nt):
            labels[i], notes[i] = a, b
    big_undivided = fields is None
    for i in range(len(parts)):
        extra = []
        if parts.at[i, "geom_note"]:
            extra.append(parts.at[i, "geom_note"])
        if trimmed[i] and status[i] in CODE:
            extra.append(REVIEW_TRIMMED)
        extra += flags[i]
        if few[i]:
            extra.append(REVIEW_FEW_PIXELS)
        if close_to_cut(drop[i]):
            extra.append(REVIEW_CLOSE)
        if big_undivided and parts.at[i, "area_ac"] > NOT_DIVIDED_AC:
            extra.append(REVIEW_NOT_DIVIDED)
        if not inside:
            extra.append(REVIEW_OUTSIDE)
        notes[i] = _join_notes([notes[i]] + extra)
    parts["label"] = labels
    parts["review"] = notes
    timing["rule_s"] = time.time() - t

    t = time.time()
    out_rows, worst = [], {"overlap_m2": 0.0, "union_diff_m2": 0.0, "crumbs_m2": 0.0}
    worst_row = None
    for k in ("cut_retry", "cut_fallback", "repaired_after_reprojection"):
        gstats[k] = 0
    for src, grp in parts.groupby("src_row", sort=True):
        prt = [{"label": r.label, "review": r.review, "geometry": r.geometry} for r in grp.itertuples()]
        rws, chk = polygon_output(int(src), buyer.geometry.loc[src], polys_m.geometry.loc[src], prt)
        out_rows += rws
        if chk["union_diff_m2"] > worst["union_diff_m2"]:
            worst_row = int(src)
        for k in worst:
            worst[k] = max(worst[k], chk[k])
        gstats["cut_retry"] += chk.get("retry", 0)
        gstats["cut_fallback"] += chk.get("fallback", 0)
        gstats["repaired_after_reprojection"] += chk.get("repaired_after_reprojection", 0)
    res = gpd.GeoDataFrame(out_rows, geometry="geometry", crs=DELIVERY_CRS)
    res["predicted"] = res["status"].map(CODE).astype("int32")
    res["img_date"] = str(ref.date())
    res = res[["src_row", "predicted", "status", "area_ac", "img_date", "review", "cut", "geometry"]]
    part_tiling = {"overlap_m2": 0.0, "union_diff_m2": 0.0}
    for src, grp in parts.groupby("src_row", sort=True):
        if len(grp) > 1:
            c = tiling_errors(polys_m.geometry.loc[src], grp.geometry)
            for k in part_tiling:
                part_tiling[k] = max(part_tiling[k], c[k])

    d = out_dir(aoi, out_root)
    d.mkdir(parents=True, exist_ok=True)
    res.drop(columns="cut").to_file(d / f"aoi{aoi}_harvest_status.gpkg", driver="GPKG", engine="pyogrio")
    parts.assign(label=parts["label"].fillna("standing")).to_parquet(d / f"aoi{aoi}_parts.parquet")
    reviewer_parts(parts, dates, med, sh, share).to_file(d / f"aoi{aoi}_parts.gpkg", driver="GPKG", engine="pyogrio")
    timing["write_s"] = time.time() - t
    timing["total_s"] = time.time() - t0

    per_poly = parts.groupby("src_row").size()
    cut_rows = set(res.loc[res["cut"], "src_row"])
    rv = res["review"].str.split("; ").explode()
    summary = {
        "aoi": aoi, "img_date": str(ref.date()), "img_date_in_window": bool(inside),
        "ref_day_given": bool(ref_day), "dates_used": len(dates), "first_date": str(dates[0].date()),
        "clear_share_on_img_date": round(float(share[-1]), 3) if np.isfinite(share[-1]) else None,
        "field_layer": fields is not None, "fields": 0 if fields is None else int(len(fields)),
        "polygons_in": int(len(buyer)), "parts": int(len(parts)),
        "parts_per_polygon": {"min": int(per_poly.min()), "median": float(per_poly.median()),
                              "max": int(per_poly.max())},
        "polygons_cut": len(cut_rows), "polygons_out": int(len(res)),
        "acres_in": round(float(polys_m.area.sum() / ACRE), 3),
        "acres_standing": round(float(res.loc[res.status == "standing", "area_ac"].sum()), 3),
        "acres_harvested": round(float(res.loc[res.status == "harvested", "area_ac"].sum()), 3),
        "polygons_out_standing": int((res.status == "standing").sum()),
        "polygons_out_harvested": int((res.status == "harvested").sum()),
        "part_rule_status": {k: int(v) for k, v in pd.Series(status).value_counts().items()},
        "no_data_causes": {k: int(v) for k, v in pd.Series([c for c in causes if c]).value_counts().items()},
        "switches": {"trim_earlier_peak": trim_peak_on, "canopy_guard": after_canopy_on},
        "earlier_cut": {"on": earlier_cut_on, "parts": int(sum(c is not None for c in cut_from)),
                        "acres": round(float(parts.loc[[c is not None for c in cut_from], "area_ac"].sum()), 3),
                        "dip_parts": int(sum(c is not None for c in dip_from)),
                        "dip_acres": round(float(parts.loc[[c is not None for c in dip_from], "area_ac"].sum()), 3)},
        "views_per_part": {"median": float(np.median(parts["n_views"])) if len(parts) else 0.0,
                           "p10": float(np.percentile(parts["n_views"], 10)) if len(parts) else 0.0},
        "trimmed": {"parts": int(trimmed.sum()),
                    "acres": round(float(parts.loc[trimmed, "area_ac"].sum()), 3),
                    "status": {k: int(v) for k, v in pd.Series(np.array(status, dtype=object)[trimmed])
                               .value_counts().items()}},
        "review_counts": {k: int(v) for k, v in rv[rv != ""].value_counts().items()},
        "geometry": gstats, "check_cut_max_union_diff_src_row": worst_row,
        "zones": {"on": bool(zones), "min_part_acres": ZONE_MIN_PART_ACRES, "min_zone_acres": ZONE_MIN_ACRES,
                  **zstats},
        "check_parts_max_overlap_m2": part_tiling["overlap_m2"],
        "check_parts_max_union_diff_m2": part_tiling["union_diff_m2"],
        "check_cut_max_overlap_m2": worst["overlap_m2"],
        "check_cut_max_union_diff_m2": worst["union_diff_m2"],
        "check_cut_max_crumbs_dropped_m2": worst["crumbs_m2"],
        "timing_s": {k: round(v, 2) for k, v in timing.items()},
    }
    summary.update(delivery_checks(aoi, buyer, cfg, out_root))
    (d / f"aoi{aoi}_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


#: Number of latest clear dates written as columns into the reviewer's parts layer.
REVIEW_DATES = 8


def reviewer_parts(parts, dates, med, sh, share, n_dates: int = REVIEW_DATES):
    """One polygon per final part (EPSG:4326) for a reviewer in QGIS: ``src_row, part, zone, field_id, area_ac,
    label, rule_status, drop_share, review`` and the part's median NDVI on the area's last ``n_dates`` clear dates
    (columns ``n_MMDD``; empty where the part itself was not clear enough that day). Why: clicking a part should
    show why it got its label, without opening the parquet table."""
    import geopandas as gpd

    clear_days = np.flatnonzero(np.nan_to_num(share) >= MIN_CLEAR_SHARE)[-n_dates:]
    out = gpd.GeoDataFrame(
        {"src_row": parts["src_row"].astype(int), "part": parts["part"].astype(int),
         "zone": parts["zone"].astype(int), "field_id": parts["field_id"].astype(object),
         "area_ac": parts["area_ac"].round(3), "label": parts["label"].fillna("standing"),
         "rule_status": parts["rule_status"], "drop_share": parts["drop_share"].round(3),
         "review": parts["review"], "trimmed": parts["trimmed"].astype(bool),
         "trim_date": parts["trim_date"].astype(object)}, geometry=parts.geometry.values, crs=parts.crs)
    for j in clear_days:
        v = np.where(sh[:, j] >= MIN_CLEAR_SHARE, med[:, j], np.nan)
        out[f"n_{dates[j]:%m%d}"] = np.round(v, 3)
    return out.to_crs(DELIVERY_CRS)


def delivery_checks(aoi: int, buyer, cfg: dict | None = None, out_root=OUT) -> dict:
    """Re-read the written layer and check it against the buyer file: unsplit polygons identical (exact equality,
    same vertex count), cut polygons tile their original after the delivery reprojection (overlap and union
    difference in m2, measured in EPSG:32646), every buyer row present. Why re-read: what counts is the file the
    buyer receives, not the objects in memory."""
    import geopandas as gpd
    import shapely

    res = gpd.read_file(out_dir(aoi, out_root) / f"aoi{int(aoi)}_harvest_status.gpkg")
    n = res.groupby("src_row").size()
    single = n.index[n == 1]
    a = res.set_index("src_row").geometry.loc[single]
    b = buyer.geometry.loc[single]
    exact = shapely.equals_exact(a.to_numpy(), b.to_numpy(), tolerance=0.0)
    same_vertices = shapely.get_num_coordinates(a.to_numpy()) == shapely.get_num_coordinates(b.to_numpy())
    multi = n.index[n > 1]
    worst_o = worst_u = 0.0
    if len(multi):
        rm = res[res.src_row.isin(multi)].to_crs(METRIC_CRS)
        bm = buyer.loc[multi].to_crs(METRIC_CRS)
        for src, grp in rm.groupby("src_row"):
            c = tiling_errors(bm.geometry.loc[src], grp.geometry)
            worst_o, worst_u = max(worst_o, c["overlap_m2"]), max(worst_u, c["union_diff_m2"])
    return {"delivered_unsplit": int(len(single)), "delivered_unsplit_exact": int(exact.sum()),
            "delivered_unsplit_same_vertices": int(same_vertices.sum()),
            "delivered_all_rows_present": bool(set(buyer.index) == set(res.src_row)),
            "delivered_single_part": bool((res.geom_type == "Polygon").all()),
            "delivered_cut_max_overlap_m2": worst_o, "delivered_cut_max_union_diff_m2": worst_u}


# ----------------------------------------------------------------------------------------------- many areas
def quicklook(aoi: int, dates, out_root=OUT, images=DEFAULT_IMAGES, bands=("B5", "B3", "B2")) -> list[Path]:
    """One picture per image date: the area's image (5-3-2 by default, each band stretched on its own clear pixels)
    with the delivered polygons outlined in the colour of their label (orange = harvested, cyan = standing).

    Why: a label that says "almost the whole area is cut" has to be looked at on the image before anyone trusts it,
    and the same picture on an earlier date shows whether the crop was standing then. Written to
    ``<out_root>/aoi<ID>/quicklook/<date>.png``."""
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio

    d = out_dir(aoi, out_root)
    g = gpd.read_file(d / f"aoi{aoi}_harvest_status.gpkg")
    outs = []
    for day in dates:
        f = Path(images) / f"aoi{aoi}" / f"aoi{aoi}_{day[:7]}_S2_{day}.tif"
        with rasterio.open(f) as ds:
            des = list(ds.descriptions)
            img = np.dstack([ds.read(des.index(b) + 1).astype("float32") for b in bands])
            clear = (ds.read(des.index("clear") + 1) >= CLEAR_MIN) & (img[..., 0] > 0)
            ext = (ds.bounds.left, ds.bounds.right, ds.bounds.bottom, ds.bounds.top)
            gm = g.to_crs(ds.crs)
        ok = clear if clear.sum() > 100 else img[..., 0] > 0
        for k in range(3):
            lo, hi = np.percentile(img[..., k][ok], [2, 98])
            img[..., k] = np.clip((img[..., k] - lo) / max(hi - lo, 1.0), 0, 1) ** 0.7
        fig, ax = plt.subplots(figsize=(14, 14 * img.shape[0] / img.shape[1]))
        ax.imshow(img, extent=ext, interpolation="nearest")
        for row in gm.itertuples():
            ax.plot(*np.asarray(row.geometry.exterior.coords).T, lw=1.0,
                    color="#ff8c00" if row.status == "harvested" else "#00e5ff")
        ax.set_xlim(ext[0], ext[1]), ax.set_ylim(ext[2], ext[3])
        ax.set_axis_off()
        ax.set_title(f"{day}  {'-'.join(bands)}  clear {clear.mean():.0%}  orange = harvested, cyan = standing", fontsize=11)
        out = d / "quicklook" / f"{day}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        outs.append(out)
    return outs


def _worker(args):
    """Run one area inside a pool worker; a failure is returned, not raised. Why: one broken area must not stop
    a run over two hundred."""
    aoi, cfg, ref_day, out_root, rows, zones, earlier, switches = args
    try:
        s = run_area(aoi, cfg, ref_day, out_root, rows, zones, earlier, switches)
        return aoi, "done", s.get("timing_s", {}).get("total_s"), ""
    except Exception as e:  # noqa: BLE001 - recorded and reported
        return aoi, "failed", None, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"


def run(aois, cfg: dict, ref_day: str | None = None, workers: int | None = None, force: bool = False,
        out_root=OUT, zones: bool = True, earlier: bool | None = None, switches: dict | None = None) -> pd.DataFrame:
    """Run many areas in a process pool, skipping areas whose summary exists (unless ``force``). Returns a table
    area / state / seconds / error and appends it to ``<out_root>/run_log.csv``. Why a pool: areas are independent
    and each one uses one core for a few seconds to minutes."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from ..resources import cpu_workers, detect_resources, limit_worker_threads

    rows_by_area = area_rows(cfg)
    todo, log = [], []
    for a in aois:
        a = int(a)
        if not force and (out_dir(a, out_root) / f"aoi{a}_summary.json").exists():
            log.append((a, "skipped (done)", None, ""))
        elif a not in rows_by_area:
            log.append((a, "failed", None, "area has no buyer polygons"))
        else:
            todo.append(a)
    # largest areas first, so the pool does not end waiting on one big area started last
    todo.sort(key=lambda a: -len(rows_by_area[a]))
    n = workers or cpu_workers(detect_resources(), mem_per_worker_bytes=1024**3)
    n = max(1, min(n, len(todo))) if todo else 1
    if todo:
        jobs = [(a, cfg, ref_day, str(out_root), rows_by_area[a], zones, earlier, switches) for a in todo]
        if n == 1:
            for j in jobs:
                log.append(_worker(j))
                print(*log[-1][:3], flush=True)
        else:
            with ProcessPoolExecutor(max_workers=n, initializer=limit_worker_threads, initargs=(1,)) as ex:
                futs = [ex.submit(_worker, j) for j in jobs]
                for f in as_completed(futs):
                    log.append(f.result())
                    print(*log[-1][:3], (log[-1][3].splitlines() or [""])[0], flush=True)
    t = pd.DataFrame(log, columns=["aoi", "state", "seconds", "error"])
    Path(out_root).mkdir(parents=True, exist_ok=True)
    lp = Path(out_root) / "run_log.csv"
    t.assign(logged=pd.Timestamp.now().isoformat(timespec="seconds")).to_csv(lp, mode="a", header=not lp.exists(),
                                                                             index=False)
    return t


def merge(out_root=OUT) -> dict:
    """Join every finished area into ``harvest_status_all.gpkg`` and ``harvest_status_all.shp`` (column ``aoi`` =
    internal area id added) and write ``acres_by_area.csv``. Why: the buyer receives one layer, and the per-area
    table lets anyone check totals area by area."""
    import geopandas as gpd

    parts, table = [], []
    for s in sorted(Path(out_root).glob("aoi*/aoi*_summary.json")):
        sm = json.loads(s.read_text())
        g = gpd.read_file(s.parent / f"aoi{sm['aoi']}_harvest_status.gpkg")
        g.insert(0, "aoi", int(sm["aoi"]))
        parts.append(g)
        table.append({k: sm.get(k) for k in ("aoi", "img_date", "polygons_in", "polygons_cut", "polygons_out",
                                             "acres_in", "acres_standing", "acres_harvested")})
    if not parts:
        raise FileNotFoundError(f"no finished area under {out_root}")
    allg = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=DELIVERY_CRS)
    out = Path(out_root)
    allg.to_file(out / "harvest_status_all.gpkg", driver="GPKG", engine="pyogrio")
    allg.to_file(out / "harvest_status_all.shp", engine="pyogrio")
    t = pd.DataFrame(table).sort_values("aoi")
    t.to_csv(out / "acres_by_area.csv", index=False)
    return {"areas": len(t), "polygons": int(len(allg)), "acres_standing": round(float(t.acres_standing.sum()), 3),
            "acres_harvested": round(float(t.acres_harvested.sum()), 3)}


def summarize(out_root=OUT) -> dict:
    """All finished areas' summaries in one table (``harvest_status_area_summary.csv``) and the totals: areas,
    polygons in / out / cut, acres, reference days, review counts, no-data causes, geometry retries / fallbacks and
    the worst geometry checks. Why: one look tells whether a run over all areas is deliverable."""
    rows, reviews, causes, trims, geo = [], {}, {}, {}, {}
    for f in sorted(Path(out_root).glob("aoi*/aoi*_summary.json")):
        sm = json.loads(f.read_text())
        rows.append({"aoi": sm["aoi"], "img_date": sm["img_date"], "in_window": sm["img_date_in_window"],
                     "first_date": sm["first_date"], "field_layer": sm["field_layer"],
                     "polygons_in": sm["polygons_in"], "polygons_out": sm["polygons_out"],
                     "polygons_cut": sm["polygons_cut"], "acres_in": sm["acres_in"],
                     "acres_standing": sm["acres_standing"], "acres_harvested": sm["acres_harvested"],
                     "not_classified": sm["review_counts"].get(REVIEW_NO_VIEW, 0),
                     "zones_divided": sm["zones"]["parts_divided"],
                     "earlier_cut_parts": (sm.get("earlier_cut") or {}).get("parts", 0),
                     "earlier_cut_acres": (sm.get("earlier_cut") or {}).get("acres", 0.0),
                     "dip_parts": (sm.get("earlier_cut") or {}).get("dip_parts", 0),
                     "dip_acres": (sm.get("earlier_cut") or {}).get("dip_acres", 0.0),
                     "trimmed_parts": (sm.get("trimmed") or {}).get("parts", 0),
                     "trimmed_acres": (sm.get("trimmed") or {}).get("acres", 0.0),
                     "views_median": (sm.get("views_per_part") or {}).get("median"),
                     "unsplit_exact": sm["delivered_unsplit"] == sm["delivered_unsplit_exact"]
                     == sm["delivered_unsplit_same_vertices"], "rows_ok": sm["delivered_all_rows_present"],
                     "single_part": sm["delivered_single_part"],
                     "max_overlap_m2": sm["delivered_cut_max_overlap_m2"],
                     "max_union_diff_m2": sm["delivered_cut_max_union_diff_m2"],
                     "worst_src_row": sm.get("check_cut_max_union_diff_src_row"),
                     "seconds": sm["timing_s"]["total_s"]})
        tr = sm.get("trimmed") or {}
        trims["parts"] = trims.get("parts", 0) + int(tr.get("parts", 0))
        trims["acres"] = round(trims.get("acres", 0.0) + float(tr.get("acres", 0.0)), 3)
        for k, v in (tr.get("status") or {}).items():
            trims[k] = trims.get(k, 0) + int(v)
        for acc, key in ((reviews, "review_counts"), (causes, "no_data_causes"), (geo, "geometry")):
            for k, v in (sm.get(key) or {}).items():
                acc[k] = acc.get(k, 0) + int(v)
    t = pd.DataFrame(rows).sort_values("aoi")
    t.to_csv(Path(out_root) / "harvest_status_area_summary.csv", index=False)
    worst = t.loc[t["max_union_diff_m2"].idxmax()]
    return {"areas": int(len(t)), "polygons_in": int(t.polygons_in.sum()), "polygons_out": int(t.polygons_out.sum()),
            "polygons_cut": int(t.polygons_cut.sum()), "acres_in": round(float(t.acres_in.sum()), 3),
            "acres_standing": round(float(t.acres_standing.sum()), 3),
            "acres_harvested": round(float(t.acres_harvested.sum()), 3),
            "img_dates": {k: int(v) for k, v in t.img_date.value_counts().sort_index().items()},
            "areas_outside_window": int((~t.in_window).sum()),
            "series_first_month": {k: int(v) for k, v in t.first_date.str[:7].value_counts().sort_index().items()},
            "areas_without_field_layer": t.loc[~t.field_layer, "aoi"].tolist(),
            "review_counts": reviews, "no_data_causes": causes, "trimmed": trims, "geometry": geo,
            "unsplit_exact_all": bool(t.unsplit_exact.all()), "rows_ok_all": bool(t.rows_ok.all()),
            "single_part_all": bool(t.single_part.all()), "max_overlap_m2": float(t.max_overlap_m2.max()),
            "max_union_diff_m2": float(worst.max_union_diff_m2),
            "max_union_diff_at": [int(worst.aoi), worst.worst_src_row],
            "earlier_cut": {"parts": int(t.earlier_cut_parts.sum()), "acres": round(float(t.earlier_cut_acres.sum()), 3),
                            "dip_parts": int(t.dip_parts.sum()), "dip_acres": round(float(t.dip_acres.sum()), 3),
                            "top_areas": {int(r.aoi): [int(r.earlier_cut_parts), round(float(r.earlier_cut_acres), 1)]
                                          for r in t.nlargest(10, "earlier_cut_acres").itertuples()}},
            "views_median_of_area_medians": float(t.views_median.median()),
            "seconds_sum": round(float(t.seconds.sum()), 1), "seconds_max": float(t.seconds.max())}


# ----------------------------------------------------------------------------------------------- validation
def field_labels(parts: pd.DataFrame) -> pd.DataFrame:
    """Per ``field_id``: acres labelled standing / harvested over its parts, the majority label and whether the
    field is mixed. Why: image zones split one field into several parts, so a field-level truth is compared on
    acres, not part by part."""
    t = parts.dropna(subset=["field_id"]).assign(label=lambda x: x["label"].fillna("standing"))
    ac = t.pivot_table(index="field_id", columns="label", values="area_ac", aggfunc="sum", fill_value=0.0)
    ac = ac.reindex(columns=["standing", "harvested"], fill_value=0.0)
    out = pd.DataFrame({"ac_standing": ac["standing"], "ac_harvested": ac["harvested"]})
    out["major"] = np.where(out["ac_harvested"] > out["ac_standing"], "harvested", "standing")
    out["mixed"] = (out["ac_standing"] > 0) & (out["ac_harvested"] > 0)
    out["n_parts"] = t.groupby("field_id").size()
    return out


def check(aoi: int, truth, hand_set=(), from_date: str = "2026-10-01", out_root=OUT, baseline=None) -> dict:
    """Compare labels with an accepted field layer (``field_id`` + ``status``), for validation only. Why separate:
    the truth is never read by the labelling, only here, afterwards.

    Reports the 2x2 table per field (majority label by acres) and in acres (each part's acres under its own
    label), the agreement, and every field that disagrees or is mixed, with each part's NDVI views from
    ``from_date``. ``hand_set`` = field ids (or id suffixes) whose truth was set by hand. ``baseline`` = another
    output root of the same area (e.g. a run without zones): fields whose label changed against it are listed."""
    import geopandas as gpd

    p = pd.read_parquet(out_dir(aoi, out_root) / f"aoi{int(aoi)}_parts.parquet")
    tr = gpd.read_file(truth)[["field_id", "status"]].rename(columns={"status": "truth"}).set_index("field_id")
    f = field_labels(p).join(tr, how="inner")
    j = p.merge(tr.reset_index(), on="field_id", how="inner")
    tab_n = pd.crosstab(f["truth"], f["major"], margins=True)
    tab_ac = pd.crosstab(j["truth"], j["label"], values=j["area_ac"], aggfunc="sum", margins=True).round(3)
    agree = f["truth"] == f["major"]
    ac_agree = float(j.loc[j["truth"] == j["label"], "area_ac"].sum() / j["area_ac"].sum())
    changed = []
    if baseline is not None:
        b = field_labels(pd.read_parquet(out_dir(aoi, baseline) / f"aoi{int(aoi)}_parts.parquet"))
        both = f.join(b[["major", "mixed"]], rsuffix="_base", how="inner")
        for fid, r in both[(both["major"] != both["major_base"]) | (both["mixed"] != both["mixed_base"])].iterrows():
            changed.append({"field_id": fid, "truth": r.truth, "before": r.major_base, "now": r.major,
                            "mixed_now": bool(r.mixed), "ac_standing": round(r.ac_standing, 3),
                            "ac_harvested": round(r.ac_harvested, 3)})
    bad = []
    for fid in f.index[~agree | f["mixed"]]:
        for r in j[j["field_id"] == fid].itertuples():
            views = [(d, v) for d, v in zip(r.ndvi_dates, r.ndvi) if d >= from_date]
            bad.append({"field_id": fid, "src_row": int(r.src_row), "part": int(r.part), "zone": int(r.zone),
                        "area_ac": round(r.area_ac, 3), "label": r.label, "rule_status": r.rule_status,
                        "truth": r.truth, "drop_share": None if not np.isfinite(r.drop_share) else round(float(r.drop_share), 3),
                        "hand_set": any(str(fid).endswith(h) for h in hand_set), "review": r.review,
                        "ndvi_from": " ".join(f"{d[5:]}:{v:.2f}" for d, v in views)})
    return {"fields_joined": int(len(f)), "truth_fields": int(len(tr)), "parts_joined": int(len(j)),
            "parts_without_field": int(p["field_id"].isna().sum()), "fields_mixed": int(f["mixed"].sum()),
            "agreement_fields_pct": round(100 * float(agree.mean()), 2), "fields_agree": int(agree.sum()),
            "agreement_acres_pct": round(100 * ac_agree, 2),
            "table_fields": tab_n.to_string(), "table_acres": tab_ac.to_string(), "disagree_or_mixed": bad,
            "changed_vs_baseline": changed}


def pieces_ndvi(aoi: int, cfg: dict, dates, min_acres: float = 5.0, out_root=OUT) -> pd.DataFrame:
    """For every buyer polygon of at least ``min_acres``: its delivered pieces with label, acres, the number of image
    zones its parts made, and each piece's median NDVI (clear pixels, centre inside) on ``dates``. Why: the large
    polygons are where zones cut; the reviewer checks those first, and the NDVI of each piece on the last clear
    dates shows whether the cut is real."""
    import geopandas as gpd
    import rasterio

    d = out_dir(aoi, out_root)
    res = gpd.read_file(d / f"aoi{int(aoi)}_harvest_status.gpkg").to_crs(METRIC_CRS)
    parts = pd.read_parquet(d / f"aoi{int(aoi)}_parts.parquet", columns=["src_row", "zone"])
    tot = res.groupby("src_row")["area_ac"].sum()
    big = tot.index[tot >= min_acres]
    sel = res[res["src_row"].isin(big)].reset_index(drop=True)
    want = {pd.Timestamp(x) for x in dates}
    files = [(t, p) for t, p in image_dates(aoi, cfg.get("images") or DEFAULT_IMAGES, str(min(want).date()),
                                            str(max(want).date())) if t in want]
    with rasterio.open(files[0][1]) as src:
        lab = label_image(sel, src.transform, (src.height, src.width)).ravel()
    ids = np.flatnonzero(lab > 0)
    _, dd, nd, cl, _ = read_series(files, ids)
    table = sel[["src_row", "status", "area_ac"]].copy()
    table.insert(1, "polygon_ac", table["src_row"].map(tot).round(3))
    table.insert(2, "zones", table["src_row"].map(parts[parts["zone"] > 0].groupby("src_row").size()).fillna(0)
                 .astype(int))
    for k, t in enumerate(dd):
        v = pd.Series(np.where(cl[k], nd[k], np.nan)).groupby(lab[ids]).median()
        table[f"n_{t:%m%d}"] = (table.index + 1).map(v).astype(float).round(3)
    missing = sorted(want - set(dd))
    if missing:
        warnings.warn(f"no image on {[str(m.date()) for m in missing]}")
    return table.sort_values(["polygon_ac", "src_row", "status"], ascending=[False, True, False])


# ----------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["run", "merge", "check", "pieces", "quicklook", "summary"])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="local JSON config with the input paths")
    ap.add_argument("--aois", nargs="*", help="run: area ids, or 'all'")
    ap.add_argument("--aoi", type=int, help="check: the area")
    ap.add_argument("--ref-day", help="run: reference day YYYY-MM-DD (default: chosen per area)")
    ap.add_argument("--workers", type=int, help="run: worker processes (default: from the machine)")
    ap.add_argument("--force", action="store_true", help="run: redo areas already done")
    ap.add_argument("--no-zones", action="store_true", help="run: do not divide large parts into image zones")
    ap.add_argument("--no-earlier-cut", action="store_true",
                    help="run: do not relabel standing parts that were cut after the map date and are green again")
    ap.add_argument("--no-trim-earlier-peak", action="store_true",
                    help="run: trim only when the maximum is the first view and the rule found nothing (older runs)")
    ap.add_argument("--no-canopy-guard", action="store_true",
                    help="run: an earlier cut need not follow a view at the canopy level (older behaviour)")
    ap.add_argument("--truth", help="check: accepted field layer with field_id + status")
    ap.add_argument("--hand-set", nargs="*", default=[], help="check: field ids (or suffixes) set by hand in the truth")
    ap.add_argument("--out", default=str(OUT), help="output root")
    ap.add_argument("--baseline", help="check: output root of another run of the same area to compare with")
    ap.add_argument("--dates", nargs="*", default=[], help="pieces: image dates YYYY-MM-DD")
    ap.add_argument("--min-acres", type=float, default=5.0, help="pieces: smallest buyer polygon to list")
    a = ap.parse_args(argv)
    if a.step == "run":
        cfg = load_config(a.config)
        aois = sorted(area_rows(cfg)) if a.aois in (None, ["all"]) else [int(x) for x in a.aois]
        t = run(aois, cfg, a.ref_day, a.workers, a.force, a.out, zones=not a.no_zones,
                earlier=False if a.no_earlier_cut else None,
                switches={k: False for k, off in (("trim_earlier_peak", a.no_trim_earlier_peak),
                                                  ("canopy_guard", a.no_canopy_guard)) if off})
        print(t.drop(columns="error").to_string(index=False))
        for r in t[t.state == "failed"].itertuples():
            print(f"area {r.aoi} failed: {r.error}")
        for x in aois:
            s = out_dir(x, a.out) / f"aoi{x}_summary.json"
            if len(aois) <= 5 and s.exists():
                print(s.read_text())
    elif a.step == "quicklook":
        for o in quicklook(a.aoi, a.dates, a.out):
            print(o)
    elif a.step == "merge":
        print(json.dumps(merge(a.out), indent=1))
    elif a.step == "summary":
        print(json.dumps(summarize(a.out), indent=1, default=str))
    elif a.step == "pieces":
        if a.aoi is None:
            ap.error("pieces needs --aoi")
        with pd.option_context("display.width", 250, "display.max_rows", 500):
            print(pieces_ndvi(a.aoi, load_config(a.config), a.dates, a.min_acres, a.out).to_string(index=False))
    else:
        if a.aoi is None or not a.truth:
            ap.error("check needs --aoi and --truth")
        r = check(a.aoi, a.truth, a.hand_set, out_root=a.out, baseline=a.baseline)
        bad, changed = r.pop("disagree_or_mixed"), r.pop("changed_vs_baseline")
        print(r.pop("table_fields"))
        print(r.pop("table_acres"))
        print(json.dumps(r, indent=1))
        if bad:
            print(pd.DataFrame(bad).to_string(index=False))
        if a.baseline:
            print("fields changed against the baseline:", len(changed))
            if changed:
                print(pd.DataFrame(changed).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
