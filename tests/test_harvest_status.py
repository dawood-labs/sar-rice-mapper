"""Tests of the polygon harvest-status module on synthetic data only (no network, no real places).

The synthetic scene sits over the open ocean inside UTM zone 46N (the module's metric CRS): three buyer polygons,
six fields, and a small series of synthetic Sentinel-2 images whose NDVI per field is set by hand: standing fields
rise and stay green, harvested fields drop on the last views, one field is always under cloud.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import box

from sar_pipeline.analysis import crop_stage
from sar_pipeline.analysis import harvest_status as hs

# a neutral point over the open ocean, inside UTM zone 46N (90-96 E)
LON, LAT = 92.5, 5.0
X, Y = Transformer.from_crs(4326, hs.METRIC_CRS, always_xy=True).transform(LON, LAT)
X0, Y0 = float(np.floor(X / 10) * 10), float(np.floor(Y / 10) * 10)
W, H = 60, 40
AOI = 7

DATES = pd.date_range(end="2026-11-15", periods=17, freq="10D")


def _curve(harvested: bool) -> np.ndarray:
    """Empty field until August, green canopy from September; a harvested field falls on the last three views."""
    d = (DATES - pd.Timestamp("2026-08-01")).days.to_numpy()
    v = np.clip(0.2 + 0.6 * d / 31, 0.2, 0.8)
    if harvested:
        v[-3:] = 0.3
    return v


def _rect(x1, y1, x2, y2):
    """Box in metres relative to the grid's top-left corner (y downwards)."""
    return box(X0 + x1, Y0 - y2, X0 + x2, Y0 - y1)


# fields (relative metres): polygon 0 = A standing | gap | B harvested; polygon 1 = C, D standing;
# polygon 2 = E always cloudy, F harvested
FIELDS = {
    "f_A": (_rect(20, 100, 110, 200), False),
    "f_B": (_rect(130, 100, 220, 200), True),
    "f_C": (_rect(250, 100, 350, 200), False),
    "f_D": (_rect(350, 100, 450, 200), False),
    "f_E": (_rect(20, 250, 60, 380), True),
    "f_F": (_rect(60, 250, 220, 380), True),
}
BUYER_M = [_rect(20, 90, 220, 200), _rect(250, 100, 450, 200), _rect(20, 250, 220, 380)]


def _write_scene(tmp_path, with_fields: bool = True) -> dict:
    """Buyer shapefile (EPSG:4326), area table, field layer and images; returns the module config."""
    buyer = gpd.GeoDataFrame({"predicted": [7, 7, 7]}, geometry=BUYER_M, crs=hs.METRIC_CRS).to_crs(4326)
    buyer.to_file(tmp_path / "buyer.shp")
    pd.DataFrame({"aoi_id": ["x"] * 3, "internal": [AOI] * 3}).to_parquet(tmp_path / "polygon_aoi.parquet")
    gpd.GeoDataFrame({"field_id": list(FIELDS), "major_class": "rice"},
                     geometry=[g for g, _ in FIELDS.values()], crs=hs.METRIC_CRS).to_file(tmp_path / "fields.gpkg")
    # NDVI per pixel: painted by field, the gap in polygon 0 painted like its neighbour A
    tr = from_origin(X0, Y0, 10, 10)
    paint = [(_rect(20, 90, 120, 200), _curve(False)), (_rect(120, 90, 220, 200), _curve(True))]
    paint += [(g, _curve(h)) for k, (g, h) in FIELDS.items() if k not in ("f_A", "f_B")]
    from rasterio.features import rasterize

    lab = rasterize(((g, i + 1) for i, (g, _) in enumerate(paint)), out_shape=(H, W), transform=tr, fill=0)
    cloud = rasterize([(FIELDS["f_E"][0], 1)], out_shape=(H, W), transform=tr, fill=0).astype(bool)
    folder = tmp_path / "images" / f"aoi{AOI}"
    folder.mkdir(parents=True)
    for t, d in enumerate(DATES):
        nd = np.full((H, W), 0.5)
        for i, (_, c) in enumerate(paint):
            nd[lab == i + 1] = c[t]
        b4 = np.full((H, W), 1000.0)
        b8 = b4 * (1 + nd) / (1 - nd)
        clear = np.where(cloud, 0, 100)
        data = np.stack([b4 * 0.3, b4, b4, b4, b8, b4, b4, b4 * 0, b4 * 0 + 4, clear]).astype("uint16")
        with rasterio.open(folder / f"aoi{AOI}_{d:%Y-%m}_S2_{d:%Y-%m-%d}.tif", "w", driver="GTiff", width=W, height=H,
                           count=10, dtype="uint16", crs=f"EPSG:{hs.METRIC_CRS}", transform=tr, nodata=0) as dst:
            dst.write(data)
            for i, n in enumerate(("B2", "B3", "B4", "B5", "B8", "B11", "B12", "QA60", "SCL", "clear")):
                dst.set_band_description(i + 1, n)
    cfg = {"buyer_polygons": str(tmp_path / "buyer.shp"), "polygon_aoi": str(tmp_path / "polygon_aoi.parquet"),
           "images": str(tmp_path / "images"), "fields_root": str(tmp_path / "no_qc_folder")}
    if with_fields:
        cfg["field_layers"] = {str(AOI): str(tmp_path / "fields.gpkg")}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    return cfg


def _fields_gdf():
    return gpd.GeoDataFrame({"field_id": list(FIELDS)}, geometry=[g for g, _ in FIELDS.values()], crs=hs.METRIC_CRS)


def test_parts_tile_the_polygon_without_gaps_or_overlaps():
    parts = hs.make_parts(BUYER_M[0], _fields_gdf())
    assert [fid for fid, _ in parts] == ["f_A", "f_B"]
    err = hs.tiling_errors(BUYER_M[0], [g for _, g in parts])
    assert err["overlap_m2"] < 1e-6 and err["union_diff_m2"] < 1e-6
    assert abs(sum(g.area for _, g in parts) - BUYER_M[0].area) < 1e-6


def test_leftover_strip_goes_to_the_neighbour_with_the_longest_shared_boundary():
    # strip along the top of A only (A is 90 m long there, B is not touched): it must join A
    poly = shapely.union(_rect(20, 100, 220, 200), _rect(20, 80, 110, 100))
    parts = dict(hs.make_parts(poly, _fields_gdf()))
    assert abs(sum(g.area for g in parts.values()) - poly.area) < 1e-6
    assert parts["f_A"].contains(_rect(30, 85, 100, 95))            # the strip is inside part A
    assert not parts["f_B"].intersects(_rect(30, 85, 100, 95))
    # a field overlapping by less than MIN_OVERLAP_M2 does not make a part
    tiny = gpd.GeoDataFrame({"field_id": ["a", "b", "c"]}, geometry=[_rect(0, 0, 50, 50), _rect(50, 0, 100, 50),
                            _rect(99, 0, 120, 50)], crs=hs.METRIC_CRS)
    p2 = hs.make_parts(_rect(0, 0, 100, 50), tiny)
    assert [k for k, _ in p2] == ["a", "b"]


def test_polygon_with_fewer_than_two_parts_is_itself():
    (fid, g), = hs.make_parts(BUYER_M[1], _fields_gdf().iloc[[2]])
    assert fid == "f_C" and g.equals(BUYER_M[1])
    (fid, g), = hs.make_parts(BUYER_M[1], None)
    assert fid is None


def test_interior_pixels_match_crop_stage(tmp_path):
    f = _fields_gdf()
    f.to_file(tmp_path / "f.gpkg")
    gd = {"crs": f"EPSG:{hs.METRIC_CRS}", "x0": X0, "y0": Y0, "res": 10.0, "width": W, "height": H}
    pix, _ = crop_stage.field_pixels(tmp_path / "f.gpkg", gd)
    lab = hs.label_image(f.sort_values("field_id"), from_origin(X0, Y0, 10, 10), (H, W))
    assert set(np.flatnonzero(hs.interior_mask(lab).ravel()).tolist()) == crop_stage._INTERIOR
    for i, k in enumerate(sorted(f["field_id"])):
        assert set(np.flatnonzero(lab.ravel() == i + 1).tolist()) == set(pix[k].tolist())


def test_no_data_part_takes_the_area_weighted_majority():
    lab, notes = hs.resolve_labels(["no data", "harvested", "standing", "harvested"], [1.0, 2.0, 3.0, 2.0])
    assert lab == ["harvested", "harvested", "standing", "harvested"]
    assert notes[0] == hs.REVIEW_INHERITED and notes[1] == ""
    lab, notes = hs.resolve_labels(["no data", "no data"], [1.0, 1.0])
    assert lab == [None, None] and notes == [hs.REVIEW_NO_VIEW] * 2


def test_reference_day_prefers_a_clear_day_in_the_window():
    d = pd.DatetimeIndex(["2026-11-10", "2026-11-15", "2026-11-17", "2026-11-20"])
    assert hs.reference_day(d, [1.0, 0.9, 0.95, 0.5]) == (pd.Timestamp("2026-11-17"), True)
    assert hs.reference_day(d, [0.9, 0.3, 0.2, 0.5]) == (pd.Timestamp("2026-11-10"), False)


def test_close_to_cut():
    assert hs.close_to_cut(hs.CUT_SHARE * 1.3) and hs.close_to_cut(hs.CUT_SHARE * 0.7)
    assert not hs.close_to_cut(hs.CUT_SHARE * 2) and not hs.close_to_cut(np.nan)


def test_run_area_end_to_end(tmp_path):
    cfg = _write_scene(tmp_path)
    s = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out")
    res = gpd.read_file(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg")
    assert list(res.columns) == ["src_row", "predicted", "status", "area_ac", "img_date", "review", "geometry"]
    assert res.crs.to_epsg() == 4326 and (res.img_date == "2026-11-15").all()
    buyer = gpd.read_file(tmp_path / "buyer.shp")

    # polygon 0: two labels -> two single-part polygons whose union is the original
    p0 = res[res.src_row == 0].set_index("status")
    assert len(p0) == 2 and set(p0.predicted) == {hs.STANDING_CODE, hs.HARVESTED_CODE}
    assert p0.loc["harvested", "predicted"] == hs.HARVESTED_CODE
    m = p0.to_crs(hs.METRIC_CRS)
    orig = buyer.to_crs(hs.METRIC_CRS).geometry.iloc[0]
    assert shapely.symmetric_difference(shapely.union_all(m.geometry.values), orig).area < 1.0
    assert m.geometry.iloc[0].intersection(m.geometry.iloc[1]).area < 1e-3
    assert abs(p0.area_ac.sum() - orig.area / hs.ACRE) < 0.002

    # polygon 1: all parts standing -> the exact original geometry (same object values and vertex count)
    p1 = res[res.src_row == 1]
    assert len(p1) == 1 and p1.status.iloc[0] == "standing"
    assert shapely.equals_exact(p1.geometry.iloc[0], buyer.geometry.iloc[1], tolerance=0.0)
    assert shapely.get_num_coordinates(p1.geometry.iloc[0]) == shapely.get_num_coordinates(buyer.geometry.iloc[1])

    # polygon 2: the cloudy part E inherits "harvested" from F, so the polygon is not cut
    p2 = res[res.src_row == 2]
    assert len(p2) == 1 and p2.status.iloc[0] == "harvested"
    assert shapely.equals_exact(p2.geometry.iloc[0], buyer.geometry.iloc[2], tolerance=0.0)
    assert hs.REVIEW_INHERITED in p2.review.iloc[0]
    parts = pd.read_parquet(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_parts.parquet")
    e = parts[parts.field_id == "f_E"].iloc[0]
    assert e.rule_status == "no data" and e.label == "harvested"

    assert s["polygons_in"] == 3 and s["polygons_cut"] == 1 and s["polygons_out"] == 4
    assert s["delivered_unsplit_exact"] == s["delivered_unsplit"] == 2
    assert s["delivered_cut_max_union_diff_m2"] < 1.0


def test_run_without_field_layer_keeps_polygons_whole(tmp_path):
    cfg = _write_scene(tmp_path, with_fields=False)
    assert hs.field_layer(AOI, cfg) is None
    t = hs.run([AOI], cfg, "2026-11-15", workers=1, out_root=tmp_path / "out", zones=False)
    assert list(t.state) == ["done"]
    res = gpd.read_file(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg")
    assert len(res) == 3 and res.review.str.contains(hs.REVIEW_NOT_DIVIDED, regex=False).all()
    # second run skips the finished area; merge joins it
    t2 = hs.run([AOI], cfg, "2026-11-15", workers=1, out_root=tmp_path / "out")
    assert list(t2.state) == ["skipped (done)"]
    m = hs.merge(tmp_path / "out")
    assert m["polygons"] == 3 and (tmp_path / "out" / "harvest_status_all.shp").exists()


def test_grid_mismatch_fails(tmp_path):
    cfg = _write_scene(tmp_path)
    files = hs.image_dates(AOI, cfg["images"])
    with rasterio.open(files[0][1]) as src:
        prof, data, desc = src.profile, src.read(), src.descriptions
    prof.update(transform=from_origin(X0 + 10, Y0, 10, 10))
    with rasterio.open(files[-1][1], "w", **prof) as dst:
        dst.write(data)
        for i, n in enumerate(desc):
            dst.set_band_description(i + 1, n)
    with pytest.raises(ValueError, match="grid"):
        hs.read_series(files)


# ------------------------------------------------------------------ image zones, lone tiny polygon, field layer name
AREA_NAME = "b2_aoi9"           # a made-up area name in the polygon-to-area table (the reviewed layers use it)
ZONE_POLY = _rect(20, 20, 220, 102)            # 200 m x 82 m = 4.05 acres, one field covering it all
UNIFORM_POLY = _rect(250, 20, 370, 120)        # 2.97 acres, all standing
TINY_POLY = _rect(300, 300, 320, 310)          # two pixels, harvested


def _write_images(folder, paint, cloud=None):
    """Synthetic per-date images: NDVI painted by (geometry, curve) pairs, everything else 0.5; ``cloud`` = a
    geometry that is never clear."""
    from rasterio.features import rasterize

    tr = from_origin(X0, Y0, 10, 10)
    lab = rasterize(((g, i + 1) for i, (g, _) in enumerate(paint)), out_shape=(H, W), transform=tr, fill=0)
    cl = (rasterize([(cloud, 1)], out_shape=(H, W), transform=tr, fill=0).astype(bool) if cloud is not None
          else np.zeros((H, W), bool))
    folder.mkdir(parents=True, exist_ok=True)
    for t, d in enumerate(DATES):
        nd = np.full((H, W), 0.5)
        for i, (_, c) in enumerate(paint):
            nd[lab == i + 1] = c[t]
        b4 = np.full((H, W), 1000.0)
        b8 = b4 * (1 + nd) / (1 - nd)
        data = np.stack([b4 * 0.3, b4, b4, b4, b8, b4, b4, b4 * 0, b4 * 0 + 4, np.where(cl, 0, 100)]).astype("uint16")
        with rasterio.open(folder / f"aoi{AOI}_{d:%Y-%m}_S2_{d:%Y-%m-%d}.tif", "w", driver="GTiff", width=W, height=H,
                           count=10, dtype="uint16", crs=f"EPSG:{hs.METRIC_CRS}", transform=tr, nodata=0) as dst:
            dst.write(data)
            for i, n in enumerate(("B2", "B3", "B4", "B5", "B8", "B11", "B12", "QA60", "SCL", "clear")):
                dst.set_band_description(i + 1, n)


def _write_zone_scene(tmp_path, left_cut: bool = True) -> dict:
    """One 4-acre single-field polygon (left half cut when ``left_cut``), one uniform polygon, one lone 2-pixel
    polygon; the field layer sits under the area's NAME, as the reviewed layers do."""
    geoms = [ZONE_POLY, UNIFORM_POLY, TINY_POLY]
    gpd.GeoDataFrame({"predicted": [7] * 3}, geometry=geoms, crs=hs.METRIC_CRS).to_crs(4326).to_file(
        tmp_path / "buyer.shp")
    pd.DataFrame({"aoi_id": [AREA_NAME] * 3, "internal": [AOI] * 3}).to_parquet(tmp_path / "polygon_aoi.parquet")
    root = tmp_path / "qc"
    (root / "second_set" / AREA_NAME).mkdir(parents=True)
    gpd.GeoDataFrame({"field_id": ["z1", "u1"], "major_class": "rice"}, geometry=[ZONE_POLY, UNIFORM_POLY],
                     crs=hs.METRIC_CRS).to_file(root / "second_set" / AREA_NAME / f"{AREA_NAME}_fields_qc.gpkg")
    paint = [(_rect(20, 20, 120, 102), _curve(left_cut)), (_rect(120, 20, 220, 102), _curve(False)),
             (UNIFORM_POLY, _curve(False)), (TINY_POLY, _curve(True))]
    _write_images(tmp_path / "images" / f"aoi{AOI}", paint)
    return {"buyer_polygons": str(tmp_path / "buyer.shp"), "polygon_aoi": str(tmp_path / "polygon_aoi.parquet"),
            "images": str(tmp_path / "images"), "fields_root": str(root)}


def test_field_layer_is_found_by_area_name(tmp_path):
    cfg = _write_zone_scene(tmp_path)
    assert hs.aoi_name(AOI, cfg) == AREA_NAME
    f = hs.field_layer(AOI, cfg)
    assert sorted(f["field_id"]) == ["u1", "z1"] and f.crs.to_epsg() == hs.METRIC_CRS
    assert hs.field_layer(AOI + 1, cfg) is None


def test_zone_map_absorbs_a_small_island_and_merges_no_data():
    prov = np.ones((20, 20), dtype="int8")
    prov[5:6, 5:10] = 2                                   # a 5-pixel island of the other label
    prov[15, 15] = 0                                      # one no-data pixel
    prov[0, :] = -1                                       # outside the part
    z = hs.zone_map(prov)
    assert set(np.unique(z)) == {0, 1}
    prov[10:20, 0:10] = 2                                 # a real block of 100 pixels
    z = hs.zone_map(prov)
    assert set(np.unique(z)) == {0, 1, 2} and (z == 2).sum() == 100


def test_zone_map_gives_a_detached_small_zone_to_the_nearest_zone():
    prov = np.full((12, 12), -1, dtype="int8")
    prov[0:10, 0:5] = 1
    prov[0:10, 5:10] = 2
    prov[11, 11] = 2                                      # a detached pixel (multi-part field), touches nothing
    z = hs.zone_map(prov)
    assert z[11, 11] == z[9, 9] and len(np.unique(z[z > 0])) == 2


def test_half_cut_part_gives_two_zones_and_two_polygons(tmp_path):
    cfg = _write_zone_scene(tmp_path)
    s = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out")
    assert s["zones"]["parts_divided"] == 1 and s["zones"]["zones_made"] == 2
    d = tmp_path / "out" / f"aoi{AOI}"
    res = gpd.read_file(d / f"aoi{AOI}_harvest_status.gpkg")
    buyer = gpd.read_file(tmp_path / "buyer.shp")
    z = res[res.src_row == 0]
    assert sorted(z.status) == ["harvested", "standing"]
    m = z.to_crs(hs.METRIC_CRS)
    assert shapely.symmetric_difference(shapely.union_all(m.geometry.values), ZONE_POLY).area < 1.0
    cut = m.set_index("status").geometry
    assert cut["harvested"].centroid.x < cut["standing"].centroid.x          # the left half is the cut one
    assert abs(cut["harvested"].area - ZONE_POLY.area / 2) < 0.05 * ZONE_POLY.area
    # the uniform polygon is examined but not divided, and keeps its exact geometry
    u = res[res.src_row == 1]
    assert len(u) == 1 and u.status.iloc[0] == "standing"
    assert shapely.equals_exact(u.geometry.iloc[0], buyer.geometry.iloc[1], tolerance=0.0)
    # the lone 2-pixel polygon is judged on its own pixels
    t = res[res.src_row == 2].iloc[0]
    assert t.status == "harvested" and hs.REVIEW_FEW_PIXELS in t.review
    parts = pd.read_parquet(d / f"aoi{AOI}_parts.parquet")
    zp = parts[parts.from_zone]
    assert list(zp.zone) == [1, 2] and set(zp.field_id) == {"z1"}
    rv = gpd.read_file(d / f"aoi{AOI}_parts.gpkg")
    assert len(rv) == len(parts) and {"zone", "label", "drop_share"} <= set(rv.columns)
    assert any(c.startswith("n_") for c in rv.columns)


def test_no_zones_reproduces_the_undivided_output(tmp_path, monkeypatch):
    cfg = _write_zone_scene(tmp_path)
    hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "a", zones=False)
    monkeypatch.setattr(hs, "ZONE_MIN_PART_ACRES", 1e9)       # zones on, but no part is large enough
    hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "b", zones=True)
    ra = gpd.read_file(tmp_path / "a" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg")
    rb = gpd.read_file(tmp_path / "b" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg")
    pd.testing.assert_frame_equal(ra.drop(columns="geometry"), rb.drop(columns="geometry"))
    assert all(shapely.equals_exact(a, b, tolerance=0.0) for a, b in zip(ra.geometry, rb.geometry))
    buyer = gpd.read_file(tmp_path / "buyer.shp")
    assert len(ra) == 3                                        # nothing is cut without zones
    assert all(shapely.equals_exact(a, b, tolerance=0.0) for a, b in zip(ra.geometry, buyer.geometry))
    pa = pd.read_parquet(tmp_path / "a" / f"aoi{AOI}" / f"aoi{AOI}_parts.parquet")
    assert not pa.from_zone.any() and (pa.zone == 0).all()


def test_uniform_large_part_keeps_its_geometry_with_zones_on(tmp_path):
    cfg = _write_zone_scene(tmp_path, left_cut=False)
    s = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out")
    assert s["zones"]["parts_examined"] == 2 and s["zones"]["parts_divided"] == 0
    res = gpd.read_file(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg")
    buyer = gpd.read_file(tmp_path / "buyer.shp")
    assert len(res) == 3
    assert all(shapely.equals_exact(a, b, tolerance=0.0) for a, b in zip(res.geometry, buyer.geometry))


# ------------------------------------------------------------------ robustness, field-layer search, reference day
def test_field_layer_is_found_in_a_deeper_folder_and_duplicates_fail(tmp_path):
    cfg = _write_zone_scene(tmp_path)
    root = tmp_path / "qc"
    deep = root / "a_run_name" / "first_set" / AREA_NAME
    deep.mkdir(parents=True)
    src = root / "second_set" / AREA_NAME / f"{AREA_NAME}_fields_qc.gpkg"
    src.rename(deep / src.name)                            # only the deeper copy exists now
    assert sorted(hs.field_layer(AOI, cfg)["field_id"]) == ["u1", "z1"]
    other = root / "elsewhere" / AREA_NAME
    other.mkdir(parents=True)
    (other / src.name).write_bytes((deep / src.name).read_bytes())
    with pytest.raises(RuntimeError, match="more than one"):
        hs.field_layer(AOI, cfg)


def test_reference_day_fallback_takes_the_latest_clear_date_and_the_latest_tie():
    d = pd.DatetimeIndex(["2026-11-02", "2026-11-10", "2026-11-12", "2026-11-20"])
    assert hs.reference_day(d, [1.0, 0.9, 0.85, 0.1]) == (pd.Timestamp("2026-11-12"), False)
    assert hs.reference_day(d, [0.5, 0.6, 0.6, 0.2]) == (pd.Timestamp("2026-11-12"), False)


def test_clear_share_is_measured_inside_the_polygons(tmp_path):
    cfg = _write_zone_scene(tmp_path)
    _write_images(tmp_path / "images2" / f"aoi{AOI}", [(ZONE_POLY, _curve(False))], cloud=_rect(0, 150, 600, 400))
    files = hs.image_dates(AOI, tmp_path / "images2")
    from rasterio.features import rasterize

    inside = np.flatnonzero(rasterize([(ZONE_POLY, 1)], out_shape=(H, W), transform=from_origin(X0, Y0, 10, 10),
                                      fill=0).ravel())
    whole = hs.read_series(files)[4]
    mine = hs.read_series(files, inside)[4]
    assert (whole < hs.REF_MIN_CLEAR).all() and (mine == 1.0).all()


def test_a_polygon_whose_parts_fail_is_written_whole(tmp_path, monkeypatch):
    from shapely.errors import GEOSException

    cfg = _write_zone_scene(tmp_path)
    real = hs.make_parts

    def broken(poly, fields, sindex=None, snap=False):
        if abs(poly.area - ZONE_POLY.area) < 1.0:
            raise GEOSException("TopologyException: side location conflict (test)")
        return real(poly, fields, sindex, snap)

    monkeypatch.setattr(hs, "make_parts", broken)
    s = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out")
    assert s["geometry"]["parts_retry"] == 1 and s["geometry"]["parts_fallback"] == 1
    res = gpd.read_file(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg")
    buyer = gpd.read_file(tmp_path / "buyer.shp")
    z = res[res.src_row == 0]
    assert len(z) == 1 and hs.REVIEW_GEOMETRY in z.review.iloc[0]       # not zoned either
    assert shapely.equals_exact(z.geometry.iloc[0], buyer.geometry.iloc[0], tolerance=0.0)

    def flaky(poly, fields, sindex=None, snap=False):              # fails once, works on the snapped copy
        if not snap and abs(poly.area - ZONE_POLY.area) < 1.0:
            raise GEOSException("TopologyException (test)")
        return real(poly, fields, sindex, snap)

    monkeypatch.setattr(hs, "make_parts", flaky)
    s = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out2")
    assert s["geometry"]["parts_retry"] == 1 and s["geometry"]["parts_fallback"] == 0
    assert s["polygons_cut"] == 1                                    # zones still cut it


def test_a_crumb_joins_its_neighbour_so_no_area_is_lost():
    poly = _rect(0, 0, 20, 10)
    parts = [{"label": "standing", "review": "", "geometry": _rect(0, 0, 10, 10)},
             {"label": "harvested", "review": "", "geometry": shapely.difference(_rect(10, 0, 20, 10),
                                                                                  _rect(19.9, 0, 20, 5))},
             {"label": "standing", "review": "", "geometry": _rect(19.9, 0, 20, 5)}]      # 0.5 m2 standing sliver
    rows, chk = hs.polygon_output(0, None, poly, parts)
    assert len(rows) == 2 and chk["crumbs_m2"] == 0.0
    m = gpd.GeoSeries([r["geometry"] for r in rows], crs=4326).to_crs(hs.METRIC_CRS)
    assert shapely.symmetric_difference(shapely.union_all(m.values), poly).area < 1e-3


# ------------------------------------------------------------------ earlier crop in the series: trimmed curve
DATES_MARCH = pd.date_range(end="2026-11-15", periods=26, freq="10D")      # from 9 March


def _two_crops(cut: bool) -> np.ndarray:
    """Green dry-season crop in March (0.85, higher than the rice), bare April-July, rice canopy 0.75 from
    September; ``cut``: the last three views fall to 0.3."""
    d = (DATES_MARCH - DATES_MARCH[0]).days.to_numpy()
    v = np.where(d < 50, 0.85 - 0.7 * d / 50, 0.15)
    rise = (DATES_MARCH - pd.Timestamp("2026-08-01")).days.to_numpy()
    v = np.where(rise > 0, np.clip(0.15 + 0.6 * rise / 31, 0.15, 0.75), v)
    if cut:
        v[-3:] = 0.3
    return v


def test_trimmed_curve_rule_on_its_own():
    days = (DATES_MARCH - hs.DAY0).days.to_numpy().astype(float)
    dates = [str(x.date()) for x in DATES_MARCH]
    for cut, want in ((True, "harvested"), (False, "standing")):
        v = _two_crops(cut)
        assert crop_stage.field_status(days, v)["status"] == "no data"      # the untrimmed rule gives up
        assert hs.first_view_peak(v)
        r, td = hs.trimmed_status(days, v, dates)
        assert r["status"] == want and "2026-04-01" <= td < hs.MAP_DATE
    assert not hs.first_view_peak(_curve(True))                             # an ordinary curve is not trimmed


def test_earlier_crop_parts_are_labelled_from_the_bare_field(tmp_path, monkeypatch):
    cfg = _write_zone_scene(tmp_path)
    monkeypatch.setitem(globals(), "DATES", DATES_MARCH)
    _write_images(tmp_path / "images_b" / f"aoi{AOI}", [(ZONE_POLY, _two_crops(True)),
                                                       (UNIFORM_POLY, _two_crops(False)),
                                                       (TINY_POLY, _curve(True))])
    cfg["images"] = str(tmp_path / "images_b")
    s = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out", zones=False)
    assert s["trimmed"]["parts"] == 2
    res = gpd.read_file(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg").set_index("src_row")
    assert res.loc[0, "status"] == "harvested" and res.loc[1, "status"] == "standing"
    assert hs.REVIEW_TRIMMED in res.loc[0, "review"] and hs.REVIEW_TRIMMED in res.loc[1, "review"]
    parts = pd.read_parquet(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_parts.parquet").set_index("src_row")
    assert parts.loc[0, "trimmed"] and parts.loc[0, "trim_date"] < hs.MAP_DATE
    assert not parts.loc[2, "trimmed"]                                       # its peak is not the first view
    rv = gpd.read_file(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_parts.gpkg")
    assert {"trimmed", "trim_date"} <= set(rv.columns)


# ------------------------------------------------------------------ project mask, earlier cut, cut level
def test_project_mask_removes_a_hazy_canopy_and_keeps_dark_water():
    shape = (1, 4)
    b4 = np.array([[300.0, 300.0, 400.0, 300.0]])
    b8 = np.array([[3000.0, 3000.0, 300.0, 0.0]])          # canopy, hazy canopy, dark wet soil, water (B8 = 0)
    bands = {"B2": np.array([[300.0, 1200.0, 300.0, 200.0]]), "B3": np.full(shape, 400.0), "B4": b4, "B8": b8,
             "QA60": np.zeros(shape), "clear": np.array([[90.0, 90.0, 10.0, 90.0]])}
    data, ndvi, ok = hs.project_clear(bands)
    assert ok.tolist() == [[True, False, True, True]]       # haze removed; dark kept despite a low cloud score
    assert ndvi[0, 3] == -1.0 and data.all()


def test_cut_level_matches_the_rule_and_earlier_cut_needs_two_low_views():
    days = (DATES_MARCH - hs.DAY0).days.to_numpy().astype(float)
    dates = [str(x.date()) for x in DATES_MARCH]
    v = np.r_[np.full(10, 0.2), np.linspace(0.3, 0.8, 6), np.full(10, 0.8)]
    lv = hs.cut_level(days, v)
    assert np.isclose(lv["drop_share"], crop_stage.field_status(days, v)["drop_share"])
    after = np.array(dates) > hs.MAP_DATE
    w = v.copy()
    w[np.flatnonzero(after)[1:3]] = 0.3                       # two consecutive bare views after the map date
    assert hs.earlier_cut(w, dates, lv["cut"]) == (dates[np.flatnonzero(after)[1]], "bare")
    w1 = v.copy()
    w1[np.flatnonzero(after)[1]] = 0.3                        # one low view only: haze, not a cut
    assert hs.earlier_cut(w1, dates, lv["cut"]) == (None, None)
    young = v.copy()                                          # still growing after the map date, never cut
    young[: np.flatnonzero(after)[0] + 2] = np.linspace(0.2, 0.5, np.flatnonzero(after)[0] + 2)
    assert hs.earlier_cut(young, dates, lv["cut"])[0] is not None                  # without the canopy guard: fires
    assert hs.earlier_cut(young, dates, lv["cut"], canopy=lv["canopy"]) == (None, None)    # the guard: no cut


def test_a_dry_season_peak_on_the_second_or_third_view_is_trimmed():
    days = (DATES_MARCH - hs.DAY0).days.to_numpy().astype(float)
    dates = [str(x.date()) for x in DATES_MARCH]
    for k in (1, 2):
        v = _two_crops(True)
        v[: k + 1] = 0.80
        v[k] = 0.86                                           # the March peak on the 2nd / 3rd view
        assert hs.earlier_peak(v, dates) and not hs.first_view_peak(v)
        assert hs.trimmed_status(days, v, dates)[0]["status"] == "harvested"
    assert not hs.earlier_peak(_two_crops(True)[::-1].copy() * 0 + np.linspace(0.2, 0.8, 26), dates)


def test_a_young_crop_still_rising_in_october_is_not_relabelled(tmp_path, monkeypatch):
    cfg = _write_zone_scene(tmp_path)
    monkeypatch.setitem(globals(), "DATES", DATES_MARCH)
    a = int(np.flatnonzero(DATES_MARCH > pd.Timestamp(hs.MAP_DATE))[0])     # first view after the map date
    n = len(DATES_MARCH)
    young = np.full(n, 0.2)                      # bare until October, then rising: 0.40, 0.45, 0.7, 0.8 ...
    young[a:] = np.r_[0.40, 0.45, 0.7, np.full(n - a - 3, 0.8)]
    regrown = np.full(n, 0.2)                    # canopy 0.8 in Aug-Sep, bare twice in October, green again
    regrown[14:a] = 0.8
    regrown[a:] = np.r_[0.25, 0.25, 0.6, np.full(n - a - 3, 0.8)]
    _write_images(tmp_path / "images_c" / f"aoi{AOI}", [(ZONE_POLY, young), (UNIFORM_POLY, regrown),
                                                       (TINY_POLY, young)])
    cfg["images"] = str(tmp_path / "images_c")
    s = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out", zones=False)
    res = gpd.read_file(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg").set_index("src_row")
    assert res.loc[0, "status"] == "standing"                                # young crop: not an earlier cut
    assert res.loc[1, "status"] == "harvested" and hs.REVIEW_EARLIER_CUT in res.loc[1, "review"]
    assert s["earlier_cut"]["parts"] == 1
    s2 = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out2", zones=False, earlier=False)
    assert s2["earlier_cut"]["parts"] == 0


def test_a_dip_that_does_not_go_bare_is_not_a_cut(tmp_path, monkeypatch):
    days = (DATES_MARCH - hs.DAY0).days.to_numpy().astype(float)
    dates = [str(x.date()) for x in DATES_MARCH]
    a = int(np.flatnonzero(DATES_MARCH > pd.Timestamp(hs.MAP_DATE))[0])
    n = len(DATES_MARCH)
    curve = np.full(n, 0.2)
    curve[14:a] = 0.8
    curve[a:] = np.r_[0.6, 0.6, 0.8, np.full(n - a - 3, 0.8)]         # below the cut level, above half-way
    lv = hs.cut_level(days, curve)
    half = lv["empty"] + (lv["canopy"] - lv["empty"]) / 2
    assert lv["cut"] > 0.6 > half
    assert hs.earlier_cut(curve, dates, lv["cut"], canopy=lv["canopy"], bare=half) == (dates[a], "dip")
    cfg = _write_zone_scene(tmp_path)
    monkeypatch.setitem(globals(), "DATES", DATES_MARCH)
    bare = curve.copy()
    bare[a:a + 2] = 0.25
    _write_images(tmp_path / "images_d" / f"aoi{AOI}", [(ZONE_POLY, curve), (UNIFORM_POLY, bare), (TINY_POLY, curve)])
    cfg["images"] = str(tmp_path / "images_d")
    s = hs.run_area(AOI, cfg, "2026-11-15", out_root=tmp_path / "out", zones=False)
    res = gpd.read_file(tmp_path / "out" / f"aoi{AOI}" / f"aoi{AOI}_harvest_status.gpkg").set_index("src_row")
    assert res.loc[0, "status"] == "standing" and hs.REVIEW_DIP in res.loc[0, "review"]
    assert res.loc[1, "status"] == "harvested" and hs.REVIEW_EARLIER_CUT in res.loc[1, "review"]
    assert s["earlier_cut"]["parts"] == 1 and s["earlier_cut"]["dip_parts"] == 2      # the tiny polygon dips too


def test_a_reference_day_from_the_config_is_used_and_later_images_are_read(tmp_path):
    cfg = _write_zone_scene(tmp_path)
    last = DATES[-1]
    later = last + pd.Timedelta(days=12)                                  # after the default window's end
    src = next((tmp_path / "images" / f"aoi{AOI}").glob(f"*_S2_{last:%Y-%m-%d}.tif"))
    (src.parent / f"aoi{AOI}_{later:%Y-%m}_S2_{later:%Y-%m-%d}.tif").write_bytes(src.read_bytes())
    cfg["ref_days"] = {str(AOI): f"{later:%Y-%m-%d}"}
    s = hs.run_area(AOI, cfg, None, out_root=tmp_path / "out")
    assert s["img_date"] == f"{later:%Y-%m-%d}" and not s["img_date_in_window"]
