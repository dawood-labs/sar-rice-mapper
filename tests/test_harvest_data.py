"""harvest_data: name parsing, fetch window, restore rules, best date, clear share (no network)."""
import numpy as np
import rasterio
from rasterio.transform import from_origin

from sar_pipeline.analysis import harvest_data as hd


def test_parse_name_and_local_files(tmp_path):
    d = tmp_path / "aoi7"
    d.mkdir()
    for n in ("aoi7_2026-05_S2_2026-05-30.tif", "aoi7_2026-06_S2_2026-06-02.tif", "aoi7_2026-11_S2_2026-11-24.tif", "x.tif"):
        (d / n).write_bytes(b"0")
    assert hd.parse_name("aoi7_2026-06_S2_2026-06-02.tif") == (7, "2026-06-02")
    assert hd.parse_name("x.tif") is None
    assert list(hd.local_files(7, s2_dir=tmp_path)) == ["2026-06-02"]


def test_fetch_window():
    assert hd.fetch_window([]) == ("2026-06-01", hd.END_EXCLUSIVE)
    assert hd.fetch_window(["2026-09-28"]) == ("2026-09-29", hd.END_EXCLUSIVE)
    assert hd.fetch_window(["2026-11-23"]) is None


class _Blob:
    def __init__(self, store):
        self.store, self.name = store, None

    def download_to_filename(self, f):
        open(f, "wb").write(b"x" * 3)


class _Bucket:
    def blob(self, name):
        return _Blob(None)


def test_restore_skips_existing_and_old_dates(tmp_path):
    (tmp_path / "aoi7").mkdir()
    keep = tmp_path / "aoi7" / "aoi7_2026-06_S2_2026-06-02.tif"
    keep.write_bytes(b"abcdef")                              # same date, other size: kept, reported
    rows = [("2026-05-30", 3, "b/aoi7/aoi7_2026-05_S2_2026-05-30.tif"),
            ("2026-06-02", 3, "b/aoi7/aoi7_2026-06_S2_2026-06-02.tif"),
            ("2026-06-05", 3, "b/aoi7/aoi7_2026-06_S2_2026-06-05.tif")]
    got, n, odd = hd.restore_s2(7, rows, _Bucket(), threads=2, s2_dir=tmp_path)
    assert got == ["2026-06-05"] and n == 3 and odd == ["2026-06-02"]
    assert keep.read_bytes() == b"abcdef"
    assert (tmp_path / "aoi7" / "aoi7_2026-06_S2_2026-06-05.tif").read_bytes() == b"xxx"


def test_best_date():
    assert hd.best_date({"2026-11-16": 0.9, "2026-11-20": 0.85, "2026-11-22": 0.5}) == ("2026-11-20", 0.85)
    assert hd.best_date({"2026-11-03": 0.7, "2026-11-18": 0.6}) == ("2026-11-03", 0.7)
    assert hd.best_date({}) == ("", None)


def test_clear_share(tmp_path):
    p = tmp_path / "f.tif"
    b8 = np.array([[0, 5], [5, 5]], dtype="uint16")
    cl = np.array([[100, 100], [59, 60]], dtype="uint16")
    with rasterio.open(p, "w", driver="GTiff", width=2, height=2, count=2, dtype="uint16", crs="EPSG:32646",
                       transform=from_origin(0, 0, 10, 10)) as ds:
        ds.write(b8, 1)
        ds.write(cl, 2)
        ds.descriptions = ("B8", "clear")
    assert abs(hd.clear_share(p) - 2 / 3) < 1e-9


def test_qc_layer_for_finds_by_aoi_id_in_any_set_folder():
    names = ["first_set/aoi1/aoi1_fields_qc.gpkg", "first_set/aoi11/aoi11_fields_qc.gpkg",
             "second_set/b2_aoi233/b2_aoi233_fields_qc.gpkg", "third_set/x/b2_aoi5/b2_aoi5_fields_qc.gpkg"]
    assert hd.qc_layer_for("aoi1", names) == names[0]
    assert hd.qc_layer_for("b2_aoi233", names) == names[2]
    assert hd.qc_layer_for("b2_aoi5", names) == names[3]
    assert hd.qc_layer_for("aoi2", names) is None


def test_minimum_paths_use_the_config_outline_name(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "aoi9_monsoon2026.yaml").write_text("aoi: {key: aoi9, path: data/aoi/outline_x.gpkg}\n")
    assert hd.minimum_paths(9, tmp_path) == ["processed/aoi9/monsoon2026/grid/grid_def.json", "data/aoi/outline_x.gpkg"]


def test_restore_only_never_touches_earth_engine_or_state(monkeypatch, tmp_path):
    seen = {}

    def fake_restore(aoi, rows, bucket, threads, start, end):
        seen["window"] = (start, end)
        return ["2026-03-05"], 7, []

    monkeypatch.setattr(hd, "bucket_info", lambda: (None, "b", "k"))
    monkeypatch.setattr(hd, "restore_s2", fake_restore)
    monkeypatch.setattr(hd, "LOG_DIR", tmp_path)
    monkeypatch.setattr(hd, "STATUS", tmp_path / "status")
    monkeypatch.setattr(hd, "missing_dates", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Earth Engine")))
    r = hd.process_aoi_restore_only(5, [], 2, "2026-03-01", "2026-06-01")
    assert r["restored"] == ["2026-03-05"] and r["error"] == "" and seen["window"] == ("2026-03-01", "2026-06-01")
    assert not hd.state_path(5).exists()          # the state file is never written by this path
