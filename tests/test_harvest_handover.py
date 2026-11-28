"""harvest_handover: GeoPackage column rename keeps geometry bytes, acres table, README, upload with a fake bucket."""
import sqlite3
from pathlib import Path

import pandas as pd

from sar_pipeline.analysis import harvest_handover as hh


def _make_gpkg(path: Path, rows):
    """A minimal GeoPackage-like table with the same definition the real layer has (no GIS library needed)."""
    con = sqlite3.connect(path)
    con.execute(f'CREATE TABLE "{hh.TABLE}" ( "fid" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, "geom" POLYGON, '
                '"aoi" INTEGER, "src_row" INTEGER, "predicted" MEDIUMINT, "status" TEXT, "area_ac" REAL, '
                '"img_date" TEXT, "review" TEXT)')
    con.executemany(f'INSERT INTO "{hh.TABLE}"(geom,aoi,src_row,predicted,status,area_ac,img_date,review) '
                    "VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def test_natural_key_orders_numbers():
    names = ["aoi10", "b2_aoi233", "aoi2", "aoi1", "b3_aoi5"]
    assert sorted(names, key=hh.natural_key) == ["aoi1", "aoi2", "aoi10", "b2_aoi233", "b3_aoi5"]


def test_rename_keeps_geometry_bytes_and_proves_it(tmp_path):
    src, dst = tmp_path / "a.gpkg", tmp_path / "out" / "b.gpkg"
    _make_gpkg(src, [(b"\x00\x01\x02", 7, 1, 175, "standing", 1.5, "2026-11-20", None),
                     (b"\xff\xfe", 9, 2, 82, "harvested", 2.5, "2026-11-14", "x" * 130)])
    hh.rename_area_column(src, dst, {7: "aoi7", 9: "b2_aoi9"})
    con = sqlite3.connect(dst)
    cols = [r[1] for r in con.execute(f'pragma table_info("{hh.TABLE}")')]
    got = con.execute(f'select aoi_id, geom, review from "{hh.TABLE}" order by fid').fetchall()
    con.close()
    assert cols[2] == "aoi_id" and "aoi" not in cols
    assert [g[0] for g in got] == ["aoi7", "b2_aoi9"] and got[0][1] == b"\x00\x01\x02" and len(got[1][2]) == 130
    proof = hh.geometry_identity(src, dst)
    assert proof["identical"] and proof["geometry_blob_differs"] == 0


def test_rename_never_overwrites(tmp_path):
    src, dst = tmp_path / "a.gpkg", tmp_path / "b.gpkg"
    _make_gpkg(src, [(b"1", 1, 1, 175, "standing", 1.0, "d", None)])
    dst.write_bytes(b"x")
    try:
        hh.rename_area_column(src, dst, {1: "aoi1"})
    except FileExistsError:
        return
    raise AssertionError("existing file was overwritten")


def test_acres_table_names_sorts_and_totals(tmp_path):
    p = tmp_path / "acres.csv"
    pd.DataFrame({"aoi": [10, 2], "img_date": ["2026-11-20", "2026-11-14"], "polygons_in": [3, 2], "polygons_cut": [1, 0],
                  "polygons_out": [4, 2], "acres_in": [5.0, 2.0], "acres_standing": [1.0, 0.5],
                  "acres_harvested": [4.0, 1.5]}).to_csv(p, index=False)
    t = hh.acres_table(p, {10: "aoi10", 2: "aoi2"})
    assert list(t["aoi_id"]) == ["aoi2", "aoi10", "TOTAL"]
    assert t.iloc[-1]["acres_standing"] == 1.5 and t.iloc[-1]["polygons_out"] == 6


def test_readme_numbers_and_shape():
    t = hh.readme_text(226, 200945, 22539.163, 77197.032)
    assert t.isascii() and len(t.splitlines()) <= 12 and "{" not in t
    assert "22,539.163 ac (22.6 %)" in t and "77,197.032 ac (77.4 %)" in t and "(226 areas, 200,945 polygons" in t


class _Blob:
    def __init__(self, bucket, name):
        self.b, self.name = bucket, name

    def upload_from_filename(self, f):
        self.b.store[self.name] = Path(f).stat().st_size


class _Item:
    def __init__(self, name, size):
        self.name, self.size = name, size


class FakeBucket:
    def __init__(self, store=None):
        self.store = dict(store or {})
        self.deleted = []

    def list_blobs(self, prefix):
        return [_Item(n, s) for n, s in self.store.items() if n.startswith(prefix)]

    def blob(self, name):
        return _Blob(self, name)


def _package(tmp_path, monkeypatch):
    monkeypatch.setattr(hh, "STATUS_DIR", tmp_path)
    f = tmp_path / "pkg"
    (f / "output").mkdir(parents=True)
    (f / "output" / "a.csv").write_text("abc")
    (f / "README.txt").write_text("r")
    img = tmp_path / "img.tif"
    img.write_bytes(b"12345")
    pd.DataFrame({"aoi_id": ["aoi1", "aoi1"], "date": ["2026-11-01", "2026-11-02"], "send": [True, False],
                  "local_path": [str(img), str(img)], "name_in_package": ["s2/aoi1/aoi1_S2_2026-11-01.tif"] * 2,
                  "bytes": [5, 5]}).to_csv(f / "s2_index.csv", index=False)
    return "pkg"


def test_upload_dry_run_touches_nothing(tmp_path, monkeypatch):
    name = _package(tmp_path, monkeypatch)
    r = hh.upload(name, "dest", dry_run=True, bucket=None)
    assert r == {"dry_run": True, "files": 4, "gb": 0.0}


def test_upload_sends_verifies_skips_same_size_and_never_deletes(tmp_path, monkeypatch):
    name = _package(tmp_path, monkeypatch)
    b = FakeBucket({"base/dest/output/a.csv": 3, "base/dest/other_old_file": 9})
    r = hh.upload(name, "dest", bucket=b, base="base", threads=2)
    assert r["files"] == 4 and r["uploaded_now"] == 3 and r["skipped_same_size"] == 1 and r["n_bad"] == 0
    assert "base/dest/other_old_file" in b.store and "base/dest/s2/aoi1/aoi1_S2_2026-11-01.tif" in b.store
    assert hh.upload(name, "dest", bucket=b, base="base")["uploaded_now"] == 0


def test_envelope_from_geopackage_header():
    import struct

    blob = b"GP" + bytes([0, 0b00000011]) + struct.pack("<i", 4326) + struct.pack("<4d", 1.0, 2.0, 3.0, 4.0) + b"wkb"
    assert hh._envelope(blob) == (1.0, 2.0, 3.0, 4.0)
    assert hh._envelope(b"GP" + bytes([0, 1]) + b"\0" * 4 + b"wkb") is None
