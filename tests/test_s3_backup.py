"""The S3 backup steps without S3: the listing is faked, the delete rules are checked on a temporary folder."""
import pandas as pd

from sar_pipeline import s3_backup as sb


def _tree(root):
    for rel, text in {"data/a/big.tif": "x" * 100, "data/a/keep.csv": "k", "data/b/changed.tif": "yy",
                      "data/b/missing_on_s3.tif": "zzz"}.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    (root / "sar-rice-mapper" / "logs").mkdir(parents=True)


def test_verify_marks_only_same_size_files_and_clear_deletes_only_those(tmp_path, monkeypatch):
    _tree(tmp_path)
    dest = "s3://bucket/proj/backup_x"
    monkeypatch.setattr(sb, "s3_files", lambda d: {"data/a/big.tif": 100, "data/a/keep.csv": 1,
                                                   "data/b/changed.tif": 2})
    rep = sb.verify(dest, dirs=("data",), root=tmp_path)
    assert (rep["files"], rep["ok"], rep["not_ok"]) == (4, 3, 1)
    assert rep["examples"] == ["data/b/missing_on_s3.tif"]
    (tmp_path / "data/b/changed.tif").write_text("changed after the check")
    dry = sb.clear(dest, keep=["data/a/keep.csv"], root=tmp_path, dry_run=True)
    assert dry["deleted"] == 1 and (tmp_path / "data/a/big.tif").exists()
    out = sb.clear(dest, keep=["data/a/keep.csv"], root=tmp_path)
    assert (out["deleted"], out["kept_by_request"], out["skipped_changed_or_missing"], out["not_verified_left"]) == (1, 1, 1, 1)
    assert not (tmp_path / "data/a/big.tif").exists()
    assert (tmp_path / "data/a/keep.csv").exists()
    assert (tmp_path / "data/b/changed.tif").exists() and (tmp_path / "data/b/missing_on_s3.tif").exists()
    assert pd.read_csv(sb.manifest_path(dest, tmp_path))["ok"].sum() == 3


def test_links_are_not_listed(tmp_path):
    _tree(tmp_path)
    (tmp_path / "data/a/link.tif").symlink_to(tmp_path / "data/a/big.tif")
    assert "data/a/link.tif" not in sb.local_files(("data",), tmp_path)
