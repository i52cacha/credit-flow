"""Tests unitarios y de integración sintética para scripts/convert_csv_to_parquet.py."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from scripts import convert_csv_to_parquet as c2p


def test_optimize_schema_downcasts_64bit_numeric_types() -> None:
    schema = pl.Schema(
        {
            "SK_ID_CURR": pl.Int64,
            "AMT_CREDIT": pl.Float64,
            "FLAG_MOBIL": pl.Int32,
            "CODE_GENDER": pl.String,
            "IS_ACTIVE": pl.Boolean,
        }
    )
    overrides = c2p.optimize_schema(schema)
    assert overrides == {
        "SK_ID_CURR": pl.Int32,
        "AMT_CREDIT": pl.Float32,
    }


def test_convert_all_csvs_skips_excluded_files_and_downcasts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "interim"
    raw_dir.mkdir()

    valid_csv = raw_dir / "mini_table.csv"
    valid_csv.write_text(
        "SK_ID_CURR,AMT_CREDIT,CODE_GENDER\n100001,150000.5,F\n100002,250000.25,M\n",
        encoding="utf-8",
    )
    skipped_csv = raw_dir / "sample_submission.csv"
    skipped_csv.write_text("SK_ID_CURR,TARGET\n100001,0.5\n", encoding="utf-8")

    c2p.convert_all_csvs(raw_dir, out_dir)

    out_parquet = out_dir / "mini_table.parquet"
    assert out_parquet.exists()
    assert not (out_dir / "sample_submission.parquet").exists()

    df = pl.read_parquet(out_parquet)
    assert df.height == 2
    assert df.schema == {
        "SK_ID_CURR": pl.Int32,
        "AMT_CREDIT": pl.Float32,
        "CODE_GENDER": pl.String,
    }


def test_convert_all_csvs_handles_empty_directory(tmp_path: Path) -> None:
    raw_dir = tmp_path / "empty_raw"
    out_dir = tmp_path / "empty_out"
    raw_dir.mkdir()

    c2p.convert_all_csvs(raw_dir, out_dir)

    assert out_dir.exists()
    assert list(out_dir.glob("*.parquet")) == []


def test_resolve_source_dir_prefers_local_raw_csvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "application_train.csv").write_text("SK_ID_CURR\n1\n", encoding="utf-8")
    monkeypatch.setattr(c2p, "RAW_DIR", tmp_path)

    assert c2p.resolve_source_dir() == tmp_path
