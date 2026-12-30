"""Tests unitarios y de integración sintética para src/splits.py (ADR-001)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.contracts import EXPECTED_TRAIN_ROWS, PRIMARY_KEY, TARGET_COL
from src.splits import (
    DEFAULT_SPLITS_PATH,
    DEFAULT_TEST_SIZE,
    DEFAULT_TRAIN_PATH,
    TEST_FOLD_VALUE,
    build_splits_file,
    create_splits_dataframe,
    validate_splits_dataframe,
)


def _make_synthetic_target_df(n_rows: int = 1_000, positive_rate: float = 0.08) -> pl.DataFrame:
    n_pos = int(round(n_rows * positive_rate))
    targets = np.array([1] * n_pos + [0] * (n_rows - n_pos), dtype=np.int8)
    rng = np.random.default_rng(123)
    rng.shuffle(targets)
    return pl.DataFrame(
        {
            PRIMARY_KEY: pl.Series(np.arange(100_000, 100_000 + n_rows, dtype=np.int32)),
            TARGET_COL: pl.Series(targets, dtype=pl.Int8),
        }
    )


def test_create_splits_is_deterministic_even_when_input_is_shuffled() -> None:
    df = _make_synthetic_target_df(500)
    df_shuffled = df.sample(fraction=1.0, shuffle=True, seed=99)

    s1 = create_splits_dataframe(df, test_size=0.20, n_splits=5, random_state=42)
    s2 = create_splits_dataframe(df_shuffled, test_size=0.20, n_splits=5, random_state=42)

    assert s1.equals(s2)


def test_create_splits_proportions_dtypes_and_no_overlap() -> None:
    df = _make_synthetic_target_df(1_000)
    splits_df = create_splits_dataframe(df, test_size=0.20, n_splits=5, random_state=42)

    assert splits_df.height == 1_000
    assert splits_df.schema == {
        PRIMARY_KEY: pl.Int32,
        "split": pl.String,
        "fold": pl.Int8,
    }

    train_ids = set(splits_df.filter(pl.col("split") == "train")[PRIMARY_KEY].to_list())
    test_ids = set(splits_df.filter(pl.col("split") == "test")[PRIMARY_KEY].to_list())

    assert len(train_ids) == 800
    assert len(test_ids) == 200
    assert train_ids.isdisjoint(test_ids)

    test_folds = set(splits_df.filter(pl.col("split") == "test")["fold"].unique().to_list())
    train_folds = set(splits_df.filter(pl.col("split") == "train")["fold"].unique().to_list())
    assert test_folds == {TEST_FOLD_VALUE}
    assert train_folds == {0, 1, 2, 3, 4}


def test_create_splits_preserves_stratification() -> None:
    df = _make_synthetic_target_df(1_000, positive_rate=0.08)
    splits_df = create_splits_dataframe(df, test_size=0.20, n_splits=5, random_state=42)

    errors = validate_splits_dataframe(
        splits_df,
        target_df=df,
        expected_rows=1_000,
        n_splits=5,
        max_rate_diff=0.01,
    )
    assert errors == []


def test_create_splits_validates_inputs_and_integer_dtypes() -> None:
    df = _make_synthetic_target_df(100)

    with pytest.raises(ValueError, match="Faltan columnas"):
        create_splits_dataframe(df.drop(TARGET_COL))

    with pytest.raises(ValueError, match="test_size"):
        create_splits_dataframe(df, test_size=1.0)

    with pytest.raises(ValueError, match="n_splits"):
        create_splits_dataframe(df, n_splits=1)

    with pytest.raises(ValueError, match="tipo entero"):
        create_splits_dataframe(df.with_columns(pl.col(PRIMARY_KEY).cast(pl.Float32)))

    with pytest.raises(ValueError, match="entero binario"):
        create_splits_dataframe(df.with_columns(pl.col(TARGET_COL).cast(pl.Float32)))

    df_dup = pl.concat([df, df.head(1)])
    with pytest.raises(ValueError, match="duplicados"):
        create_splits_dataframe(df_dup)

    df_bad_target = df.with_columns(
        pl.when(pl.col(PRIMARY_KEY) == 100_000)
        .then(pl.lit(2, dtype=pl.Int8))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    with pytest.raises(ValueError, match="binario"):
        create_splits_dataframe(df_bad_target)


def test_validate_splits_detects_corrupted_test_fold_and_duplicates() -> None:
    df = _make_synthetic_target_df(200)
    splits_df = create_splits_dataframe(df, test_size=0.20, n_splits=5, random_state=42)

    # Corromper un fold de test (0 en lugar de -1) y duplicar una fila
    corrupted = splits_df.with_columns(
        pl.when(pl.col("split") == "test")
        .then(pl.lit(0, dtype=pl.Int8))
        .otherwise(pl.col("fold"))
        .alias("fold")
    )
    corrupted = pl.concat([corrupted, corrupted.head(1)])

    errors = validate_splits_dataframe(corrupted, expected_rows=200, n_splits=5)
    assert any("duplicados" in e for e in errors)
    assert any("fold=-1" in e for e in errors)


def test_validate_splits_dynamic_n_splits_and_integer_dtypes() -> None:
    df = _make_synthetic_target_df(300)
    splits_3 = create_splits_dataframe(df, test_size=0.20, n_splits=3, random_state=42)

    assert validate_splits_dataframe(splits_3, target_df=df, n_splits=None) == []

    # Folds no contiguos {0, 1, 5} deben fallar con n_splits=None
    gapped = splits_3.with_columns(
        pl.when(pl.col("fold") == 2)
        .then(pl.lit(5, dtype=pl.Int8))
        .otherwise(pl.col("fold"))
        .alias("fold")
    )
    errors_gap = validate_splits_dataframe(gapped, n_splits=None)
    assert any("contiguos" in e for e in errors_gap)

    # Clave primaria o fold no enteros deben fallar
    bad_dtypes = splits_3.with_columns(
        pl.col(PRIMARY_KEY).cast(pl.Float32),
        pl.col("fold").cast(pl.Float32),
    )
    errors_dtype = validate_splits_dataframe(bad_dtypes, n_splits=None)
    assert any(PRIMARY_KEY in e and "entero" in e for e in errors_dtype)
    assert any("'fold'" in e and "entero" in e for e in errors_dtype)


def test_build_splits_file_end_to_end_parquet(tmp_path: Path) -> None:
    df = _make_synthetic_target_df(500)
    train_path = tmp_path / "application_train.parquet"
    out_path = tmp_path / "splits.parquet"
    df.write_parquet(train_path, compression="zstd")

    splits_df = build_splits_file(
        train_path=train_path,
        output_path=out_path,
        expected_rows=500,
        max_rate_diff=0.02,
    )

    assert out_path.exists()
    reloaded = pl.read_parquet(out_path)
    assert reloaded.equals(splits_df)
    assert validate_splits_dataframe(reloaded, target_df=df, expected_rows=500) == []


def test_build_splits_file_handles_int64_primary_key(tmp_path: Path) -> None:
    """Verifica normalización segura cuando SK_ID_CURR llega en Int64."""
    df_int64 = _make_synthetic_target_df(500).with_columns(
        pl.col(PRIMARY_KEY).cast(pl.Int64)
    )
    train_path = tmp_path / "application_train.parquet"
    out_path = tmp_path / "splits.parquet"
    df_int64.write_parquet(train_path, compression="zstd")

    splits_df = build_splits_file(
        train_path=train_path,
        output_path=out_path,
        expected_rows=500,
        max_rate_diff=0.02,
    )
    assert splits_df.schema[PRIMARY_KEY] == pl.Int32
    assert validate_splits_dataframe(splits_df, target_df=df_int64, expected_rows=500) == []


def test_create_splits_rejects_nulls_overflow_and_insufficient_classes() -> None:
    df = _make_synthetic_target_df(100)

    with pytest.raises(ValueError, match="nulos"):
        create_splits_dataframe(df.with_columns(pl.col(PRIMARY_KEY).cast(pl.Int64)).with_columns(
            pl.when(pl.col(PRIMARY_KEY) == 100_000).then(None).otherwise(pl.col(PRIMARY_KEY))
            .alias(PRIMARY_KEY)
        ))
    with pytest.raises(ValueError, match="nulos"):
        create_splits_dataframe(df.with_columns(
            pl.when(pl.col(PRIMARY_KEY) == 100_000).then(None).otherwise(pl.col(TARGET_COL))
            .alias(TARGET_COL)
        ))

    overflow = df.with_columns(pl.col(PRIMARY_KEY).cast(pl.Int64)).with_columns(
        pl.when(pl.col(PRIMARY_KEY) == 100_000)
        .then(pl.lit(2**31, dtype=pl.Int64))
        .otherwise(pl.col(PRIMARY_KEY))
        .alias(PRIMARY_KEY)
    )
    with pytest.raises(ValueError, match="Int32"):
        create_splits_dataframe(overflow)

    one_class = df.with_columns(pl.lit(0, dtype=pl.Int8).alias(TARGET_COL))
    with pytest.raises(ValueError, match="ambas clases"):
        create_splits_dataframe(one_class)

    single_pos = df.with_columns(
        pl.when(pl.col(PRIMARY_KEY) == 100_000).then(1).otherwise(0).cast(pl.Int8).alias(TARGET_COL)
    )
    with pytest.raises(ValueError, match="al menos 2 muestras"):
        create_splits_dataframe(single_pos)

    # 10 positivos: train queda con 8 (< n_splits=10)
    few_pos = _make_synthetic_target_df(100, positive_rate=0.10)
    with pytest.raises(ValueError, match="clase minoritaria"):
        create_splits_dataframe(few_pos, n_splits=10)


def _write_train(tmp_path: Path, n_rows: int = 500) -> tuple[pl.DataFrame, Path]:
    df = _make_synthetic_target_df(n_rows)
    train_path = tmp_path / "application_train.parquet"
    df.write_parquet(train_path, compression="zstd")
    return df, train_path


def test_build_splits_file_overwrite_and_path_guards(tmp_path: Path) -> None:
    _, train_path = _write_train(tmp_path)
    out_path = tmp_path / "out" / "splits.parquet"
    kwargs = dict(train_path=train_path, expected_rows=500, max_rate_diff=0.02)

    build_splits_file(output_path=out_path, **kwargs)
    with pytest.raises(FileExistsError, match="overwrite"):
        build_splits_file(output_path=out_path, **kwargs)
    build_splits_file(output_path=out_path, overwrite=True, **kwargs)

    with pytest.raises(ValueError, match="coincidir"):
        build_splits_file(output_path=train_path, overwrite=True, **kwargs)
    with pytest.raises(ValueError, match=".parquet"):
        build_splits_file(output_path=tmp_path / "splits.csv", **kwargs)
    with pytest.raises(ValueError, match="Número de filas"):
        build_splits_file(
            train_path=train_path, output_path=tmp_path / "x.parquet", expected_rows=499
        )


def test_build_splits_file_write_failure_leaves_no_tmp_and_keeps_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, train_path = _write_train(tmp_path)
    out_path = tmp_path / "splits.parquet"
    out_path.write_bytes(b"original")

    def boom(self, file, *args, **kwargs):
        Path(file).write_bytes(b"parcial")
        raise OSError("fallo simulado")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", boom)
    with pytest.raises(OSError, match="fallo simulado"):
        build_splits_file(
            train_path=train_path,
            output_path=out_path,
            expected_rows=500,
            max_rate_diff=0.02,
            overwrite=True,
        )

    assert out_path.read_bytes() == b"original"
    assert [p.name for p in tmp_path.glob("*.tmp")] == []
    assert [p.name for p in tmp_path.glob(".*.tmp")] == []


def test_main_cli_and_deterministic_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import sys

    from src import splits as splits_mod

    _, train_path = _write_train(tmp_path)
    out_path = tmp_path / "splits.parquet"
    argv = [
        "splits",
        "--train-path", str(train_path),
        "--output", str(out_path),
        "--expected-rows", "500",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        splits_mod, "build_splits_file",
        lambda **kw: build_splits_file(**{**kw, "max_rate_diff": 0.02}),
    )

    splits_mod.main()
    digest1 = hashlib.sha256(out_path.read_bytes()).hexdigest()

    with pytest.raises(FileExistsError):
        splits_mod.main()

    monkeypatch.setattr(sys, "argv", argv + ["--overwrite"])
    splits_mod.main()
    digest2 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    assert digest1 == digest2


def test_build_splits_file_raises_when_input_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="convert_csv_to_parquet"):
        build_splits_file(
            train_path=tmp_path / "missing.parquet",
            output_path=tmp_path / "splits.parquet",
            expected_rows=10,
        )


def test_validate_splits_detects_bad_test_proportion_and_unbalanced_folds() -> None:
    df = _make_synthetic_target_df(200)
    splits_df = create_splits_dataframe(df, test_size=0.20, n_splits=5, random_state=42)

    # 1. Proporción de test fuera de tolerancia (40 % en vez de 20 %)
    bad_prop = create_splits_dataframe(df, test_size=0.40, n_splits=5, random_state=42)
    errors_prop = validate_splits_dataframe(
        bad_prop, expected_rows=200, expected_test_size=0.20, test_size_tol=0.01
    )
    assert any("Proporción de test fuera de tolerancia" in e for e in errors_prop)

    # 2. Folds de train desbalanceados (mover 10 filas del fold 0 al fold 1)
    fold0_ids = (
        splits_df.filter((pl.col("split") == "train") & (pl.col("fold") == 0))[PRIMARY_KEY]
        .head(10)
        .to_list()
    )
    unbalanced = splits_df.with_columns(
        pl.when(pl.col(PRIMARY_KEY).is_in(fold0_ids))
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.col("fold"))
        .alias("fold")
    )
    errors_bal = validate_splits_dataframe(unbalanced, expected_rows=200, max_fold_size_diff=1)
    assert any("Tamaños desbalanceados entre folds" in e for e in errors_bal)


@pytest.mark.skipif(
    not DEFAULT_SPLITS_PATH.exists(),
    reason="data/processed/splits.parquet aún no generado en local",
)
def test_real_splits_parquet_matches_adr001() -> None:
    splits_df = pl.read_parquet(DEFAULT_SPLITS_PATH)
    target_df = (
        pl.read_parquet(DEFAULT_TRAIN_PATH, columns=[PRIMARY_KEY, TARGET_COL])
        if DEFAULT_TRAIN_PATH.exists()
        else None
    )
    errors = validate_splits_dataframe(
        splits_df,
        target_df=target_df,
        expected_rows=EXPECTED_TRAIN_ROWS,
        max_rate_diff=0.005,
        expected_test_size=DEFAULT_TEST_SIZE,
    )
    assert errors == []
