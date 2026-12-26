"""Tests unitarios y anti-leakage para src/baseline.py (T02 / ADR-001 / ADR-003)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.baseline import (
    PROTECTED_COLS,
    prepare_feature_matrix,
    run_baseline_experiments,
    train_baseline_cv,
)
from src.contracts import PRIMARY_KEY, TARGET_COL
from src.splits import create_splits_dataframe


def _make_synthetic_dataset(n_rows: int = 400) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Genera un application_train sintético con señal clara, nulos, ±inf y categorías."""
    rng = np.random.default_rng(42)

    ext2 = rng.uniform(0.0, 1.0, size=n_rows).astype(np.float32)
    ext3 = rng.uniform(0.0, 1.0, size=n_rows).astype(np.float32)
    income = rng.lognormal(mean=11.5, sigma=0.5, size=n_rows).astype(np.float32)
    days_birth = rng.integers(-23_000, -7_500, size=n_rows, dtype=np.int32)
    gender = rng.choice(["F", "M"], size=n_rows, p=[0.65, 0.35])
    contract = rng.choice(["Cash loans", "Revolving loans", None], size=n_rows, p=[0.85, 0.10, 0.05])
    macro_sector = rng.choice(["Finanzas", "Industria", "Otros"], size=n_rows, p=[0.3, 0.4, 0.3])
    has_car = rng.choice([True, False], size=n_rows)

    # Señal sintética realista (calcular ANTES de inyectar NaN/±inf en las features)
    logits = -1.2 - 2.5 * ext2 - 1.8 * ext3 + 0.00008 * days_birth + rng.normal(0, 0.35, size=n_rows)
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = (probs > np.quantile(probs, 0.75)).astype(np.int8)

    # Inyectar nulos y valores ±inf para verificar el saneamiento fila a fila
    ext3[0] = np.nan
    ext3[1] = np.inf
    income[2] = -np.inf

    df_train = pl.DataFrame(
        {
            PRIMARY_KEY: pl.Series(np.arange(100_000, 100_000 + n_rows, dtype=np.int32)),
            TARGET_COL: pl.Series(target, dtype=pl.Int8),
            "EXT_SOURCE_2": pl.Series(ext2, dtype=pl.Float32),
            "EXT_SOURCE_3": pl.Series(ext3, dtype=pl.Float32),
            "AMT_INCOME_TOTAL": pl.Series(income, dtype=pl.Float32),
            "DAYS_BIRTH": pl.Series(days_birth, dtype=pl.Int32),
            "CODE_GENDER": pl.Series(gender.tolist(), dtype=pl.String),
            "NAME_CONTRACT_TYPE": pl.Series(contract.tolist(), dtype=pl.String),
            "APP_MACRO_SECTOR": pl.Series(macro_sector.tolist(), dtype=pl.Categorical),
            "FLAG_OWN_CAR_BOOL": pl.Series(has_car, dtype=pl.Boolean),
        }
    )
    df_splits = create_splits_dataframe(df_train, test_size=0.20, n_splits=5, random_state=42)
    return df_train, df_splits


def test_prepare_feature_matrix_excludes_protected_and_sanitizes_values() -> None:
    df_train, df_splits = _make_synthetic_dataset(100)
    joined = df_train.join(df_splits, on=PRIMARY_KEY, how="inner")

    X_with, num_with, cat_with, dropped_with = prepare_feature_matrix(
        joined, exclude_protected=False
    )
    X_without, num_without, cat_without, dropped_without = prepare_feature_matrix(
        joined, exclude_protected=True
    )

    # Metadatos nunca deben entrar como features
    for meta in (PRIMARY_KEY, TARGET_COL, "split", "fold"):
        assert meta not in X_with.columns
        assert meta not in X_without.columns

    # ADR-003: exclusión exacta de atributos protegidos
    assert dropped_with == []
    assert set(dropped_without) == set(PROTECTED_COLS)
    for col in PROTECTED_COLS:
        assert col in X_with.columns
        assert col not in X_without.columns
    assert X_without.shape[1] == X_with.shape[1] - len(PROTECTED_COLS)

    # ±inf -> NaN, booleanos -> numéricos, String/Categorical nulos -> "__MISSING__"
    for col in num_with:
        vals = X_with[col].to_numpy(dtype=np.float64)
        assert not np.isinf(vals).any()
    assert "FLAG_OWN_CAR_BOOL" in num_with
    assert "CODE_GENDER" in cat_with
    assert "APP_MACRO_SECTOR" in cat_with
    assert "CODE_GENDER" not in cat_without
    assert not X_with["NAME_CONTRACT_TYPE"].isna().any()


@pytest.mark.parametrize("model_type", ["logreg", "lgbm"])
def test_train_baseline_cv_never_leaks_holdout_test_rows(model_type: str) -> None:
    """Corromper features y TARGET del Hold-out Test no debe alterar ni un bit del CV."""
    df_train, df_splits = _make_synthetic_dataset(400)

    oof_clean, metrics_clean = train_baseline_cv(
        df_train, df_splits, model_type=model_type, exclude_protected=False, n_jobs=1
    )

    test_ids = set(df_splits.filter(pl.col("split") == "test")[PRIMARY_KEY].to_list())
    train_ids = set(df_splits.filter(pl.col("split") == "train")[PRIMARY_KEY].to_list())

    # Verificar que el OOF contiene exclusivamente filas de train
    oof_ids = set(oof_clean[PRIMARY_KEY].to_list())
    assert oof_ids == train_ids
    assert oof_ids.isdisjoint(test_ids)

    # Corromper agresivamente todas las filas del Hold-out Test
    is_test = pl.col(PRIMARY_KEY).is_in(list(test_ids))
    df_corrupted = df_train.with_columns(
        pl.when(is_test).then(pl.lit(1, dtype=pl.Int8)).otherwise(pl.col(TARGET_COL)).alias(TARGET_COL),
        pl.when(is_test).then(pl.lit(999_999.0, dtype=pl.Float32)).otherwise(pl.col("EXT_SOURCE_2")).alias("EXT_SOURCE_2"),
        pl.when(is_test).then(pl.lit(-999_999.0, dtype=pl.Float32)).otherwise(pl.col("AMT_INCOME_TOTAL")).alias("AMT_INCOME_TOTAL"),
        pl.when(is_test).then(pl.lit("CORRUPTED_CAT")).otherwise(pl.col("NAME_CONTRACT_TYPE")).alias("NAME_CONTRACT_TYPE"),
    )

    oof_corrupted, metrics_corrupted = train_baseline_cv(
        df_corrupted, df_splits, model_type=model_type, exclude_protected=False, n_jobs=1
    )

    assert oof_clean.equals(oof_corrupted)
    assert metrics_clean == metrics_corrupted


@pytest.mark.parametrize("model_type", ["logreg", "lgbm"])
@pytest.mark.parametrize("exclude_protected", [False, True])
def test_train_baseline_cv_schema_probabilities_and_metrics(
    model_type: str,
    exclude_protected: bool,
) -> None:
    df_train, df_splits = _make_synthetic_dataset(400)

    oof_df, metrics = train_baseline_cv(
        df_train,
        df_splits,
        model_type=model_type,
        exclude_protected=exclude_protected,
        n_jobs=1,
    )

    expected_n_train = df_splits.filter(pl.col("split") == "train").height
    assert oof_df.height == expected_n_train
    assert oof_df.schema == {
        PRIMARY_KEY: pl.Int32,
        "fold": pl.Int8,
        TARGET_COL: pl.Int8,
        "y_pred_proba": pl.Float32,
    }
    assert oof_df["y_pred_proba"].null_count() == 0

    probs = oof_df["y_pred_proba"].to_numpy()
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    assert metrics["model"] == model_type
    assert metrics["exclude_protected"] is exclude_protected
    assert metrics["n_train_cv_rows"] == expected_n_train
    assert metrics["n_folds"] == 5
    assert len(metrics["folds"]) == 5
    assert 0.65 < metrics["oof_roc_auc"] <= 1.0
    assert 0.0 < metrics["oof_brier_score"] < 0.25

    if exclude_protected:
        assert metrics["variant"] == "without_protected"
        assert set(metrics["dropped_protected_cols"]) == set(PROTECTED_COLS)
    else:
        assert metrics["variant"] == "with_protected"
        assert metrics["dropped_protected_cols"] == []


@pytest.mark.parametrize("model_type", ["logreg", "lgbm"])
def test_train_baseline_cv_handles_int64_primary_key(model_type: str) -> None:
    """Reproduce el esquema real de application_train.parquet (SK_ID_CURR en Int64)."""
    df_train, df_splits = _make_synthetic_dataset(300)
    df_train_int64 = df_train.with_columns(pl.col(PRIMARY_KEY).cast(pl.Int64))

    oof_df, metrics = train_baseline_cv(
        df_train_int64,
        df_splits,
        model_type=model_type,
        n_jobs=1,
    )
    assert oof_df.schema[PRIMARY_KEY] == pl.Int32
    assert metrics["oof_roc_auc"] > 0.65


@pytest.mark.parametrize("model_type", ["logreg", "lgbm"])
def test_train_baseline_cv_handles_unseen_category_in_validation_fold(model_type: str) -> None:
    """Una categoría presente en una sola fila (solo validación de 1 fold) no debe romper el pipeline."""
    df_train, df_splits = _make_synthetic_dataset(400)
    first_train_id = int(df_splits.filter(pl.col("split") == "train")[PRIMARY_KEY][0])

    df_rare = df_train.with_columns(
        pl.when(pl.col(PRIMARY_KEY) == first_train_id)
        .then(pl.lit("UNSEEN_CATEGORY_ONLY_IN_VAL"))
        .otherwise(pl.col("NAME_CONTRACT_TYPE"))
        .alias("NAME_CONTRACT_TYPE")
    )

    oof_df, metrics = train_baseline_cv(df_rare, df_splits, model_type=model_type, n_jobs=1)
    assert oof_df["y_pred_proba"].null_count() == 0
    assert metrics["oof_roc_auc"] > 0.65


def test_run_baseline_experiments_end_to_end(tmp_path: Path) -> None:
    df_train, df_splits = _make_synthetic_dataset(400)
    train_path = tmp_path / "application_train.parquet"
    splits_path = tmp_path / "splits.parquet"
    oof_dir = tmp_path / "processed"
    metrics_path = tmp_path / "models" / "baseline_metrics.json"

    df_train.write_parquet(train_path, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")

    results = run_baseline_experiments(
        train_path=train_path,
        splits_path=splits_path,
        models=("logreg", "lgbm"),
        variants=(False, True),
        oof_dir=oof_dir,
        metrics_path=metrics_path,
        n_jobs=1,
    )

    assert len(results) == 4
    assert metrics_path.exists()

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(saved["experiments"]) == 4

    for exp in saved["experiments"]:
        oof_file = Path(exp["oof_path"])
        assert oof_file.exists()
        reloaded = pl.read_parquet(oof_file)
        assert reloaded.height == exp["n_train_cv_rows"]


def test_run_baseline_experiments_raises_when_files_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="convert_csv_to_parquet"):
        run_baseline_experiments(
            train_path=tmp_path / "missing_train.parquet",
            splits_path=tmp_path / "missing_splits.parquet",
        )

    df_train, _ = _make_synthetic_dataset(50)
    train_path = tmp_path / "application_train.parquet"
    df_train.write_parquet(train_path, compression="zstd")

    with pytest.raises(FileNotFoundError, match="src.splits"):
        run_baseline_experiments(
            train_path=train_path,
            splits_path=tmp_path / "missing_splits.parquet",
        )
