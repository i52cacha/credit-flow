"""Tests unitarios, anti-leakage y de serialización para src/train.py (T08 / T11)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import pytest
from sklearn.pipeline import Pipeline

from src.baseline import PROTECTED_COLS, prepare_feature_matrix
from src.contracts import PRIMARY_KEY, TARGET_COL
from src.splits import create_splits_dataframe
from src.train import run_training_experiments, train_model_cv


def _make_synthetic_master(n_rows: int = 400) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Genera un Tablón Maestro sintético con variables de los 3 roles, categorías y nulos."""
    rng = np.random.default_rng(42)

    ext2 = rng.uniform(0.0, 1.0, size=n_rows).astype(np.float32)
    ext3 = rng.uniform(0.0, 1.0, size=n_rows).astype(np.float32)
    bur_debt_ratio = rng.uniform(0.0, 1.5, size=n_rows).astype(np.float32)
    ins_dpd_max = rng.exponential(scale=5.0, size=n_rows).astype(np.float32)
    days_birth = rng.integers(-23_000, -7_500, size=n_rows, dtype=np.int32)
    gender = rng.choice(["F", "M"], size=n_rows, p=[0.65, 0.35])
    contract = rng.choice(["Cash loans", "Revolving loans", None], size=n_rows, p=[0.85, 0.10, 0.05])
    macro_sector = rng.choice(["Finanzas", "Industria", "Otros"], size=n_rows, p=[0.3, 0.4, 0.3])
    prev_count = rng.integers(0, 10, size=n_rows, dtype=np.int16)

    logits = (
        -1.6
        - 2.4 * ext2
        - 1.8 * ext3
        + 1.1 * bur_debt_ratio
        + 0.08 * ins_dpd_max
        + 0.00005 * days_birth
        + rng.normal(0, 0.35, size=n_rows)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = (probs > np.quantile(probs, 0.75)).astype(np.int8)

    # Inyectar nulos y valores ±inf para comprobar saneamiento fila a fila
    ext3[0] = np.nan
    ext3[1] = np.inf
    bur_debt_ratio[2] = -np.inf

    df_master = pl.DataFrame(
        {
            PRIMARY_KEY: pl.Series(np.arange(200_000, 200_000 + n_rows, dtype=np.int32)),
            TARGET_COL: pl.Series(target, dtype=pl.Int8),
            "EXT_SOURCE_2": pl.Series(ext2, dtype=pl.Float32),
            "EXT_SOURCE_3": pl.Series(ext3, dtype=pl.Float32),
            "PREV_COUNT": pl.Series(prev_count, dtype=pl.Int16),
            "BUR_DEBT_RATIO_MEAN": pl.Series(bur_debt_ratio, dtype=pl.Float32),
            "INS_DPD_MAX": pl.Series(ins_dpd_max, dtype=pl.Float32),
            "DAYS_BIRTH": pl.Series(days_birth, dtype=pl.Int32),
            "CODE_GENDER": pl.Series(gender.tolist(), dtype=pl.String),
            "NAME_CONTRACT_TYPE": pl.Series(contract.tolist(), dtype=pl.String),
            "APP_MACRO_SECTOR": pl.Series(macro_sector.tolist(), dtype=pl.Categorical),
        }
    )
    df_splits = create_splits_dataframe(df_master, test_size=0.20, n_splits=5, random_state=42)
    return df_master, df_splits


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_train_model_cv_never_leaks_holdout_even_with_fit_final(model_type: str) -> None:
    """Corromper el Hold-out Test 20 % no debe alterar OOF, métricas ni el Pipeline final."""
    df_master, df_splits = _make_synthetic_master(400)
    fast_params = {"n_estimators": 60, "learning_rate": 0.1}

    oof_clean, metrics_clean, pipe_clean, holdout_clean = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        exclude_protected=False,
        early_stopping_rounds=15,
        fit_final=True,
        evaluate_holdout=False,
        params_override=fast_params,
        n_jobs=1,
    )

    assert holdout_clean is None
    assert isinstance(pipe_clean, Pipeline)

    test_ids = set(df_splits.filter(pl.col("split") == "test")[PRIMARY_KEY].to_list())
    train_ids = set(df_splits.filter(pl.col("split") == "train")[PRIMARY_KEY].to_list())
    assert set(oof_clean[PRIMARY_KEY].to_list()) == train_ids
    assert set(oof_clean[PRIMARY_KEY].to_list()).isdisjoint(test_ids)

    # Corromper agresivamente las filas del Hold-out Test
    is_test = pl.col(PRIMARY_KEY).is_in(list(test_ids))
    df_corrupted = df_master.with_columns(
        pl.when(is_test).then(pl.lit(1, dtype=pl.Int8)).otherwise(pl.col(TARGET_COL)).alias(TARGET_COL),
        pl.when(is_test).then(pl.lit(999_999.0, dtype=pl.Float32)).otherwise(pl.col("EXT_SOURCE_2")).alias("EXT_SOURCE_2"),
        pl.when(is_test).then(pl.lit(-999_999.0, dtype=pl.Float32)).otherwise(pl.col("BUR_DEBT_RATIO_MEAN")).alias("BUR_DEBT_RATIO_MEAN"),
        pl.when(is_test).then(pl.lit("CORRUPTED_CAT")).otherwise(pl.col("NAME_CONTRACT_TYPE")).alias("NAME_CONTRACT_TYPE"),
    )

    oof_corrupted, metrics_corrupted, pipe_corrupted, _ = train_model_cv(
        df_corrupted,
        df_splits,
        model_type=model_type,
        exclude_protected=False,
        early_stopping_rounds=15,
        fit_final=True,
        evaluate_holdout=False,
        params_override=fast_params,
        n_jobs=1,
    )

    assert oof_clean.equals(oof_corrupted)
    assert metrics_clean == metrics_corrupted

    # El Pipeline final entrenado solo sobre split == 'train' debe dar predicciones idénticas
    sample_df = df_master.filter(pl.col(PRIMARY_KEY).is_in(list(train_ids))).head(25)
    X_sample, _, _, _ = prepare_feature_matrix(sample_df, exclude_protected=False)
    np.testing.assert_allclose(
        pipe_clean.predict_proba(X_sample)[:, 1],
        pipe_corrupted.predict_proba(X_sample)[:, 1],
        rtol=0.0,
        atol=1e-7,
    )


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
@pytest.mark.parametrize("exclude_protected", [False, True])
def test_train_model_cv_schema_metrics_and_protected_toggle(
    model_type: str,
    exclude_protected: bool,
) -> None:
    df_master, df_splits = _make_synthetic_master(400)

    oof_df, metrics, final_pipeline, holdout_df = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        exclude_protected=exclude_protected,
        early_stopping_rounds=15,
        fit_final=False,
        evaluate_holdout=False,
        params_override={"n_estimators": 60, "learning_rate": 0.1},
        n_jobs=1,
    )

    expected_n_train = df_splits.filter(pl.col("split") == "train").height
    assert final_pipeline is None
    assert holdout_df is None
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
    assert metrics["mean_best_iteration"] >= 20
    assert 0.65 < metrics["oof_roc_auc"] <= 1.0
    assert 0.0 < metrics["oof_brier_score"] < 0.25

    if exclude_protected:
        assert metrics["variant"] == "without_protected"
        assert set(metrics["dropped_protected_cols"]) == set(PROTECTED_COLS)
    else:
        assert metrics["variant"] == "with_protected"
        assert metrics["dropped_protected_cols"] == []


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_train_model_cv_fit_final_holdout_and_joblib_roundtrip(
    model_type: str,
    tmp_path: Path,
) -> None:
    df_master, df_splits = _make_synthetic_master(400)

    oof_df, metrics, final_pipeline, holdout_df = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        exclude_protected=True,
        early_stopping_rounds=15,
        fit_final=True,
        evaluate_holdout=True,
        params_override={"n_estimators": 60, "learning_rate": 0.1},
        n_jobs=1,
    )

    assert isinstance(final_pipeline, Pipeline)
    assert holdout_df is not None

    expected_test_ids = set(df_splits.filter(pl.col("split") == "test")[PRIMARY_KEY].to_list())
    assert holdout_df.height == len(expected_test_ids)
    assert set(holdout_df[PRIMARY_KEY].to_list()) == expected_test_ids
    assert set(holdout_df[PRIMARY_KEY].to_list()).isdisjoint(set(oof_df[PRIMARY_KEY].to_list()))
    assert holdout_df.schema == {
        PRIMARY_KEY: pl.Int32,
        TARGET_COL: pl.Int8,
        "y_pred_proba": pl.Float32,
    }

    assert metrics["final_n_estimators"] == metrics["mean_best_iteration"]
    assert len(metrics["feature_importance_top20"]) > 0
    assert "holdout" in metrics
    assert metrics["holdout"]["n_test_rows"] == len(expected_test_ids)
    assert 0.65 < metrics["holdout"]["roc_auc"] <= 1.0

    # Comprobar serialización .joblib e inferencia con categoría desconocida + NaN
    model_path = tmp_path / f"model_{model_type}.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    reloaded = joblib.load(model_path)

    test_df = df_master.filter(pl.col(PRIMARY_KEY).is_in(list(expected_test_ids))).head(10)
    X_test, _, _, _ = prepare_feature_matrix(test_df, exclude_protected=True)
    X_test.iloc[0, X_test.columns.get_loc("NAME_CONTRACT_TYPE")] = "UNSEEN_AT_INFERENCE"
    X_test.iloc[1, X_test.columns.get_loc("EXT_SOURCE_2")] = np.nan

    preds_orig = final_pipeline.predict_proba(X_test)[:, 1]
    preds_loaded = reloaded.predict_proba(X_test)[:, 1]
    np.testing.assert_allclose(preds_orig, preds_loaded, rtol=0.0, atol=1e-7)
    assert not np.isnan(preds_loaded).any()


def test_train_model_cv_raises_when_evaluate_holdout_without_fit_final() -> None:
    df_master, df_splits = _make_synthetic_master(200)
    with pytest.raises(ValueError, match="fit-final"):
        train_model_cv(
            df_master,
            df_splits,
            model_type="lgbm",
            fit_final=False,
            evaluate_holdout=True,
            n_jobs=1,
        )


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_train_model_cv_handles_int64_primary_key(model_type: str) -> None:
    df_master, df_splits = _make_synthetic_master(300)
    df_master_int64 = df_master.with_columns(pl.col(PRIMARY_KEY).cast(pl.Int64))

    params = (
        {"n_estimators": 50, "learning_rate": 0.1, "min_child_samples": 10}
        if model_type == "lgbm"
        else {"n_estimators": 50, "learning_rate": 0.1, "min_child_weight": 5}
    )
    oof_df, metrics, _, _ = train_model_cv(
        df_master_int64,
        df_splits,
        model_type=model_type,
        early_stopping_rounds=15,
        params_override=params,
        n_jobs=1,
    )
    assert oof_df.schema[PRIMARY_KEY] == pl.Int32
    assert metrics["oof_roc_auc"] > 0.65


def test_run_training_experiments_end_to_end(tmp_path: Path) -> None:
    df_master, df_splits = _make_synthetic_master(400)
    input_path = tmp_path / "master_table.parquet"
    splits_path = tmp_path / "splits.parquet"
    oof_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"

    df_master.write_parquet(input_path, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")

    results = run_training_experiments(
        input_path=input_path,
        splits_path=splits_path,
        tag="test_v1",
        models=("lgbm", "xgb"),
        variants=(False, True),
        oof_dir=oof_dir,
        models_dir=models_dir,
        fit_final=True,
        evaluate_holdout=True,
        early_stopping_rounds=10,
        n_jobs=1,
    )

    assert len(results) == 4
    metrics_path = models_dir / "test_v1_metrics.json"
    assert metrics_path.exists()

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["tag"] == "test_v1"
    assert len(saved["experiments"]) == 4

    for exp in saved["experiments"]:
        oof_file = Path(exp["oof_path"])
        model_file = Path(exp["model_path"])
        holdout_file = Path(exp["holdout_path"])
        assert oof_file.exists()
        assert model_file.exists()
        assert holdout_file.exists()
        assert pl.read_parquet(oof_file).height == exp["n_train_cv_rows"]
        assert pl.read_parquet(holdout_file).height == exp["holdout"]["n_test_rows"]

    # Verificar que un artefacto guardado se recarga correctamente
    loaded_pipe = joblib.load(Path(saved["experiments"][0]["model_path"]))
    assert isinstance(loaded_pipe, Pipeline)


def test_run_training_experiments_raises_when_files_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="merge_master"):
        run_training_experiments(
            input_path=tmp_path / "missing_master.parquet",
            splits_path=tmp_path / "missing_splits.parquet",
        )

    df_master, _ = _make_synthetic_master(50)
    input_path = tmp_path / "master_table.parquet"
    df_master.write_parquet(input_path, compression="zstd")

    with pytest.raises(FileNotFoundError, match="src.splits"):
        run_training_experiments(
            input_path=input_path,
            splits_path=tmp_path / "missing_splits.parquet",
        )
