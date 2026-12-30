"""Tests unitarios, anti-leakage y de serialización para src/train.py (T08 / T11)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
import pytest
import shap
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from src import baseline as baseline_mod
from src import contracts
from src.baseline import NativeTreePreprocessor, XGBPreprocessor, prepare_feature_matrix
from src.contracts import PRIMARY_KEY, REQUIRED_AUDIT_COLS_ROL1, TARGET_COL
from src.merge_master import merge_role_dataframes
from src.splits import create_splits_dataframe
from src.train import DEFAULT_TAG, parse_args, run_training_experiments, train_model_cv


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
            "APP_AGE_YEARS": pl.Series((-days_birth / 365.25).astype(np.float32), dtype=pl.Float32),
            "CODE_GENDER": pl.Series(gender.tolist(), dtype=pl.String),
            "NAME_CONTRACT_TYPE": pl.Series(contract.tolist(), dtype=pl.String),
            "APP_MACRO_SECTOR": pl.Series(macro_sector.tolist(), dtype=pl.Categorical),
            "APP_DAYS_EMPLOYED_PERC": pl.Series((-500.0 / days_birth).astype(np.float32), dtype=pl.Float32),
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
def test_train_model_cv_never_leaks_holdout_with_evaluate_holdout(model_type: str) -> None:
    """Con evaluate_holdout=True, corromper el hold-out solo altera la clave 'holdout'."""
    df_master, df_splits = _make_synthetic_master(400)
    fast_params = {"n_estimators": 60, "learning_rate": 0.1}
    kwargs = dict(
        model_type=model_type,
        early_stopping_rounds=15,
        fit_final=True,
        evaluate_holdout=True,
        params_override=fast_params,
        n_jobs=1,
    )
    oof_a, metrics_a, pipe_a, hold_a = train_model_cv(df_master, df_splits, **kwargs)

    test_ids = df_splits.filter(pl.col("split") == "test")[PRIMARY_KEY].to_list()
    train_ids = df_splits.filter(pl.col("split") == "train")[PRIMARY_KEY].to_list()
    is_test = pl.col(PRIMARY_KEY).is_in(test_ids)
    df_corrupted = df_master.with_columns(
        pl.when(is_test).then(1 - pl.col(TARGET_COL)).otherwise(pl.col(TARGET_COL)).alias(TARGET_COL),
        pl.when(is_test).then(pl.lit(999_999.0, dtype=pl.Float32)).otherwise(pl.col("EXT_SOURCE_2")).alias("EXT_SOURCE_2"),
        pl.when(is_test).then(pl.lit("CORRUPTED_CAT")).otherwise(pl.col("NAME_CONTRACT_TYPE")).alias("NAME_CONTRACT_TYPE"),
    )
    oof_b, metrics_b, pipe_b, hold_b = train_model_cv(df_corrupted, df_splits, **kwargs)

    assert hold_a is not None and hold_b is not None
    assert "holdout" in metrics_a and "holdout" in metrics_b
    assert oof_a.equals(oof_b)
    assert {k: v for k, v in metrics_a.items() if k != "holdout"} == {
        k: v for k, v in metrics_b.items() if k != "holdout"
    }

    sample_df = df_master.filter(pl.col(PRIMARY_KEY).is_in(train_ids)).head(25)
    X_sample, _, _, _ = prepare_feature_matrix(sample_df, exclude_protected=False)
    np.testing.assert_allclose(
        pipe_a.predict_proba(X_sample)[:, 1],
        pipe_b.predict_proba(X_sample)[:, 1],
        rtol=0.0,
        atol=1e-7,
    )


def test_run_training_experiments_traceability_effective_es_and_numpy_params(
    tmp_path: Path,
) -> None:
    """Registra splits/versiones, early_stopping efectivo y tolera np.int64 en params."""
    df_master, df_splits = _make_synthetic_master(300)
    input_path = tmp_path / "master_table.parquet"
    splits_path = tmp_path / "splits.parquet"
    models_dir = tmp_path / "models"
    df_master.write_parquet(input_path, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")

    results = run_training_experiments(
        input_path=input_path,
        splits_path=splits_path,
        tag="trace",
        models=("xgb",),
        variants=(False, True),
        oof_dir=tmp_path / "processed",
        models_dir=models_dir,
        early_stopping_rounds=10,
        params_by_model={
            "xgb": {
                "n_estimators": np.int64(20),
                "learning_rate": 0.1,
                "early_stopping_rounds": np.int64(7),
            }
        },
        n_jobs=1,
    )
    assert all(r["early_stopping_rounds"] == 7 for r in results)

    saved = json.loads((models_dir / "trace_metrics.json").read_text(encoding="utf-8"))
    assert len(saved["experiments"]) == 2
    assert len(saved["splits_sha256"]) == 64
    assert set(saved["library_versions"]) == {"sklearn", "lightgbm", "xgboost", "polars", "pandas"}
    for exp in saved["experiments"]:
        assert exp["splits_sha256"] == saved["splits_sha256"]
        assert exp["splits_path"] == saved["splits_path"]
        assert exp["params"]["n_estimators"] == 20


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
    assert metrics["random_state"] == 42
    assert metrics["early_stopping_rounds"] == 15
    assert metrics["eval_metric"] == "auc"
    assert isinstance(metrics["params"], dict) and metrics["params"]["learning_rate"] == 0.1
    assert "n_jobs" not in metrics["params"]
    assert metrics["n_train_cv_rows"] == expected_n_train
    assert metrics["n_folds"] == 5
    assert metrics["mean_best_iteration"] >= 20
    assert 0.65 < metrics["oof_roc_auc"] <= 1.0
    assert 0.0 < metrics["oof_brier_score"] < 0.25

    if exclude_protected:
        assert metrics["variant"] == "without_protected"
        assert set(metrics["dropped_protected_cols"]) == set(REQUIRED_AUDIT_COLS_ROL1)
    else:
        assert metrics["variant"] == "with_protected"
        assert metrics["dropped_protected_cols"] == []


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_train_model_cv_supports_logloss_eval_metric(model_type: str) -> None:
    df_master, df_splits = _make_synthetic_master(300)
    params = (
        {"n_estimators": 50, "learning_rate": 0.1, "min_child_samples": 10}
        if model_type == "lgbm"
        else {"n_estimators": 50, "learning_rate": 0.1, "min_child_weight": 5}
    )
    oof_df, metrics, _, _ = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        early_stopping_rounds=10,
        eval_metric="logloss",
        params_override=params,
        n_jobs=1,
    )
    expected_native = "binary_logloss" if model_type == "lgbm" else "logloss"
    assert metrics["eval_metric"] == expected_native
    assert oof_df["y_pred_proba"].null_count() == 0
    assert metrics["oof_roc_auc"] > 0.65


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
    X_test, _, _, _ = prepare_feature_matrix(
        test_df, exclude_protected=True, protected_cols=REQUIRED_AUDIT_COLS_ROL1
    )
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


def test_train_model_cv_rejects_null_and_invalid_target() -> None:
    """Rechaza TARGET con nulos en CV y TARGET fuera de {0, 1} en evaluación Hold-out."""
    df_master, df_splits = _make_synthetic_master(200)
    first_train_id = int(df_splits.filter(pl.col("split") == "train")[PRIMARY_KEY][0])
    first_test_id = int(df_splits.filter(pl.col("split") == "test")[PRIMARY_KEY][0])

    df_null_train = df_master.with_columns(
        pl.when(pl.col(PRIMARY_KEY) == first_train_id)
        .then(None)
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    with pytest.raises(ValueError, match="nulos"):
        train_model_cv(
            df_null_train,
            df_splits,
            model_type="lgbm",
            params_override={"n_estimators": 20, "learning_rate": 0.1},
            n_jobs=1,
        )

    df_bad_test = df_master.with_columns(
        pl.when(pl.col(PRIMARY_KEY) == first_test_id)
        .then(pl.lit(2, dtype=pl.Int8))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    with pytest.raises(ValueError, match="fuera de"):
        train_model_cv(
            df_bad_test,
            df_splits,
            model_type="lgbm",
            fit_final=True,
            evaluate_holdout=True,
            early_stopping_rounds=5,
            params_override={"n_estimators": 20, "learning_rate": 0.1},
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


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_fit_final_ignores_override_n_estimators_and_early_stopping(
    model_type: str,
) -> None:
    """fit_final debe usar mean_best_iteration del CV aunque params_override fije iteraciones o parada temprana."""
    df_master, df_splits = _make_synthetic_master(400)
    overrides: dict[str, int | float] = {
        "n_estimators": 200,
        "learning_rate": 0.2,
    }
    if model_type == "xgb":
        overrides["early_stopping_rounds"] = 5

    _, metrics, final_pipeline, _ = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        early_stopping_rounds=5,
        fit_final=True,
        evaluate_holdout=False,
        params_override=overrides,
        n_jobs=1,
    )

    assert final_pipeline is not None
    final_model = final_pipeline.named_steps["model"]
    assert metrics["mean_best_iteration"] < overrides["n_estimators"]
    assert final_model.get_params()["n_estimators"] == metrics["mean_best_iteration"]
    assert metrics["final_n_estimators"] == metrics["mean_best_iteration"]
    if model_type == "xgb":
        assert final_model.get_params().get("early_stopping_rounds") is None


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_saved_joblib_pipeline_matches_raw_pandas_inference_without_skew(
    model_type: str,
    tmp_path: Path,
) -> None:
    """El .joblib debe dar predicciones idénticas sobre pandas crudo (NaN en categóricas y ±inf) sin prepare_feature_matrix."""
    df_master, df_splits = _make_synthetic_master(400)
    _, _, final_pipeline, _ = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        exclude_protected=True,
        early_stopping_rounds=15,
        fit_final=True,
        evaluate_holdout=False,
        params_override={"n_estimators": 60, "learning_rate": 0.1},
        n_jobs=1,
    )
    assert final_pipeline is not None

    model_path = tmp_path / f"skew_check_{model_type}.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    reloaded = joblib.load(model_path)

    test_ids = df_splits.filter(pl.col("split") == "test")[PRIMARY_KEY].head(15).to_list()
    raw_polars = df_master.filter(pl.col(PRIMARY_KEY).is_in(test_ids)).with_columns(
        pl.when(pl.col(PRIMARY_KEY) == test_ids[0])
        .then(None)
        .otherwise(pl.col("NAME_CONTRACT_TYPE"))
        .alias("NAME_CONTRACT_TYPE"),
        pl.when(pl.col(PRIMARY_KEY) == test_ids[1])
        .then(None)
        .otherwise(pl.col("APP_MACRO_SECTOR"))
        .alias("APP_MACRO_SECTOR"),
        pl.when(pl.col(PRIMARY_KEY) == test_ids[2])
        .then(pl.lit(float("inf"), dtype=pl.Float32))
        .otherwise(pl.col("EXT_SOURCE_3"))
        .alias("EXT_SOURCE_3"),
    )

    # Ruta A: vía prepare_feature_matrix (como en entrenamiento)
    X_prepared, _, _, _ = prepare_feature_matrix(
        raw_polars, exclude_protected=True, protected_cols=REQUIRED_AUDIT_COLS_ROL1
    )
    # Ruta B: DataFrame pandas directo (como en Fase 2 / Streamlit / DiCE), conservando NaN en categóricas y ±inf
    X_raw_pd = raw_polars.to_pandas()[list(X_prepared.columns)]
    assert X_raw_pd["NAME_CONTRACT_TYPE"].isna().any()
    assert X_raw_pd["APP_MACRO_SECTOR"].isna().any()
    assert np.isinf(X_raw_pd["EXT_SOURCE_3"].to_numpy()).any()

    preds_prepared = reloaded.predict_proba(X_prepared)[:, 1]
    preds_raw_pd = reloaded.predict_proba(X_raw_pd)[:, 1]
    np.testing.assert_allclose(preds_prepared, preds_raw_pd, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_xgb_native_categorical_and_normalized_gain_importance(model_type: str) -> None:
    """Verifica soporte categórico nativo en XGBoost e importancia por ganancia total normalizada."""
    df_master, df_splits = _make_synthetic_master(400)
    _, metrics, final_pipeline, _ = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        early_stopping_rounds=15,
        fit_final=True,
        evaluate_holdout=False,
        params_override={"n_estimators": 60, "learning_rate": 0.1},
        n_jobs=1,
    )

    assert final_pipeline is not None
    final_model = final_pipeline.named_steps["model"]
    expected_imp_type = "gain" if model_type == "lgbm" else "total_gain"
    assert final_model.get_params()["importance_type"] == expected_imp_type
    assert metrics["feature_importance_type"] == expected_imp_type

    top_items = metrics["feature_importance_top20"]
    assert len(top_items) > 0
    total_imp = sum(item["importance"] for item in top_items)
    assert 0.0 < total_imp <= 1.0001

    assert isinstance(final_pipeline.named_steps["preprocessor"], NativeTreePreprocessor)
    assert list(final_pipeline.named_steps["preprocessor"].get_feature_names_out()) == (
        metrics["num_cols"] + metrics["cat_cols"]
    )
    if model_type == "xgb":
        assert final_model.get_params()["enable_categorical"] is True
        assert isinstance(final_pipeline.named_steps["preprocessor"], XGBPreprocessor)


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_final_pipeline_clone_refits_without_fit_kwargs_preserving_categoricals(
    model_type: str,
) -> None:
    """Clonar y reajustar el Pipeline sin fit_kwargs (p. ej. CalibratedClassifierCV) preserva categóricas nativas."""
    df_master, df_splits = _make_synthetic_master(300)
    _, metrics, final_pipeline, _ = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        early_stopping_rounds=15,
        fit_final=True,
        evaluate_holdout=False,
        params_override={"n_estimators": 40, "learning_rate": 0.1},
        n_jobs=1,
    )
    assert final_pipeline is not None

    cv_df = df_master.join(df_splits, on=PRIMARY_KEY, how="inner").filter(pl.col("split") == "train")
    X_cv, _, cat_cols, _ = prepare_feature_matrix(cv_df, exclude_protected=False)
    y_cv = cv_df[TARGET_COL].to_numpy().astype(np.int8)

    cloned_pipe = clone(final_pipeline)
    cloned_pipe.fit(X_cv, y_cv)

    preds_orig = final_pipeline.predict_proba(X_cv.head(20))[:, 1]
    preds_cloned = cloned_pipe.predict_proba(X_cv.head(20))[:, 1]
    np.testing.assert_allclose(preds_orig, preds_cloned, rtol=0.0, atol=1e-6)

    if model_type == "lgbm":
        booster_cats = cloned_pipe.named_steps["model"].booster_.pandas_categorical
        assert len(booster_cats) == len(cat_cols)
        assert list(cloned_pipe.named_steps["model"].feature_name_) == (
            metrics["num_cols"] + metrics["cat_cols"]
        )


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_phase2_integration_calibrated_classifier_and_shap_tree_explainer(
    model_type: str,
    tmp_path: Path,
) -> None:
    """Smoke test de compatibilidad de interfaz del .joblib con librerías estándar de Fase 2.

    Valida únicamente que el Pipeline serializado por Rol 4 se clona y opera sin errores
    de contrato (tipos/NaN/categorías) al consumirse desde CalibratedClassifierCV o
    shap.TreeExplainer; no prescribe la metodología de calibración (Rol 1, T09/T12)
    ni de explicabilidad (Rol 2, T13).
    """
    df_master, df_splits = _make_synthetic_master(300)
    params = (
        {"n_estimators": 30, "learning_rate": 0.1, "min_child_samples": 10}
        if model_type == "lgbm"
        else {"n_estimators": 30, "learning_rate": 0.1, "min_child_weight": 5}
    )
    _, _, final_pipeline, _ = train_model_cv(
        df_master,
        df_splits,
        model_type=model_type,
        exclude_protected=True,
        early_stopping_rounds=10,
        fit_final=True,
        evaluate_holdout=False,
        params_override=params,
        n_jobs=1,
    )
    assert final_pipeline is not None

    model_path = tmp_path / f"phase2_{model_type}.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    reloaded = joblib.load(model_path)

    cv_df = df_master.join(df_splits, on=PRIMARY_KEY, how="inner").filter(pl.col("split") == "train")
    X_cv, _, _, _ = prepare_feature_matrix(
        cv_df, exclude_protected=True, protected_cols=REQUIRED_AUDIT_COLS_ROL1
    )
    y_cv = cv_df[TARGET_COL].to_numpy().astype(np.int8)

    # 1. Compatibilidad de interfaz con CalibratedClassifierCV (clonación del Pipeline completo)
    cal = CalibratedClassifierCV(estimator=clone(reloaded), method="sigmoid", cv=3)
    cal.fit(X_cv, y_cv)
    cal_probs = cal.predict_proba(X_cv.head(20))[:, 1]
    assert cal_probs.shape == (20,)
    assert np.isfinite(cal_probs).all()
    assert (cal_probs >= 0.0).all() and (cal_probs <= 1.0).all()

    # 2. Compatibilidad de interfaz con shap.TreeExplainer sobre el estimador + NativeTreePreprocessor
    X_sample_proc = reloaded.named_steps["preprocessor"].transform(X_cv.head(10))
    explainer = shap.TreeExplainer(reloaded.named_steps["model"])
    explanation = explainer(X_sample_proc)
    shap_vals = np.asarray(explanation.values)
    assert shap_vals.shape[:2] == X_sample_proc.shape
    assert np.isfinite(shap_vals).all()


def test_run_training_experiments_upserts_and_overwrites_metrics(tmp_path: Path) -> None:
    """Ejecutar lgbm y luego xgb sobre el mismo tag preserva ambos en {tag}_metrics.json (A4)."""
    df_master, df_splits = _make_synthetic_master(300)
    input_path = tmp_path / "master_table.parquet"
    splits_path = tmp_path / "splits.parquet"
    oof_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"

    df_master.write_parquet(input_path, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")

    run_training_experiments(
        input_path=input_path,
        splits_path=splits_path,
        tag="v1_upsert",
        models=("lgbm",),
        variants=(False, True),
        oof_dir=oof_dir,
        models_dir=models_dir,
        early_stopping_rounds=10,
        n_jobs=1,
    )
    run_training_experiments(
        input_path=input_path,
        splits_path=splits_path,
        tag="v1_upsert",
        models=("xgb",),
        variants=(False, True),
        oof_dir=oof_dir,
        models_dir=models_dir,
        early_stopping_rounds=10,
        n_jobs=1,
    )

    metrics_path = models_dir / "v1_upsert_metrics.json"
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    keys = {(e["model"], e["variant"]) for e in saved["experiments"]}
    assert keys == {
        ("lgbm", "with_protected"),
        ("lgbm", "without_protected"),
        ("xgb", "with_protected"),
        ("xgb", "without_protected"),
    }

    run_training_experiments(
        input_path=input_path,
        splits_path=splits_path,
        tag="v1_upsert",
        models=("xgb",),
        variants=(False,),
        oof_dir=oof_dir,
        models_dir=models_dir,
        overwrite_metrics=True,
        early_stopping_rounds=10,
        n_jobs=1,
    )
    overwritten = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(overwritten["experiments"]) == 1
    assert overwritten["experiments"][0]["model"] == "xgb"


def test_run_training_experiments_rejects_conflicting_input_path_without_overwrite(
    tmp_path: Path,
) -> None:
    """Reutilizar el mismo tag con distinto dataset sin --overwrite-metrics debe abortar."""
    df_master, df_splits = _make_synthetic_master(200)
    input_a = tmp_path / "features_rol1.parquet"
    input_b = tmp_path / "master_table.parquet"
    splits_path = tmp_path / "splits.parquet"
    oof_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"

    df_master.write_parquet(input_a, compression="zstd")
    df_master.write_parquet(input_b, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")

    fast_params = {"lgbm": {"n_estimators": 20, "learning_rate": 0.1}}
    run_training_experiments(
        input_path=input_a,
        splits_path=splits_path,
        tag="shared_tag",
        models=("lgbm",),
        variants=(False,),
        oof_dir=oof_dir,
        models_dir=models_dir,
        early_stopping_rounds=5,
        params_by_model=fast_params,
        n_jobs=1,
    )

    with pytest.raises(ValueError, match="Conflicto de input_path"):
        run_training_experiments(
            input_path=input_b,
            splits_path=splits_path,
            tag="shared_tag",
            models=("lgbm",),
            variants=(True,),
            oof_dir=oof_dir,
            models_dir=models_dir,
            early_stopping_rounds=5,
            params_by_model=fast_params,
            n_jobs=1,
        )


def test_run_training_experiments_serializes_relative_posix_paths_and_default_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_TAG == "v1"

    df_master, df_splits = _make_synthetic_master(200)
    input_path = tmp_path / "data" / "processed" / "master_table.parquet"
    splits_path = tmp_path / "data" / "processed" / "splits.parquet"
    oof_dir = tmp_path / "data" / "processed"
    models_dir = tmp_path / "models"
    input_path.parent.mkdir(parents=True, exist_ok=True)

    df_master.write_parquet(input_path, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")
    monkeypatch.setattr(baseline_mod, "REPO_ROOT", tmp_path)

    run_training_experiments(
        input_path=input_path,
        splits_path=splits_path,
        models=("lgbm",),
        variants=(False,),
        oof_dir=oof_dir,
        models_dir=models_dir,
        fit_final=True,
        evaluate_holdout=True,
        early_stopping_rounds=10,
        n_jobs=1,
    )

    metrics_path = models_dir / "v1_metrics.json"
    assert metrics_path.exists()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["tag"] == "v1"
    assert saved["input_path"] == "data/processed/master_table.parquet"

    exp = saved["experiments"][0]
    assert exp["input_path"] == "data/processed/master_table.parquet"
    assert exp["oof_path"] == "data/processed/oof_v1_lgbm_with_protected.parquet"
    assert exp["model_path"] == "models/v1_lgbm_with_protected.joblib"
    assert exp["holdout_path"] == "data/processed/holdout_v1_lgbm_with_protected.parquet"


def test_run_training_experiments_passes_params_by_model(tmp_path: Path) -> None:
    """params_by_model aplica hiperparámetros específicos por algoritmo y acota n_estimators."""
    df_master, df_splits = _make_synthetic_master(300)
    input_path = tmp_path / "master_table.parquet"
    splits_path = tmp_path / "splits.parquet"
    oof_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"

    df_master.write_parquet(input_path, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")

    custom_params = {
        "lgbm": {"n_estimators": 15, "num_leaves": 15, "learning_rate": 0.1},
        "xgb": {"n_estimators": 15, "max_depth": 4, "learning_rate": 0.1},
    }
    results = run_training_experiments(
        input_path=input_path,
        splits_path=splits_path,
        tag="tuned_check",
        models=("lgbm", "xgb"),
        variants=(False,),
        oof_dir=oof_dir,
        models_dir=models_dir,
        fit_final=True,
        early_stopping_rounds=10,
        params_by_model=custom_params,
        n_jobs=1,
    )

    by_model = {r["model"]: r for r in results}
    lgbm_pipe = joblib.load(Path(by_model["lgbm"]["model_path"]))
    xgb_pipe = joblib.load(Path(by_model["xgb"]["model_path"]))

    assert lgbm_pipe.named_steps["model"].get_params()["num_leaves"] == 15
    assert xgb_pipe.named_steps["model"].get_params()["max_depth"] == 4
    assert 1 <= by_model["lgbm"]["final_n_estimators"] <= 15
    assert 1 <= by_model["xgb"]["final_n_estimators"] <= 15


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_train_model_cv_handles_numeric_only_and_all_nan_column(model_type: str) -> None:
    """Soporta matrices sin columnas categóricas y con una columna 100 % NaN en CV y fit_final."""
    df_master, df_splits = _make_synthetic_master(300)
    df_num_only = df_master.drop(
        ["CODE_GENDER", "NAME_CONTRACT_TYPE", "APP_MACRO_SECTOR"]
    ).with_columns(pl.lit(None, dtype=pl.Float32).alias("APP_ALL_NAN"))

    params = (
        {"n_estimators": 40, "learning_rate": 0.1, "min_child_samples": 10}
        if model_type == "lgbm"
        else {"n_estimators": 40, "learning_rate": 0.1, "min_child_weight": 5}
    )
    oof_df, metrics, final_pipeline, _ = train_model_cv(
        df_num_only,
        df_splits,
        model_type=model_type,
        exclude_protected=False,
        early_stopping_rounds=15,
        fit_final=True,
        params_override=params,
        n_jobs=1,
    )
    assert final_pipeline is not None
    assert metrics["cat_cols"] == []
    assert oof_df["y_pred_proba"].null_count() == 0
    assert metrics["oof_roc_auc"] > 0.65

    X_sample, _, _, _ = prepare_feature_matrix(df_num_only.head(10), exclude_protected=False)
    preds = final_pipeline.predict_proba(X_sample)[:, 1]
    assert not np.isnan(preds).any()


@pytest.mark.parametrize("model_type", ["lgbm", "xgb"])
def test_end_to_end_merge_master_to_train_and_raw_pandas_inference(
    model_type: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integración completa merge_master (dtypes nullables/bool) -> Parquet -> train -> .joblib -> pandas crudo."""
    n_rows = 200
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", n_rows)
    rng = np.random.default_rng(7)

    ids = np.arange(300_000, 300_000 + n_rows, dtype=np.int32)
    ext2 = rng.uniform(0.0, 1.0, size=n_rows).astype(np.float32)
    days_birth = rng.integers(-22_000, -8_000, size=n_rows, dtype=np.int32)
    days_employed = rng.integers(-4_000, -50, size=n_rows).astype(np.float32)
    bur_debt_full = rng.uniform(0.0, 1.5, size=n_rows).astype(np.float32)

    logits = -1.2 - 2.6 * ext2 + 1.2 * bur_debt_full + rng.normal(0.0, 0.3, size=n_rows)
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = (probs > np.quantile(probs, 0.75)).astype(np.int8)

    contracts_col = pd.Series(
        rng.choice(["Cash loans", "Revolving loans"], size=n_rows), dtype="object"
    )
    contracts_col.iloc[0] = None
    macro_col = pd.Categorical(
        rng.choice(["Finanzas", "Industria", "Otros"], size=n_rows)
    )
    macro_col = pd.Series(macro_col)
    macro_col.iloc[1] = np.nan

    df_rol1 = pd.DataFrame(
        {
            PRIMARY_KEY: ids,
            TARGET_COL: target,
            "CODE_GENDER": pd.Series(rng.choice(["F", "M"], size=n_rows), dtype="object"),
            "DAYS_BIRTH": days_birth,
            "DAYS_EMPLOYED": days_employed,
            "EXT_SOURCE_2": ext2,
            "NAME_CONTRACT_TYPE": contracts_col,
            "APP_MACRO_SECTOR": macro_col,
            "PREV_COUNT": rng.integers(0, 8, size=n_rows, dtype=np.int16),
        }
    )

    n_rol2 = 160
    bur_cnt_nullable = pd.Series(rng.integers(1, 10, size=n_rol2), dtype="Int32")
    bur_cnt_nullable.iloc[0] = pd.NA
    df_rol2 = pd.DataFrame(
        {
            PRIMARY_KEY: ids[:n_rol2],
            "BUR_DEBT_RATIO": bur_debt_full[:n_rol2],
            "BUR_CNT_LOANS": rng.integers(1, 6, size=n_rol2, dtype=np.int16),
            "BUR_HAS_OVERDUE": rng.choice([True, False], size=n_rol2),
            "BUR_CNT_NULLABLE": bur_cnt_nullable,
        }
    )

    rol3_slice = slice(30, 170)
    n_rol3 = 140
    ins_dpd = pd.Series(rng.uniform(0.0, 10.0, size=n_rol3).astype(np.float32), dtype="Float32")
    ins_dpd.iloc[0] = pd.NA
    pos_flag = pd.Series(rng.choice([True, False], size=n_rol3), dtype="boolean")
    pos_flag.iloc[1] = pd.NA
    df_rol3 = pd.DataFrame(
        {
            PRIMARY_KEY: ids[rol3_slice],
            "INS_DPD_MAX": ins_dpd,
            "POS_FLAG_NULLABLE": pos_flag,
            "CC_UTIL_MEAN": rng.uniform(0.0, 1.0, size=n_rol3).astype(np.float32),
        }
    )

    master_pd = merge_role_dataframes(df_rol1, df_rol2, df_rol3, validate_inputs=True)
    master_path = tmp_path / "master_table.parquet"
    master_pd.to_parquet(master_path, index=False, compression="zstd")

    master_pl = pl.read_parquet(master_path)
    splits_pl = create_splits_dataframe(master_pl, test_size=0.20, n_splits=5, random_state=42)
    params = (
        {"n_estimators": 35, "learning_rate": 0.1, "min_child_samples": 10}
        if model_type == "lgbm"
        else {"n_estimators": 35, "learning_rate": 0.1, "min_child_weight": 5}
    )
    _, metrics, final_pipeline, holdout_df = train_model_cv(
        master_pl,
        splits_pl,
        model_type=model_type,
        exclude_protected=True,
        early_stopping_rounds=10,
        fit_final=True,
        evaluate_holdout=True,
        params_override=params,
        n_jobs=1,
    )
    assert final_pipeline is not None
    assert holdout_df is not None
    assert metrics["oof_roc_auc"] > 0.65

    model_path = tmp_path / f"e2e_{model_type}.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    reloaded = joblib.load(model_path)

    test_ids = sorted(
        splits_pl.filter(pl.col("split") == "test")[PRIMARY_KEY].head(10).to_list()
    )
    test_pl = master_pl.filter(pl.col(PRIMARY_KEY).is_in(test_ids)).sort(PRIMARY_KEY)
    X_prepared, _, _, _ = prepare_feature_matrix(
        test_pl, exclude_protected=True, protected_cols=REQUIRED_AUDIT_COLS_ROL1
    )

    raw_pd = pd.read_parquet(master_path)
    X_raw_pd = (
        raw_pd.loc[raw_pd[PRIMARY_KEY].isin(test_ids)]
        .sort_values(PRIMARY_KEY)[list(X_prepared.columns)]
    )

    preds_prepared = reloaded.predict_proba(X_prepared)[:, 1]
    preds_raw_pd = reloaded.predict_proba(X_raw_pd)[:, 1]
    np.testing.assert_allclose(preds_prepared, preds_raw_pd, rtol=0.0, atol=1e-7)

    # Inferencia unitaria (escenario Streamlit / DiCE) con NaN en categóricas y +inf en flotante
    X_single = X_raw_pd.iloc[[0]].copy()
    X_single.loc[:, "NAME_CONTRACT_TYPE"] = np.nan
    X_single.loc[:, "APP_MACRO_SECTOR"] = np.nan
    X_single.loc[:, "EXT_SOURCE_2"] = np.float32(np.inf)
    preds_single = reloaded.predict_proba(X_single)[:, 1]
    assert preds_single.shape == (1,)
    assert np.isfinite(preds_single).all()
    assert 0.0 <= float(preds_single[0]) <= 1.0


def test_parse_args_defaults_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train"])
    defaults = parse_args()
    assert defaults.tag == DEFAULT_TAG == "v1"
    assert defaults.model == "lgbm"
    assert defaults.variant == "with_protected"
    assert defaults.fit_final is False
    assert defaults.evaluate_holdout is False

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--model",
            "xgb",
            "--variant",
            "without_protected",
            "--eval-metric",
            "logloss",
            "--fit-final",
            "--evaluate-holdout",
        ],
    )
    args = parse_args()
    assert args.tag == DEFAULT_TAG == "v1"
    assert args.model == "xgb"
    assert args.variant == "without_protected"
    assert args.eval_metric == "logloss"
    assert args.fit_final is True
    assert args.evaluate_holdout is True
