"""Tests unitarios y anti-leakage para src/baseline.py (T02 / ADR-001)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.exceptions import NotFittedError

from src import baseline as baseline_mod
from src.baseline import (
    CategoricalSanitizer,
    NativeTreePreprocessor,
    NumericSanitizer,
    build_preprocessor,
    extract_binary_target,
    format_artifact_path,
    join_with_splits,
    parse_args,
    prepare_feature_matrix,
    run_baseline_experiments,
    train_baseline_cv,
    upsert_metrics_json,
)
from src.contracts import PRIMARY_KEY, REQUIRED_AUDIT_COLS_ROL1, TARGET_COL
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
            "APP_DAYS_EMPLOYED_PERC": pl.Series((-500.0 / days_birth).astype(np.float32), dtype=pl.Float32),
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

    # Exclusión por defecto limitada a REQUIRED_AUDIT_COLS_ROL1 (sin fijar proxies unilateralmente)
    expected_protected = [c for c in REQUIRED_AUDIT_COLS_ROL1 if c in df_train.columns]
    assert dropped_with == []
    assert set(dropped_without) == set(expected_protected)
    for col in expected_protected:
        assert col in X_with.columns
        assert col not in X_without.columns
    assert "APP_DAYS_EMPLOYED_PERC" in X_without.columns
    assert X_without.shape[1] == X_with.shape[1] - len(expected_protected)

    # Soporte para lista explícita de columnas a excluir (cuando Rol 3 cierre ADR-003)
    custom_protected = ("CODE_GENDER", "DAYS_BIRTH", "APP_DAYS_EMPLOYED_PERC")
    X_custom, _, _, dropped_custom = prepare_feature_matrix(
        joined, exclude_protected=True, protected_cols=custom_protected
    )
    assert set(dropped_custom) == set(custom_protected)
    assert "APP_DAYS_EMPLOYED_PERC" not in X_custom.columns

    # ±inf -> NaN, booleanos -> numéricos, String/Categorical nulos -> "__MISSING__" en string nativo
    for col in num_with:
        vals = X_with[col].to_numpy(dtype=np.float64)
        assert not np.isinf(vals).any()
    assert "FLAG_OWN_CAR_BOOL" in num_with
    assert "CODE_GENDER" in cat_with
    assert "APP_MACRO_SECTOR" in cat_with
    assert "CODE_GENDER" not in cat_without
    assert isinstance(X_with["NAME_CONTRACT_TYPE"].dtype, pd.StringDtype)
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
    assert metrics["random_state"] == 42
    assert isinstance(metrics["params"], dict) and len(metrics["params"]) > 0
    assert metrics["n_train_cv_rows"] == expected_n_train
    assert metrics["n_folds"] == 5
    assert len(metrics["folds"]) == 5
    assert 0.65 < metrics["oof_roc_auc"] <= 1.0
    assert 0.0 < metrics["oof_brier_score"] < 0.25

    if model_type == "lgbm":
        assert metrics["mean_best_iteration"] >= 1
    else:
        assert "mean_best_iteration" not in metrics

    if exclude_protected:
        expected_protected = [c for c in REQUIRED_AUDIT_COLS_ROL1 if c in df_train.columns]
        assert metrics["variant"] == "without_protected"
        assert set(metrics["dropped_protected_cols"]) == set(expected_protected)
    else:
        assert metrics["variant"] == "with_protected"
        assert metrics["dropped_protected_cols"] == []


@pytest.mark.parametrize("model_type", ["logreg", "lgbm"])
def test_train_baseline_cv_handles_int64_primary_key(model_type: str) -> None:
    """Verifica normalización segura cuando SK_ID_CURR llega en Int64."""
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


def test_run_baseline_experiments_rejects_conflicting_train_path_without_overwrite(
    tmp_path: Path,
) -> None:
    df_train, df_splits = _make_synthetic_dataset(200)
    train_a = tmp_path / "train_a.parquet"
    train_b = tmp_path / "train_b.parquet"
    splits_path = tmp_path / "splits.parquet"
    oof_dir = tmp_path / "processed"
    metrics_path = tmp_path / "models" / "baseline_metrics.json"

    df_train.write_parquet(train_a, compression="zstd")
    df_train.write_parquet(train_b, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")

    run_baseline_experiments(
        train_path=train_a,
        splits_path=splits_path,
        models=("logreg",),
        variants=(False,),
        oof_dir=oof_dir,
        metrics_path=metrics_path,
        n_jobs=1,
    )

    with pytest.raises(ValueError, match="Conflicto de input_path"):
        run_baseline_experiments(
            train_path=train_b,
            splits_path=splits_path,
            models=("logreg",),
            variants=(True,),
            oof_dir=oof_dir,
            metrics_path=metrics_path,
            n_jobs=1,
        )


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


def test_join_with_splits_rejects_bad_inputs_and_accepts_custom_n_splits() -> None:
    df_train, df_splits = _make_synthetic_dataset(100)

    with pytest.raises(ValueError, match="Desajuste 1:1"):
        join_with_splits(df_train.head(80), df_splits)

    df_dup = pl.concat([df_train, df_train.head(1)])
    with pytest.raises(ValueError, match="duplicados"):
        join_with_splits(df_dup, df_splits)

    df_reserved = df_train.with_columns(pl.lit("train").alias("split"))
    with pytest.raises(ValueError, match="columnas reservadas"):
        join_with_splits(df_reserved, df_splits)

    df_float_pk = df_train.with_columns(pl.col(PRIMARY_KEY).cast(pl.Float32))
    with pytest.raises(ValueError, match="tipo entero"):
        join_with_splits(df_float_pk, df_splits)

    # Soporte para splits con k != 5 (p. ej. 3 folds)
    splits_3 = create_splits_dataframe(df_train, test_size=0.20, n_splits=3, random_state=42)
    joined_3 = join_with_splits(df_train, splits_3)
    assert joined_3.height == df_train.height


def test_extract_binary_target_and_baseline_reject_corrupted_target() -> None:
    """Rechaza TARGET faltante, no entero, con nulos o valores fuera de {0, 1}."""
    df_train, df_splits = _make_synthetic_dataset(100)
    first_train_id = int(df_splits.filter(pl.col("split") == "train")[PRIMARY_KEY][0])

    df_null = df_train.with_columns(
        pl.when(pl.col(PRIMARY_KEY) == first_train_id)
        .then(None)
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    with pytest.raises(ValueError, match="nulos"):
        train_baseline_cv(df_null, df_splits, model_type="logreg", n_jobs=1)

    df_out_of_range = df_train.with_columns(
        pl.when(pl.col(PRIMARY_KEY) == first_train_id)
        .then(pl.lit(2, dtype=pl.Int8))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    with pytest.raises(ValueError, match="fuera de"):
        train_baseline_cv(df_out_of_range, df_splits, model_type="logreg", n_jobs=1)

    df_float = df_train.with_columns(pl.col(TARGET_COL).cast(pl.Float32))
    with pytest.raises(ValueError, match="entero binario"):
        extract_binary_target(df_float)

    with pytest.raises(ValueError, match="columna objetivo"):
        extract_binary_target(df_train.drop(TARGET_COL))


def test_build_preprocessor_tree_keeps_float32_and_feature_names() -> None:
    """Verifica que tree/lgbm usa NativeTreePreprocessor con float32, category nativo y nombres limpios."""
    df_train, df_splits = _make_synthetic_dataset(100)
    joined = df_train.join(df_splits, on=PRIMARY_KEY, how="inner")
    X_pd, num_cols, cat_cols, _ = prepare_feature_matrix(joined, exclude_protected=False)

    preprocessor = build_preprocessor("tree", num_cols, cat_cols)
    X_proc = preprocessor.fit_transform(X_pd)

    assert isinstance(preprocessor, NativeTreePreprocessor)
    assert isinstance(X_proc, pd.DataFrame)
    assert X_proc.shape == (len(X_pd), len(num_cols) + len(cat_cols))
    assert list(X_proc.columns) == num_cols + cat_cols
    assert list(preprocessor.get_feature_names_out()) == num_cols + cat_cols
    assert list(preprocessor.feature_names_in_) == list(X_pd.columns)
    assert preprocessor.n_features_in_ == X_pd.shape[1]
    for col in num_cols:
        assert X_proc[col].dtype == np.float32
    for col in cat_cols:
        assert isinstance(X_proc[col].dtype, pd.CategoricalDtype)


def test_native_tree_preprocessor_handles_ndarray_reordered_and_missing_cols() -> None:
    """Verifica robustez para Fase 2: ndarray (2D/1D), columnas reordenadas, faltantes y NotFittedError."""
    df_train, df_splits = _make_synthetic_dataset(80)
    joined = df_train.join(df_splits, on=PRIMARY_KEY, how="inner")
    X_pd, num_cols, cat_cols, _ = prepare_feature_matrix(joined, exclude_protected=False)

    pre = NativeTreePreprocessor(num_cols=num_cols, cat_cols=cat_cols)
    with pytest.raises(NotFittedError):
        pre.transform(X_pd)

    X_fit = pre.fit_transform(X_pd)

    # 1. Columnas reordenadas en DataFrame -> salida idéntica
    X_reordered = pre.transform(X_pd[list(reversed(X_pd.columns))])
    pd.testing.assert_frame_equal(X_fit, X_reordered)

    # 2. Entrada np.ndarray 2D (escenario CalibratedClassifierCV / SHAP / DiCE) -> salida idéntica
    X_arr_2d = pre.transform(X_pd.to_numpy())
    pd.testing.assert_frame_equal(X_fit.reset_index(drop=True), X_arr_2d.reset_index(drop=True))

    # 3. Entrada np.ndarray 1D (fila unitaria) -> salida idéntica a la fila 0
    X_arr_1d = pre.transform(X_pd.iloc[0].to_numpy())
    pd.testing.assert_frame_equal(
        X_fit.iloc[[0]].reset_index(drop=True),
        X_arr_1d.reset_index(drop=True),
    )

    # 4. Columna faltante en DataFrame o dimensión errónea en ndarray -> ValueError
    with pytest.raises(ValueError, match="Faltan columnas requeridas"):
        pre.transform(X_pd.drop(columns=[num_cols[0]]))

    with pytest.raises(ValueError, match="Número de columnas incompatible"):
        pre.transform(X_pd.to_numpy()[:, :-1])


def test_numeric_and_categorical_sanitizers_handle_ndarrays_and_pd_na() -> None:
    num_arr = np.array([[1.0, np.inf, pd.NA], [-np.inf, 2.5, None]], dtype=object)
    num_out = NumericSanitizer(dtype="float32").fit_transform(num_arr)
    assert num_out.dtype == np.float32
    assert not np.isinf(num_out).any()
    assert np.isnan(num_out[0, 1]) and np.isnan(num_out[0, 2]) and np.isnan(num_out[1, 0])

    cat_arr = np.array([["A", None], [pd.NA, "B"]], dtype=object)
    cat_out = CategoricalSanitizer().fit_transform(cat_arr)
    assert cat_out[0, 1] == "__MISSING__"
    assert cat_out[1, 0] == "__MISSING__"


def test_prepare_feature_matrix_supports_polars_enum_and_rejects_bad_dtypes() -> None:
    """Verifica soporte de pl.Enum en categóricas y rechazo explícito de tipos no numéricos (M6)."""
    enum_dtype = pl.Enum(["A", "B"])
    df = pl.DataFrame(
        {
            PRIMARY_KEY: pl.Series([1, 2, 3], dtype=pl.Int32),
            TARGET_COL: pl.Series([0, 1, 0], dtype=pl.Int8),
            "APP_ENUM_COL": pl.Series(["A", None, "B"], dtype=enum_dtype),
            "APP_NUM": pl.Series([1.0, 2.0, 3.0], dtype=pl.Float32),
        }
    )
    X_pd, num_cols, cat_cols, _ = prepare_feature_matrix(df, exclude_protected=False)
    assert "APP_ENUM_COL" in cat_cols
    assert "APP_NUM" in num_cols
    assert X_pd["APP_ENUM_COL"].tolist() == ["A", "__MISSING__", "B"]

    df_bad = df.with_columns(pl.Series("APP_DATE", [1, 2, 3]).cast(pl.Date))
    with pytest.raises(TypeError, match="no soportados"):
        prepare_feature_matrix(df_bad, exclude_protected=False)


def test_build_preprocessor_xgb_outputs_float32_and_categorical_dtypes() -> None:
    """Verifica que XGBPreprocessor mantiene float32, category nativo y mapea desconocidas a NaN (A1)."""
    df_train, df_splits = _make_synthetic_dataset(100)
    joined = df_train.join(df_splits, on=PRIMARY_KEY, how="inner")
    X_pd, num_cols, cat_cols, _ = prepare_feature_matrix(joined, exclude_protected=False)

    preprocessor = build_preprocessor("xgb", num_cols, cat_cols)
    X_tr = preprocessor.fit_transform(X_pd.iloc[:80])

    assert isinstance(X_tr, pd.DataFrame)
    assert list(X_tr.columns) == num_cols + cat_cols
    assert list(preprocessor.get_feature_names_out()) == num_cols + cat_cols
    for col in num_cols:
        assert X_tr[col].dtype == np.float32
        assert not np.isinf(X_tr[col].to_numpy()).any()
    for col in cat_cols:
        assert isinstance(X_tr[col].dtype, pd.CategoricalDtype)

    # Categoría no vista en inferencia -> NaN sin romper el dtype Categorical
    X_inf = X_pd.iloc[80:].copy()
    X_inf.iloc[0, X_inf.columns.get_loc("NAME_CONTRACT_TYPE")] = "UNSEEN_XGB_CAT"
    X_inf_proc = preprocessor.transform(X_inf)
    assert pd.isna(X_inf_proc.iloc[0]["NAME_CONTRACT_TYPE"])


def test_run_baseline_experiments_upserts_and_overwrites_metrics(tmp_path: Path) -> None:
    """Ejecuciones parciales hacen upsert por (model, variant); overwrite_metrics=True reinicia el JSON (A4)."""
    df_train, df_splits = _make_synthetic_dataset(300)
    train_path = tmp_path / "application_train.parquet"
    splits_path = tmp_path / "splits.parquet"
    oof_dir = tmp_path / "processed"
    metrics_path = tmp_path / "models" / "baseline_metrics.json"

    df_train.write_parquet(train_path, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")

    run_baseline_experiments(
        train_path=train_path,
        splits_path=splits_path,
        models=("logreg",),
        variants=(False, True),
        oof_dir=oof_dir,
        metrics_path=metrics_path,
        n_jobs=1,
    )
    run_baseline_experiments(
        train_path=train_path,
        splits_path=splits_path,
        models=("lgbm",),
        variants=(False, True),
        oof_dir=oof_dir,
        metrics_path=metrics_path,
        n_jobs=1,
    )

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    keys = {(e["model"], e["variant"]) for e in saved["experiments"]}
    assert keys == {
        ("logreg", "with_protected"),
        ("logreg", "without_protected"),
        ("lgbm", "with_protected"),
        ("lgbm", "without_protected"),
    }

    run_baseline_experiments(
        train_path=train_path,
        splits_path=splits_path,
        models=("logreg",),
        variants=(False,),
        oof_dir=oof_dir,
        metrics_path=metrics_path,
        overwrite_metrics=True,
        n_jobs=1,
    )
    overwritten = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(overwritten["experiments"]) == 1
    assert overwritten["experiments"][0]["model"] == "logreg"


def test_upsert_metrics_json_raises_on_conflicting_input_path(tmp_path: Path) -> None:
    """Bloquea upsert sobre un JSON cuyo input_path difiere salvo que overwrite=True."""
    metrics_path = tmp_path / "v1_metrics.json"
    upsert_metrics_json(
        metrics_path=metrics_path,
        new_experiments=[{"model": "lgbm", "variant": "with_protected", "oof_roc_auc": 0.77}],
        metadata={"tag": "v1", "input_path": "data/processed/features_rol1.parquet"},
        overwrite=False,
    )

    with pytest.raises(ValueError, match="Conflicto de input_path"):
        upsert_metrics_json(
            metrics_path=metrics_path,
            new_experiments=[{"model": "xgb", "variant": "with_protected", "oof_roc_auc": 0.78}],
            metadata={"tag": "v1", "input_path": "data/processed/master_table.parquet"},
            overwrite=False,
        )

    overwritten = upsert_metrics_json(
        metrics_path=metrics_path,
        new_experiments=[{"model": "xgb", "variant": "with_protected", "oof_roc_auc": 0.78}],
        metadata={"tag": "v1", "input_path": "data/processed/master_table.parquet"},
        overwrite=True,
    )
    assert overwritten["input_path"] == "data/processed/master_table.parquet"
    assert len(overwritten["experiments"]) == 1


def test_upsert_metrics_json_replaces_same_key_and_serializes_numpy_and_path(
    tmp_path: Path,
) -> None:
    metrics_path = tmp_path / "m.json"
    upsert_metrics_json(
        metrics_path,
        [{"model": "lgbm", "variant": "with_protected", "oof_roc_auc": 0.7}],
        metadata={"tag": "v1"},
    )
    payload = upsert_metrics_json(
        metrics_path,
        [
            {
                "model": "lgbm",
                "variant": "with_protected",
                "oof_roc_auc": 0.8,
                "n": np.int64(3),
                "p": Path("a") / "b.parquet",
            },
            {"model": "xgb", "variant": "with_protected"},
        ],
        metadata={"tag": "v1"},
    )
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["experiments"][0]["oof_roc_auc"] == 0.8
    assert [(e["model"], e["variant"]) for e in saved["experiments"]] == [
        ("lgbm", "with_protected"),
        ("xgb", "with_protected"),
    ]
    assert saved["experiments"][0]["n"] == 3
    assert saved["experiments"][0]["p"] == "a/b.parquet"
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]


def test_upsert_metrics_json_blocks_replacing_holdout_without_overwrite(tmp_path: Path) -> None:
    metrics_path = tmp_path / "m.json"
    frozen = {"model": "lgbm", "variant": "with_protected", "holdout": {"roc_auc": 0.75}}
    upsert_metrics_json(metrics_path, [frozen], metadata={"tag": "v1"})

    with pytest.raises(ValueError, match="holdout"):
        upsert_metrics_json(
            metrics_path,
            [{"model": "lgbm", "variant": "with_protected", "oof_roc_auc": 0.9}],
            metadata={"tag": "v1"},
        )
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["experiments"] == [frozen]

    payload = upsert_metrics_json(
        metrics_path,
        [{"model": "lgbm", "variant": "with_protected", "oof_roc_auc": 0.9}],
        metadata={"tag": "v1"},
        overwrite=True,
    )
    assert "holdout" not in payload["experiments"][0]


def test_upsert_metrics_json_conflicts_on_splits_sha256_and_tolerates_missing_input_path(
    tmp_path: Path,
) -> None:
    metrics_path = tmp_path / "m.json"
    upsert_metrics_json(
        metrics_path,
        [{"model": "lgbm", "variant": "with_protected"}],
        metadata={"tag": "v1", "splits_sha256": "aaa"},
    )
    with pytest.raises(ValueError, match="Conflicto de splits_sha256"):
        upsert_metrics_json(
            metrics_path,
            [{"model": "xgb", "variant": "with_protected"}],
            metadata={"tag": "v1", "splits_sha256": "bbb"},
        )

    # JSON previo sin input_path: no hay conflicto
    payload = upsert_metrics_json(
        metrics_path,
        [{"model": "xgb", "variant": "with_protected"}],
        metadata={"tag": "v1", "input_path": "x.parquet", "splits_sha256": "aaa"},
    )
    assert len(payload["experiments"]) == 2
def test_format_artifact_path_relativizes_paths_inside_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_dir = tmp_path / "repo"
    inside_file = repo_dir / "data" / "processed" / "oof_test.parquet"
    outside_file = tmp_path / "external" / "oof_test.parquet"

    monkeypatch.setattr(baseline_mod, "REPO_ROOT", repo_dir)

    assert format_artifact_path(inside_file) == "data/processed/oof_test.parquet"
    assert format_artifact_path(outside_file) == outside_file.as_posix()


def test_run_baseline_experiments_serializes_relative_posix_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df_train, df_splits = _make_synthetic_dataset(200)
    train_path = tmp_path / "data" / "interim" / "application_train.parquet"
    splits_path = tmp_path / "data" / "processed" / "splits.parquet"
    oof_dir = tmp_path / "data" / "processed"
    metrics_path = tmp_path / "models" / "baseline_metrics.json"
    train_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    df_train.write_parquet(train_path, compression="zstd")
    df_splits.write_parquet(splits_path, compression="zstd")
    monkeypatch.setattr(baseline_mod, "REPO_ROOT", tmp_path)

    run_baseline_experiments(
        train_path=train_path,
        splits_path=splits_path,
        models=("logreg",),
        variants=(False,),
        oof_dir=oof_dir,
        metrics_path=metrics_path,
        n_jobs=1,
    )

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["input_path"] == "data/interim/application_train.parquet"
    exp = saved["experiments"][0]
    assert exp["train_path"] == "data/interim/application_train.parquet"
    assert exp["oof_path"] == "data/processed/oof_baseline_logreg_with_protected.parquet"


@pytest.mark.parametrize("model_type", ["logreg", "lgbm"])
def test_train_baseline_cv_handles_numeric_only_and_all_nan_column(model_type: str) -> None:
    """Pipeline sin columnas categóricas y con una columna 100 % NaN no debe fallar."""
    df_train, df_splits = _make_synthetic_dataset(300)
    df_num_only = df_train.drop(
        ["CODE_GENDER", "NAME_CONTRACT_TYPE", "APP_MACRO_SECTOR"]
    ).with_columns(pl.lit(None, dtype=pl.Float32).alias("APP_ALL_NAN"))

    oof_df, metrics = train_baseline_cv(
        df_num_only,
        df_splits,
        model_type=model_type,
        exclude_protected=False,
        n_jobs=1,
    )
    assert oof_df["y_pred_proba"].null_count() == 0
    assert metrics["oof_roc_auc"] > 0.65


def test_parse_args_accepts_cli_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["baseline"])
    defaults = parse_args()
    assert defaults.model == "logreg"
    assert defaults.variant == "with_protected"
    assert defaults.overwrite_metrics is False

    monkeypatch.setattr(
        sys,
        "argv",
        ["baseline", "--model", "all", "--variant", "without_protected", "--overwrite-metrics"],
    )
    args = parse_args()
    assert args.model == "all"
    assert args.variant == "without_protected"
    assert args.overwrite_metrics is True
