"""Modelo Baseline sin leakage sobre application_train.parquet (T02 / ADR-001).

Evalúa exclusivamente sobre split == 'train' usando los 5 folds fijos de splits.parquet
(el Hold-out Test 20 % nunca se toca en esta fase). Incluye soporte opcional mediante
--variant para exclusión de columnas sensibles una vez se cierre ADR-003 con Rol 3 (T14).

Uso desde la raíz del repositorio:
    python -m src.baseline --model logreg
    python -m src.baseline --model lgbm
    python -m src.baseline --model all
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import tempfile
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.contracts import PRIMARY_KEY, REQUIRED_AUDIT_COLS_ROL1, TARGET_COL
from src.splits import DEFAULT_SPLITS_PATH, DEFAULT_TRAIN_PATH, validate_splits_dataframe

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS_PATH = Path("models/baseline_metrics.json")
DEFAULT_OOF_DIR = Path("data/processed")
DEFAULT_RANDOM_STATE = 42
MISSING_CATEGORY_TOKEN = "__MISSING__"

ModelType = Literal["logreg", "lgbm"]
PreprocessorType = Literal["logreg", "tree", "xgb"]

logger = logging.getLogger(__name__)


def _to_float_array(
    X: pd.DataFrame | np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    """Convierte DataFrame/ndarray (incluidos dtypes object con pd.NA) a float sanitizando ±inf."""
    if isinstance(X, pd.DataFrame):
        has_object = any(pd.api.types.is_object_dtype(dt) for dt in X.dtypes)
        if not has_object:
            arr = X.to_numpy(dtype=dtype, na_value=np.nan, copy=True)
        else:
            raw_obj = X.to_numpy(dtype=object, copy=True)
            mask = pd.isna(raw_obj)
            if mask.any():
                raw_obj[mask] = np.nan
            arr = raw_obj.astype(dtype, copy=False)
    else:
        raw = np.asarray(X)
        if raw.dtype == object:
            raw_obj = raw.copy()
            mask = pd.isna(raw_obj)
            if mask.any():
                raw_obj[mask] = np.nan
            arr = raw_obj.astype(dtype, copy=False)
        else:
            arr = np.array(raw, dtype=dtype, copy=True)

    if arr.size > 0:
        inf_mask = np.isinf(arr)
        if inf_mask.any():
            arr[inf_mask] = np.nan
    return arr


class NumericSanitizer(BaseEstimator, TransformerMixin):
    """Convierte columnas numéricas/booleanas/nullables a float32 y reemplaza ±inf por NaN."""

    def __init__(self, dtype: str = "float32") -> None:
        self.dtype = dtype

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> NumericSanitizer:
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return _to_float_array(X, np.dtype(self.dtype))

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        if input_features is None:
            raise ValueError("input_features es requerido para get_feature_names_out.")
        return np.asarray(input_features, dtype=object)


class CategoricalSanitizer(BaseEstimator, TransformerMixin):
    """Normaliza categóricas (object/string/Categorical) a object sin nulos ('__MISSING__')."""

    def __init__(self, missing_token: str = MISSING_CATEGORY_TOKEN) -> None:
        self.missing_token = missing_token

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> CategoricalSanitizer:
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if X.shape[1] == 0:
                return np.empty((len(X), 0), dtype=object)
            cols = []
            for i in range(X.shape[1]):
                arr = X.iloc[:, i].astype("object").to_numpy(copy=True)
                mask = pd.isna(arr)
                if mask.any():
                    arr[mask] = self.missing_token
                cols.append(arr)
            return np.column_stack(cols)

        arr = np.asarray(X, dtype=object).copy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        mask = pd.isna(arr)
        if mask.any():
            arr[mask] = self.missing_token
        return arr

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        if input_features is None:
            raise ValueError("input_features es requerido para get_feature_names_out.")
        return np.asarray(input_features, dtype=object)


class NativeTreePreprocessor(BaseEstimator, TransformerMixin):
    """Preprocesador nativo vectorizado para LightGBM y XGBoost (float32 + category).

    Acepta tanto pd.DataFrame como np.ndarray (compatibilidad con CalibratedClassifierCV,
    SHAP y wrappers contrafactuales DiCE en Fase 2) preservando nombres exactos de salida.

    Un np.ndarray en transform() debe respetar el orden de columnas
    list(self.feature_names_in_) (el de fit). Las categorías no vistas durante fit se
    mapean a NaN.
    """

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        missing_token: str = MISSING_CATEGORY_TOKEN,
    ) -> None:
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.missing_token = missing_token

    def _coerce_input_dataframe(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        is_fit: bool,
    ) -> pd.DataFrame:
        expected_cols = list(self.num_cols) + list(self.cat_cols)
        if isinstance(X, pd.DataFrame):
            missing = [c for c in expected_cols if c not in X.columns]
            if missing:
                raise ValueError(
                    f"Faltan columnas requeridas en NativeTreePreprocessor: {missing[:10]}"
                )
            return X

        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(
                f"NativeTreePreprocessor esperaba una matriz 2D (recibido ndim={arr.ndim})."
            )

        if (
            not is_fit
            and hasattr(self, "feature_names_in_")
            and arr.shape[1] == len(self.feature_names_in_)
        ):
            col_names = list(self.feature_names_in_)
        elif arr.shape[1] == len(expected_cols):
            col_names = expected_cols
        else:
            raise ValueError(
                f"Número de columnas incompatible en ndarray: recibido {arr.shape[1]}, "
                f"esperado {len(expected_cols)}."
            )
        return pd.DataFrame(arr, columns=col_names)

    def _normalize_cat_series(self, series: pd.Series) -> pd.Series:
        """Normaliza una serie categórica/string/object a string sin nulos de forma vectorizada."""
        if isinstance(series.dtype, pd.StringDtype):
            s = series
        elif isinstance(series.dtype, pd.CategoricalDtype):
            s = series.astype("string")
        else:
            try:
                s = series.astype("string")
            except (TypeError, ValueError):
                mask = pd.isna(series)
                s = series.astype(str).mask(mask, pd.NA).astype("string")
        return s.fillna(self.missing_token)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: object = None,
    ) -> NativeTreePreprocessor:
        X_df = self._coerce_input_dataframe(X, is_fit=True)
        self.num_cols_ = list(self.num_cols)
        self.cat_cols_ = list(self.cat_cols)
        self.n_features_in_ = int(X_df.shape[1])
        self.feature_names_in_ = np.asarray(list(X_df.columns), dtype=object)

        self.categories_: dict[str, list[str]] = {}
        for col in self.cat_cols_:
            vals = self._normalize_cat_series(X_df[col])
            self.categories_[col] = sorted(vals.unique().tolist())
        self.feature_names_out_ = np.asarray(
            self.num_cols_ + self.cat_cols_, dtype=object
        )
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        check_is_fitted(
            self,
            ("num_cols_", "cat_cols_", "categories_", "feature_names_out_"),
        )
        X_df = self._coerce_input_dataframe(X, is_fit=False)
        n_rows = len(X_df)

        if self.num_cols_:
            num_arr = _to_float_array(X_df[self.num_cols_], np.dtype(np.float32))
            out_df = pd.DataFrame(num_arr, columns=self.num_cols_)
        else:
            out_df = pd.DataFrame(index=range(n_rows))

        if self.cat_cols_:
            cat_data: dict[str, pd.Categorical] = {}
            for col in self.cat_cols_:
                vals = self._normalize_cat_series(X_df[col])
                cats = self.categories_[col]
                codes = pd.Index(cats, dtype=vals.dtype).get_indexer(vals)
                cat_data[col] = pd.Categorical.from_codes(codes, categories=cats)
            cat_df = pd.DataFrame(cat_data)
            out_df = pd.concat([out_df, cat_df], axis=1) if self.num_cols_ else cat_df

        out_df.index = X_df.index
        return out_df

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        check_is_fitted(self, ("feature_names_out_",))
        return self.feature_names_out_


# Alias de compatibilidad hacia atrás
XGBPreprocessor = NativeTreePreprocessor


def extract_binary_target(df: pl.DataFrame) -> np.ndarray:
    """Valida y extrae TARGET binario {0, 1} en int8 sin corrupción silenciosa de nulos."""
    if TARGET_COL not in df.columns:
        raise ValueError(f"El dataset no contiene la columna objetivo '{TARGET_COL}'.")

    target_series = df[TARGET_COL]
    if not target_series.dtype.is_integer():
        raise ValueError(
            f"'{TARGET_COL}' debe ser entero binario (recibido: {target_series.dtype})."
        )
    n_nulls = target_series.null_count()
    if n_nulls > 0:
        raise ValueError(f"'{TARGET_COL}' contiene {n_nulls} valores nulos.")

    invalid_values = set(target_series.unique().to_list()) - {0, 1}
    if invalid_values:
        raise ValueError(
            f"'{TARGET_COL}' contiene valores fuera de {{0, 1}}: {sorted(invalid_values)}."
        )
    return target_series.to_numpy().astype(np.int8)


def prepare_feature_matrix(
    df_polars: pl.DataFrame,
    exclude_protected: bool,
    protected_cols: tuple[str, ...] = REQUIRED_AUDIT_COLS_ROL1,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Prepara X en Polars (operaciones fila a fila, sin fuga) y separa tipos para sklearn."""
    meta_cols = {PRIMARY_KEY, TARGET_COL, "split", "fold"}
    dropped_protected = (
        [c for c in protected_cols if c in df_polars.columns]
        if exclude_protected
        else []
    )
    feature_cols = [
        c for c in df_polars.columns if c not in meta_cols and c not in dropped_protected
    ]
    if not feature_cols:
        raise ValueError("No quedan columnas predictoras tras filtrar metadatos y protegidas.")

    df_x = df_polars.select(feature_cols)

    # Normalización elemento a elemento (cero data leakage, idempotente con el Pipeline):
    # - ±inf -> null en flotantes
    # - booleanos -> int8
    # - nulos en texto/categóricas/Enum -> MISSING_CATEGORY_TOKEN
    float_cols = [c for c, dt in df_x.schema.items() if dt.is_float()]
    bool_cols = [c for c, dt in df_x.schema.items() if dt == pl.Boolean]
    cat_cols = [
        c
        for c, dt in df_x.schema.items()
        if dt in (pl.String, pl.Categorical) or isinstance(dt, pl.Enum)
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    unsupported = [
        f"{c}:{df_x.schema[c]}"
        for c in num_cols
        if not df_x.schema[c].is_numeric() and df_x.schema[c] != pl.Boolean
    ]
    if unsupported:
        raise TypeError(
            f"Tipos de columna no soportados en prepare_feature_matrix: {unsupported[:5]}"
        )

    transforms: list[pl.Expr] = []
    for col in float_cols:
        transforms.append(
            pl.when(pl.col(col).is_infinite())
            .then(None)
            .otherwise(pl.col(col))
            .alias(col)
        )
    for col in bool_cols:
        transforms.append(pl.col(col).cast(pl.Int8).alias(col))
    for col in cat_cols:
        transforms.append(
            pl.col(col).cast(pl.String).fill_null(MISSING_CATEGORY_TOKEN).alias(col)
        )

    if transforms:
        df_x = df_x.with_columns(transforms)

    X_pd = df_x.to_pandas()
    for col in cat_cols:
        if not isinstance(X_pd[col].dtype, pd.StringDtype):
            X_pd[col] = X_pd[col].astype("string")

    return X_pd, num_cols, cat_cols, dropped_protected


# Alias de compatibilidad por si algún notebook/test previo importa el nombre privado
_prepare_feature_matrix = prepare_feature_matrix


def build_preprocessor(
    model_type: ModelType | PreprocessorType,
    num_cols: list[str],
    cat_cols: list[str],
) -> ColumnTransformer | NativeTreePreprocessor:
    """Construye el preprocesador (con sanitización fila a fila y salida float32)."""
    if model_type in ("lgbm", "tree", "xgb"):
        return NativeTreePreprocessor(num_cols=num_cols, cat_cols=cat_cols)

    if model_type != "logreg":
        raise ValueError(f"model_type no soportado: {model_type}")

    transformers: list[tuple[str, object, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("sanitize", NumericSanitizer(dtype="float32")),
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median",
                                keep_empty_features=True,
                            ),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("sanitize", CategoricalSanitizer()),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=True,
                                dtype=np.float32,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


_build_preprocessor = build_preprocessor


def join_with_splits(df_data: pl.DataFrame, df_splits: pl.DataFrame) -> pl.DataFrame:
    """Une de forma estricta 1:1 un dataset completo con splits.parquet."""
    split_errors = validate_splits_dataframe(df_splits, n_splits=None)
    if split_errors:
        raise ValueError(
            "splits.parquet no es válido:\n  - " + "\n  - ".join(split_errors)
        )

    if PRIMARY_KEY not in df_data.columns:
        raise ValueError(f"El dataset no contiene la clave primaria '{PRIMARY_KEY}'.")

    if not df_data[PRIMARY_KEY].dtype.is_integer():
        raise ValueError(
            f"'{PRIMARY_KEY}' debe ser de tipo entero en el dataset de entrada "
            f"(recibido: {df_data[PRIMARY_KEY].dtype})."
        )

    conflicting_cols = [c for c in ("split", "fold") if c in df_data.columns]
    if conflicting_cols:
        raise ValueError(
            f"El dataset ya contiene columnas reservadas de partición: {conflicting_cols}."
        )

    if df_data[PRIMARY_KEY].null_count() > 0:
        raise ValueError(f"'{PRIMARY_KEY}' contiene nulos en el dataset de entrada.")
    if df_data[PRIMARY_KEY].n_unique() != df_data.height:
        raise ValueError(f"'{PRIMARY_KEY}' contiene duplicados en el dataset de entrada.")

    pk_dtype = df_splits.schema[PRIMARY_KEY]
    df_norm = (
        df_data
        if df_data.schema[PRIMARY_KEY] == pk_dtype
        else df_data.with_columns(pl.col(PRIMARY_KEY).cast(pk_dtype))
    )
    joined = df_norm.join(df_splits, on=PRIMARY_KEY, how="inner", validate="1:1")
    if joined.height != df_data.height or joined.height != df_splits.height:
        raise ValueError(
            f"Desajuste 1:1 al cruzar dataset ({df_data.height} filas) con splits "
            f"({df_splits.height} filas): resultado inner={joined.height}."
        )
    return joined


def _baseline_model_params(
    model_type: ModelType,
    random_state: int,
) -> dict:
    """Devuelve los hiperparámetros reproducibles del modelo Baseline para trazabilidad."""
    if model_type == "logreg":
        return {
            "alpha": 1.0,
            "max_iter": 1000,
            "random_state": int(random_state),
        }
    return {
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample_for_bin": 200_000,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "subsample_freq": 1,
        "force_col_wise": True,
        "early_stopping_rounds": 50,
        "eval_metric": "auc",
        "random_state": int(random_state),
    }


def train_baseline_cv(
    df_train: pl.DataFrame,
    df_splits: pl.DataFrame,
    model_type: ModelType = "logreg",
    exclude_protected: bool = False,
    protected_cols: tuple[str, ...] = REQUIRED_AUDIT_COLS_ROL1,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
) -> tuple[pl.DataFrame, dict]:
    """Entrena el Baseline en CV de 5 folds estrictamente sobre split == 'train'."""
    joined = join_with_splits(df_train, df_splits)

    # Aislamiento estricto del Hold-out Test (20 %)
    cv_df = joined.filter(pl.col("split") == "train").sort(PRIMARY_KEY)
    del joined
    if cv_df.height == 0:
        raise ValueError("No hay filas con split == 'train'.")

    X_pd, num_cols, cat_cols, dropped_protected = prepare_feature_matrix(
        cv_df,
        exclude_protected=exclude_protected,
        protected_cols=protected_cols,
    )
    y = extract_binary_target(cv_df)
    folds = cv_df["fold"].to_numpy()
    cv_ids = cv_df[PRIMARY_KEY].cast(pl.Int32)
    cv_folds_col = cv_df["fold"].cast(pl.Int8)
    cv_target_col = cv_df[TARGET_COL].cast(pl.Int8)
    del cv_df
    unique_folds = sorted(int(f) for f in np.unique(folds))

    oof_preds = np.full(len(y), np.nan, dtype=np.float64)
    fold_metrics: list[dict] = []
    best_iterations: list[int] = []

    for fold_idx in unique_folds:
        va_mask = folds == fold_idx
        tr_mask = ~va_mask

        X_tr, y_tr = X_pd.iloc[tr_mask], y[tr_mask]
        X_va, y_va = X_pd.iloc[va_mask], y[va_mask]

        preprocessor = build_preprocessor(model_type, num_cols, cat_cols)
        X_tr_proc = preprocessor.fit_transform(X_tr)
        X_va_proc = preprocessor.transform(X_va)

        if model_type == "logreg":
            clf = LogisticRegression(
                alpha=1.0,
                max_iter=1000,
                random_state=random_state,
            )
            clf.fit(X_tr_proc, y_tr)
            va_proba = clf.predict_proba(X_va_proc)[:, 1]
            best_iter = None
        else:
            clf = lgb.LGBMClassifier(
                n_estimators=1000,
                learning_rate=0.05,
                num_leaves=31,
                subsample_for_bin=200_000,
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                force_col_wise=True,
                random_state=random_state + fold_idx,
                n_jobs=n_jobs,
                verbose=-1,
            )
            clf.fit(
                X_tr_proc,
                y_tr,
                eval_X=X_va_proc,
                eval_y=y_va,
                eval_metric="auc",
                categorical_feature="auto",
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            va_proba = clf.predict_proba(X_va_proc)[:, 1]
            best_iter = (
                int(clf.best_iteration_) if clf.best_iteration_ else int(clf.n_estimators)
            )
            best_iterations.append(best_iter)

        oof_preds[va_mask] = va_proba

        fold_record = {
            "fold": fold_idx,
            "n_val": int(va_mask.sum()),
            "roc_auc": round(float(roc_auc_score(y_va, va_proba)), 5),
            "pr_auc": round(float(average_precision_score(y_va, va_proba)), 5),
            "brier_score": round(float(brier_score_loss(y_va, va_proba)), 5),
        }
        if best_iter is not None:
            fold_record["best_iteration"] = best_iter
        fold_metrics.append(fold_record)

        logger.info(
            "  [%s | excl_prot=%s] Fold %d -> ROC-AUC=%.5f | PR-AUC=%.5f | Brier=%.5f",
            model_type,
            exclude_protected,
            fold_idx,
            fold_record["roc_auc"],
            fold_record["pr_auc"],
            fold_record["brier_score"],
        )

        del X_tr, y_tr, X_va, y_va, preprocessor, X_tr_proc, X_va_proc, clf
        gc.collect()

    if np.isnan(oof_preds).any():
        raise RuntimeError("Quedaron filas sin predicción OOF tras completar el CV.")

    variant_name = "without_protected" if exclude_protected else "with_protected"
    metrics: dict = {
        "model": model_type,
        "variant": variant_name,
        "exclude_protected": exclude_protected,
        "dropped_protected_cols": dropped_protected,
        "random_state": int(random_state),
        "params": _baseline_model_params(model_type, random_state),
        "n_train_cv_rows": int(len(y)),
        "n_features": int(X_pd.shape[1]),
        "n_folds": len(unique_folds),
        "oof_roc_auc": round(float(roc_auc_score(y, oof_preds)), 5),
        "oof_pr_auc": round(float(average_precision_score(y, oof_preds)), 5),
        "oof_brier_score": round(float(brier_score_loss(y, oof_preds)), 5),
        "mean_fold_roc_auc": round(float(np.mean([m["roc_auc"] for m in fold_metrics])), 5),
        "std_fold_roc_auc": round(float(np.std([m["roc_auc"] for m in fold_metrics])), 5),
        "folds": fold_metrics,
    }
    if best_iterations:
        metrics["mean_best_iteration"] = int(round(float(np.mean(best_iterations))))

    del X_pd, y
    gc.collect()

    oof_df = pl.DataFrame(
        {
            PRIMARY_KEY: cv_ids,
            "fold": cv_folds_col,
            TARGET_COL: cv_target_col,
            "y_pred_proba": pl.Series(oof_preds.astype(np.float32), dtype=pl.Float32),
        }
    )

    return oof_df, metrics


def format_artifact_path(path: Path, root: Path | None = None) -> str:
    """Serializa rutas dentro del repositorio como relativas POSIX portables."""
    resolved_root = (REPO_ROOT if root is None else root).resolve()
    try:
        return path.resolve().relative_to(resolved_root).as_posix()
    except ValueError:
        return path.as_posix()


def compute_file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Calcula el SHA-256 de un fichero leyéndolo por bloques."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_library_versions() -> dict[str, str]:
    """Versiones instaladas de las librerías que determinan la reproducibilidad."""
    packages = {
        "sklearn": "scikit-learn",
        "lightgbm": "lightgbm",
        "xgboost": "xgboost",
        "polars": "polars",
        "pandas": "pandas",
    }
    return {name: importlib_metadata.version(dist) for name, dist in packages.items()}


def _json_default(obj: object) -> object:
    """Serializa tipos NumPy escalares y Path en json.dumps."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Objeto de tipo {type(obj).__name__} no serializable a JSON.")


def upsert_metrics_json(
    metrics_path: Path,
    new_experiments: list[dict],
    metadata: dict | None = None,
    overwrite: bool = False,
) -> dict:
    """Guarda métricas (escritura atómica) haciendo upsert por (model, variant).

    Con overwrite=False lanza ValueError si hay conflicto de input_path o splits_sha256, o si
    se intenta reemplazar un experimento previo que ya contiene la evaluación "holdout".
    """
    merged_experiments: list[dict] = []
    if not overwrite and metrics_path.exists():
        prev_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        for field in ("input_path", "splits_sha256"):
            if (
                metadata
                and metadata.get(field)
                and prev_payload.get(field)
                and prev_payload.get(field) != metadata[field]
            ):
                raise ValueError(
                    f"Conflicto de {field} al hacer upsert en {metrics_path}: "
                    f"previo='{prev_payload.get(field)}' vs nuevo='{metadata[field]}'. "
                    "Usa --overwrite-metrics o un --tag distinto para evitar mezclar datasets."
                )
        merged_experiments = list(prev_payload.get("experiments", []))

    index_by_key = {
        (exp.get("model"), exp.get("variant")): idx
        for idx, exp in enumerate(merged_experiments)
    }
    for exp in new_experiments:
        key = (exp.get("model"), exp.get("variant"))
        if key in index_by_key:
            if not overwrite and "holdout" in merged_experiments[index_by_key[key]]:
                raise ValueError(
                    f"El experimento {key} ya contiene evaluación 'holdout' en {metrics_path}; "
                    "no se puede reemplazar sin --overwrite-metrics."
                )
            merged_experiments[index_by_key[key]] = exp
        else:
            index_by_key[key] = len(merged_experiments)
            merged_experiments.append(exp)

    payload: dict = dict(metadata or {})
    payload["experiments"] = merged_experiments
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n"

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=metrics_path.parent, prefix=f".{metrics_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, metrics_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return payload


def run_baseline_experiments(
    train_path: Path = DEFAULT_TRAIN_PATH,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    models: tuple[ModelType, ...] = ("logreg",),
    variants: tuple[bool, ...] = (False,),
    oof_dir: Path = DEFAULT_OOF_DIR,
    oof_prefix: str = "oof_baseline",
    metrics_path: Path = DEFAULT_METRICS_PATH,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
    overwrite_metrics: bool = False,
    protected_cols: tuple[str, ...] = REQUIRED_AUDIT_COLS_ROL1,
) -> list[dict]:
    """Ejecuta la batería de experimentos Baseline y guarda OOF + métricas JSON."""
    if not train_path.exists():
        raise FileNotFoundError(
            f"No existe {train_path}. Ejecuta primero: python scripts/convert_csv_to_parquet.py"
        )
    if not splits_path.exists():
        raise FileNotFoundError(
            f"No existe {splits_path}. Ejecuta primero: python -m src.splits"
        )

    logger.info("Cargando %s y %s con Polars...", train_path, splits_path)
    df_train = pl.read_parquet(train_path)
    df_splits = pl.read_parquet(splits_path)

    oof_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    rel_train_path = format_artifact_path(train_path)
    rel_splits_path = format_artifact_path(splits_path)
    splits_sha256 = compute_file_sha256(splits_path)
    library_versions = get_library_versions()

    results: list[dict] = []
    for model_type in models:
        for exclude_protected in variants:
            label = "without_protected" if exclude_protected else "with_protected"
            logger.info("Iniciando Baseline -> model=%s | variant=%s", model_type, label)

            oof_df, metrics = train_baseline_cv(
                df_train=df_train,
                df_splits=df_splits,
                model_type=model_type,
                exclude_protected=exclude_protected,
                protected_cols=protected_cols,
                random_state=random_state,
                n_jobs=n_jobs,
            )

            oof_path = oof_dir / f"{oof_prefix}_{model_type}_{label}.parquet"
            oof_df.write_parquet(oof_path, compression="zstd", compression_level=3)
            metrics["train_path"] = rel_train_path
            metrics["splits_path"] = rel_splits_path
            metrics["splits_sha256"] = splits_sha256
            metrics["library_versions"] = library_versions
            metrics["oof_path"] = format_artifact_path(oof_path)
            results.append(metrics)

            logger.info(
                "RESUMEN [%s | %s] -> OOF ROC-AUC=%.5f | PR-AUC=%.5f | Brier=%.5f | guardado en %s",
                model_type,
                label,
                metrics["oof_roc_auc"],
                metrics["oof_pr_auc"],
                metrics["oof_brier_score"],
                oof_path,
            )
            del oof_df
            gc.collect()

    upsert_metrics_json(
        metrics_path=metrics_path,
        new_experiments=results,
        metadata={
            "input_path": rel_train_path,
            "splits_path": rel_splits_path,
            "splits_sha256": splits_sha256,
            "library_versions": library_versions,
        },
        overwrite=overwrite_metrics,
    )
    logger.info("Métricas guardadas en %s", metrics_path)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena el Baseline T02 en StratifiedKFold(5) sin tocar el Hold-out Test."
    )
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument(
        "--model",
        choices=("logreg", "lgbm", "all"),
        default="logreg",
        help="Tipo de modelo baseline a ejecutar (por defecto: logreg).",
    )
    parser.add_argument(
        "--variant",
        choices=("with_protected", "without_protected", "both"),
        default="with_protected",
        help="Variante respecto a atributos sensibles (ADR-003 pendiente de consenso; por defecto: with_protected).",
    )
    parser.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF_DIR)
    parser.add_argument("--oof-prefix", type=str, default="oof_baseline")
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--overwrite-metrics",
        action="store_true",
        help="Sobrescribe por completo baseline_metrics.json en lugar de hacer upsert.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    models: tuple[ModelType, ...] = (
        ("logreg", "lgbm") if args.model == "all" else (args.model,)
    )
    variants_map: dict[str, tuple[bool, ...]] = {
        "with_protected": (False,),
        "without_protected": (True,),
        "both": (False, True),
    }
    run_baseline_experiments(
        train_path=args.train_path,
        splits_path=args.splits_path,
        models=models,
        variants=variants_map[args.variant],
        oof_dir=args.oof_dir,
        oof_prefix=args.oof_prefix,
        metrics_path=args.metrics_path,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        overwrite_metrics=args.overwrite_metrics,
    )


if __name__ == "__main__":
    main()
