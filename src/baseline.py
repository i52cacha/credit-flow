"""Modelo Baseline sin leakage sobre application_train.parquet (T02 / ADR-001 / ADR-003).

Evalúa exclusivamente sobre split == 'train' usando los 5 folds fijos de splits.parquet
(el Hold-out Test 20 % nunca se toca en esta fase). Soporta comparativa con y sin
atributos protegidos (PROTECTED_MODEL_EXCLUSION_COLS en src/contracts.py) conforme a ADR-003 (Opción B).

Uso desde la raíz del repositorio:
    python -m src.baseline --model logreg --variant both
    python -m src.baseline --model lgbm --variant both
    python -m src.baseline --model all --variant both
"""

from __future__ import annotations

import argparse
import json
import logging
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

from src.contracts import PRIMARY_KEY, PROTECTED_MODEL_EXCLUSION_COLS, TARGET_COL
from src.splits import DEFAULT_SPLITS_PATH, DEFAULT_TRAIN_PATH, validate_splits_dataframe

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS_PATH = Path("models/baseline_metrics.json")
DEFAULT_OOF_DIR = Path("data/processed")
DEFAULT_RANDOM_STATE = 42
MISSING_CATEGORY_TOKEN = "__MISSING__"

ModelType = Literal["logreg", "lgbm"]
PreprocessorType = Literal["logreg", "tree", "xgb"]

logger = logging.getLogger(__name__)


class NumericSanitizer(BaseEstimator, TransformerMixin):
    """Convierte columnas numéricas/booleanas/nullables a float32 y reemplaza ±inf por NaN."""

    def __init__(self, dtype: str = "float32") -> None:
        self.dtype = dtype

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> NumericSanitizer:
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        target_dtype = np.dtype(self.dtype)
        if isinstance(X, pd.DataFrame):
            arr = X.to_numpy(dtype=target_dtype, na_value=np.nan, copy=True)
        else:
            raw = np.asarray(X)
            if raw.dtype == object:
                arr = pd.DataFrame(raw).to_numpy(
                    dtype=target_dtype, na_value=np.nan, copy=True
                )
            else:
                arr = np.array(raw, dtype=target_dtype, copy=True)

        if arr.size > 0 and np.isinf(arr).any():
            arr[np.isinf(arr)] = np.nan
        return arr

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
    """Preprocesador nativo vectorizado para LightGBM y XGBoost (float32 + category)."""

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        missing_token: str = MISSING_CATEGORY_TOKEN,
    ) -> None:
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.missing_token = missing_token

    def _normalize_cat_series(self, series: pd.Series) -> pd.Series:
        """Normaliza una serie categórica/string/object a string sin nulos de forma vectorizada."""
        if isinstance(series.dtype, pd.CategoricalDtype) or (
            pd.api.types.is_string_dtype(series.dtype)
            and not pd.api.types.is_object_dtype(series.dtype)
        ):
            s = series.astype("string")
        else:
            try:
                s = series.astype("string")
            except (TypeError, ValueError):
                mask = pd.isna(series)
                s = series.astype(str).mask(mask, pd.NA).astype("string")
        return s.fillna(self.missing_token)

    def fit(self, X: pd.DataFrame, y: object = None) -> NativeTreePreprocessor:
        self.num_cols_ = list(self.num_cols)
        self.cat_cols_ = list(self.cat_cols)
        self.categories_: dict[str, list[str]] = {}
        for col in self.cat_cols_:
            vals = self._normalize_cat_series(X[col])
            self.categories_[col] = sorted(vals.unique().tolist())
        self.feature_names_out_ = np.asarray(
            self.num_cols_ + self.cat_cols_, dtype=object
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols_data: dict[str, object] = {}
        if self.num_cols_:
            num_arr = X[self.num_cols_].to_numpy(
                dtype=np.float32, na_value=np.nan, copy=True
            )
            if num_arr.size > 0 and np.isinf(num_arr).any():
                num_arr[np.isinf(num_arr)] = np.nan
            for idx, col in enumerate(self.num_cols_):
                cols_data[col] = num_arr[:, idx]

        for col in self.cat_cols_:
            vals = self._normalize_cat_series(X[col])
            cats = self.categories_[col]
            codes = pd.Index(cats, dtype=vals.dtype).get_indexer(vals)
            cols_data[col] = pd.Categorical.from_codes(codes, categories=cats)

        return pd.DataFrame(cols_data, index=X.index)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return self.feature_names_out_


# Alias de compatibilidad hacia atrás
XGBPreprocessor = NativeTreePreprocessor


def prepare_feature_matrix(
    df_polars: pl.DataFrame,
    exclude_protected: bool,
    protected_cols: tuple[str, ...] = PROTECTED_MODEL_EXCLUSION_COLS,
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
        X_pd[col] = X_pd[col].astype("object")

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
    split_errors = validate_splits_dataframe(df_splits)
    if split_errors:
        raise ValueError(
            "splits.parquet no es válido:\n  - " + "\n  - ".join(split_errors)
        )

    if PRIMARY_KEY not in df_data.columns:
        raise ValueError(f"El dataset no contiene la clave primaria '{PRIMARY_KEY}'.")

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
    df_norm = df_data.with_columns(pl.col(PRIMARY_KEY).cast(pk_dtype))
    joined = df_norm.join(df_splits, on=PRIMARY_KEY, how="inner", validate="1:1")
    if joined.height != df_data.height or joined.height != df_splits.height:
        raise ValueError(
            f"Desajuste 1:1 al cruzar dataset ({df_data.height} filas) con splits "
            f"({df_splits.height} filas): resultado inner={joined.height}."
        )
    return joined


def train_baseline_cv(
    df_train: pl.DataFrame,
    df_splits: pl.DataFrame,
    model_type: ModelType = "logreg",
    exclude_protected: bool = False,
    protected_cols: tuple[str, ...] = PROTECTED_MODEL_EXCLUSION_COLS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
) -> tuple[pl.DataFrame, dict]:
    """Entrena el Baseline en CV de 5 folds estrictamente sobre split == 'train'."""
    joined = join_with_splits(df_train, df_splits)

    # Aislamiento estricto del Hold-out Test (20 %)
    cv_df = joined.filter(pl.col("split") == "train").sort(PRIMARY_KEY)
    if cv_df.height == 0:
        raise ValueError("No hay filas con split == 'train'.")

    X_pd, num_cols, cat_cols, dropped_protected = prepare_feature_matrix(
        cv_df,
        exclude_protected=exclude_protected,
        protected_cols=protected_cols,
    )
    y = cv_df[TARGET_COL].to_numpy().astype(np.int8)
    folds = cv_df["fold"].to_numpy()
    unique_folds = sorted(int(f) for f in np.unique(folds))

    oof_preds = np.full(len(y), np.nan, dtype=np.float64)
    fold_metrics: list[dict] = []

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

    if np.isnan(oof_preds).any():
        raise RuntimeError("Quedaron filas sin predicción OOF tras completar el CV.")

    variant_name = "without_protected" if exclude_protected else "with_protected"
    metrics = {
        "model": model_type,
        "variant": variant_name,
        "exclude_protected": exclude_protected,
        "dropped_protected_cols": dropped_protected,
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

    oof_df = pl.DataFrame(
        {
            PRIMARY_KEY: cv_df[PRIMARY_KEY].cast(pl.Int32),
            "fold": cv_df["fold"].cast(pl.Int8),
            TARGET_COL: cv_df[TARGET_COL].cast(pl.Int8),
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


def upsert_metrics_json(
    metrics_path: Path,
    new_experiments: list[dict],
    metadata: dict | None = None,
    overwrite: bool = False,
) -> dict:
    """Guarda métricas haciendo upsert por (model, variant), salvo overwrite=True."""
    merged_experiments: list[dict] = []
    if not overwrite and metrics_path.exists():
        prev_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (
            metadata
            and metadata.get("input_path")
            and prev_payload.get("input_path")
            and prev_payload.get("input_path") != metadata["input_path"]
        ):
            logger.warning(
                "Upsert en %s con input_path distinto (%s -> %s); "
                "usa --overwrite-metrics si cambiaste de dataset.",
                metrics_path,
                prev_payload.get("input_path"),
                metadata["input_path"],
            )
        merged_experiments = list(prev_payload.get("experiments", []))

    index_by_key = {
        (exp.get("model"), exp.get("variant")): idx
        for idx, exp in enumerate(merged_experiments)
    }
    for exp in new_experiments:
        key = (exp.get("model"), exp.get("variant"))
        if key in index_by_key:
            merged_experiments[index_by_key[key]] = exp
        else:
            index_by_key[key] = len(merged_experiments)
            merged_experiments.append(exp)

    payload: dict = dict(metadata or {})
    payload["experiments"] = merged_experiments
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def run_baseline_experiments(
    train_path: Path = DEFAULT_TRAIN_PATH,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    models: tuple[ModelType, ...] = ("logreg",),
    variants: tuple[bool, ...] = (False, True),
    oof_dir: Path = DEFAULT_OOF_DIR,
    oof_prefix: str = "oof_baseline",
    metrics_path: Path = DEFAULT_METRICS_PATH,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
    overwrite_metrics: bool = False,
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
                random_state=random_state,
                n_jobs=n_jobs,
            )

            oof_path = oof_dir / f"{oof_prefix}_{model_type}_{label}.parquet"
            oof_df.write_parquet(oof_path, compression="zstd", compression_level=3)
            metrics["train_path"] = format_artifact_path(train_path)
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

    upsert_metrics_json(
        metrics_path=metrics_path,
        new_experiments=results,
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
        default="both",
        help="Comparativa ADR-003 con/sin atributos protegidos (PROTECTED_MODEL_EXCLUSION_COLS; por defecto: both).",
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
