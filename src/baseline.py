"""Modelo Baseline sin leakage sobre application_train.parquet (T02 / ADR-001 / ADR-003).

Evalúa exclusivamente sobre split == 'train' usando los 5 folds fijos de splits.parquet
(el Hold-out Test 20 % nunca se toca en esta fase). Soporta comparativa con y sin
atributos protegidos (CODE_GENDER, DAYS_BIRTH) conforme a ADR-003 (Opción B).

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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.contracts import PRIMARY_KEY, TARGET_COL
from src.splits import DEFAULT_SPLITS_PATH, DEFAULT_TRAIN_PATH, validate_splits_dataframe

PROTECTED_COLS: tuple[str, ...] = ("CODE_GENDER", "DAYS_BIRTH")
DEFAULT_METRICS_PATH = Path("models/baseline_metrics.json")
DEFAULT_OOF_DIR = Path("data/processed")
DEFAULT_RANDOM_STATE = 42

ModelType = Literal["logreg", "lgbm"]
PreprocessorType = Literal["logreg", "tree"]

logger = logging.getLogger(__name__)


def prepare_feature_matrix(
    df_polars: pl.DataFrame,
    exclude_protected: bool,
    protected_cols: tuple[str, ...] = PROTECTED_COLS,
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

    # Normalización elemento a elemento (cero data leakage):
    # - ±inf -> null en flotantes (columna a columna, válido en Polars 1.x y 2.x)
    # - booleanos -> int8
    # - nulos en texto/categóricas -> etiqueta explícita "__MISSING__"
    float_cols = [
        c for c, dt in df_x.schema.items() if dt in (pl.Float32, pl.Float64)
    ]
    bool_cols = [c for c, dt in df_x.schema.items() if dt == pl.Boolean]
    cat_cols = [
        c for c, dt in df_x.schema.items() if dt in (pl.String, pl.Categorical)
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]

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
        transforms.append(pl.col(col).cast(pl.String).fill_null("__MISSING__").alias(col))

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
) -> ColumnTransformer:
    """Construye el preprocesador que se ajustará estrictamente dentro de cada fold."""
    transformers: list[tuple[str, object, list[str]]] = []

    if model_type == "logreg":
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        steps=[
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
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                    cat_cols,
                )
            )
    elif model_type in ("lgbm", "tree"):
        if num_cols:
            transformers.append(("num", "passthrough", num_cols))
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                    ),
                    cat_cols,
                )
            )
    else:
        raise ValueError(f"model_type no soportado: {model_type}")

    return ColumnTransformer(transformers=transformers, remainder="drop")


_build_preprocessor = build_preprocessor


def join_with_splits(df_data: pl.DataFrame, df_splits: pl.DataFrame) -> pl.DataFrame:
    """Une de forma segura un dataset con splits.parquet normalizando el tipo de SK_ID_CURR."""
    split_errors = validate_splits_dataframe(df_splits)
    if split_errors:
        raise ValueError(
            "splits.parquet no es válido:\n  - " + "\n  - ".join(split_errors)
        )

    pk_dtype = df_splits.schema[PRIMARY_KEY]
    df_norm = df_data.with_columns(pl.col(PRIMARY_KEY).cast(pk_dtype))
    joined = df_norm.join(df_splits, on=PRIMARY_KEY, how="inner")
    if joined.height != df_data.height:
        raise ValueError(
            f"Desajuste al cruzar dataset ({df_data.height}) con splits ({joined.height})."
        )
    return joined


def train_baseline_cv(
    df_train: pl.DataFrame,
    df_splits: pl.DataFrame,
    model_type: ModelType = "logreg",
    exclude_protected: bool = False,
    protected_cols: tuple[str, ...] = PROTECTED_COLS,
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
    cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))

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
                categorical_feature=cat_indices if cat_indices else "auto",
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            va_proba = clf.predict_proba(X_va_proc)[:, 1]
            best_iter = int(clf.best_iteration_) if clf.best_iteration_ else None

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
            metrics["train_path"] = str(train_path)
            metrics["oof_path"] = str(oof_path)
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

    payload = {"experiments": results}
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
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
        help="Comparativa ADR-003 con/sin CODE_GENDER y DAYS_BIRTH (por defecto: both).",
    )
    parser.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF_DIR)
    parser.add_argument("--oof-prefix", type=str, default="oof_baseline")
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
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
    )


if __name__ == "__main__":
    main()
