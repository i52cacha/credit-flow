"""Entrenamiento de modelos maestros LightGBM y XGBoost (T08 / T11 / ADR-001).

Soporta cualquier tabla validada con SK_ID_CURR y TARGET (master_table.parquet en Fase 2
o features_rol1.parquet para benchmarks incrementales):
    1. Validación cruzada de 5 folds estrictamente sobre split == 'train' (exporta OOF).
    2. Entrenamiento opcional del Pipeline final (.joblib) sobre el 100 % de split == 'train'
       usando el n_estimators óptimo promedio del CV (sin tocar nunca el Hold-out Test).
    3. Evaluación explícita sobre Hold-out Test (20 %) únicamente bajo el flag --evaluate-holdout.

Incluye soporte opcional mediante --variant para exclusión de columnas sensibles una vez
se cierre ADR-003 con Rol 3 (T14).

Nota de calibración:
    No se aplica SMOTE ni scale_pos_weight para preservar probabilidades bien calibradas
    (Brier Score) y optimizar el umbral de decisión posteriormente con la matriz de costes (€).

Uso desde la raíz del repositorio:
    # Benchmark incremental sobre Rol 1
    python -m src.train --input data/processed/features_rol1.parquet --tag rol1 --model lgbm

    # Entrenamiento V1 sobre Tablón Maestro (T08 - Semana 3)
    python -m src.train --input data/processed/master_table.parquet --tag v1 --model all --fit-final

    # Evaluación final congelada sobre Hold-out Test 20 % (T11 - Semana 5)
    python -m src.train --input data/processed/master_table.parquet --tag final --model lgbm --fit-final --evaluate-holdout
"""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path
from typing import Literal

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from src.baseline import (
    DEFAULT_OOF_DIR,
    DEFAULT_RANDOM_STATE,
    PreprocessorType,
    build_preprocessor,
    compute_file_sha256,
    extract_binary_target,
    format_artifact_path,
    get_library_versions,
    join_with_splits,
    prepare_feature_matrix,
    upsert_metrics_json,
)
from src.contracts import PRIMARY_KEY, REQUIRED_AUDIT_COLS_ROL1, TARGET_COL
from src.splits import DEFAULT_SPLITS_PATH

DEFAULT_MASTER_PATH = Path("data/processed/master_table.parquet")
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_TAG = "v1"
TrainModelType = Literal["lgbm", "xgb"]
EvalMetricType = Literal["auc", "logloss"]

logger = logging.getLogger(__name__)


def _resolve_eval_metric(model_type: TrainModelType, eval_metric: EvalMetricType) -> str:
    """Mapea la métrica lógica ('auc' | 'logloss') al nombre nativo de LightGBM/XGBoost."""
    if eval_metric == "auc":
        return "auc"
    if eval_metric == "logloss":
        return "binary_logloss" if model_type == "lgbm" else "logloss"
    raise ValueError(f"eval_metric no soportada: {eval_metric}")


def _resolve_estimator_params(
    model_type: TrainModelType,
    random_state: int,
    n_jobs: int,
    n_estimators: int = 2000,
    early_stopping_rounds: int | None = 50,
    eval_metric: EvalMetricType = "auc",
    params_override: dict | None = None,
) -> dict:
    """Resuelve los hiperparámetros efectivos de LightGBM o XGBoost."""
    overrides = dict(params_override or {})

    if model_type == "lgbm":
        params: dict = {
            "objective": "binary",
            "importance_type": "gain",
            "n_estimators": n_estimators,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "force_col_wise": True,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "verbose": -1,
        }
        params.update(overrides)
        return params

    if model_type == "xgb":
        params = {
            "objective": "binary:logistic",
            "eval_metric": _resolve_eval_metric("xgb", eval_metric),
            "tree_method": "hist",
            "enable_categorical": True,
            "max_cat_to_onehot": 4,
            "importance_type": "total_gain",
            "n_estimators": n_estimators,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
        if early_stopping_rounds is not None:
            params["early_stopping_rounds"] = early_stopping_rounds
        params.update(overrides)
        return params

    raise ValueError(f"model_type no soportado en train.py: {model_type}")


def _build_estimator(
    model_type: TrainModelType,
    random_state: int,
    n_jobs: int,
    n_estimators: int = 2000,
    early_stopping_rounds: int | None = 50,
    eval_metric: EvalMetricType = "auc",
    params_override: dict | None = None,
) -> lgb.LGBMClassifier | xgb.XGBClassifier:
    """Instancia LightGBM o XGBoost con hiperparámetros base sólidos para Home Credit."""
    params = _resolve_estimator_params(
        model_type=model_type,
        random_state=random_state,
        n_jobs=n_jobs,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        eval_metric=eval_metric,
        params_override=params_override,
    )
    if model_type == "lgbm":
        return lgb.LGBMClassifier(**params)
    return xgb.XGBClassifier(**params)


def _extract_feature_importance(
    clf: lgb.LGBMClassifier | xgb.XGBClassifier,
    feature_names: list[str],
    top_k: int = 20,
) -> list[dict[str, float | str]]:
    """Extrae las top_k variables normalizadas (suma=1) respetando el orden del preprocesador."""
    raw_importances = getattr(clf, "feature_importances_", None)
    if raw_importances is None or len(raw_importances) != len(feature_names):
        return []
    importances = np.asarray(raw_importances, dtype=np.float64)
    total = float(importances.sum())
    if total > 0.0:
        importances = importances / total
    order = np.argsort(importances)[::-1][:top_k]
    return [
        {"feature": feature_names[idx], "importance": round(float(importances[idx]), 6)}
        for idx in order
    ]


def _serialize_params_for_json(params: dict) -> dict:
    """Filtra metadatos de entorno no relevantes (n_jobs, verbose) para trazabilidad limpia."""
    excluded = {"n_jobs", "verbose"}
    return {k: v for k, v in params.items() if k not in excluded}


def train_model_cv(
    df_data: pl.DataFrame,
    df_splits: pl.DataFrame,
    model_type: TrainModelType = "lgbm",
    exclude_protected: bool = False,
    protected_cols: tuple[str, ...] = REQUIRED_AUDIT_COLS_ROL1,
    early_stopping_rounds: int = 50,
    eval_metric: EvalMetricType = "auc",
    fit_final: bool = False,
    evaluate_holdout: bool = False,
    params_override: dict | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
) -> tuple[pl.DataFrame, dict, Pipeline | None, pl.DataFrame | None]:
    """Ejecuta CV de 5 folds en split == 'train' y opcionalmente ajusta el Pipeline final."""
    if evaluate_holdout and not fit_final:
        raise ValueError(
            "Para evaluar el Hold-out Test (--evaluate-holdout) debe activarse también --fit-final."
        )

    native_eval_metric = _resolve_eval_metric(model_type, eval_metric)
    joined = join_with_splits(df_data, df_splits)

    # Aislamiento estricto del Hold-out Test (20 %) durante todo el CV
    cv_df = joined.filter(pl.col("split") == "train").sort(PRIMARY_KEY)
    test_df = (
        joined.filter(pl.col("split") == "test").sort(PRIMARY_KEY)
        if evaluate_holdout
        else None
    )
    del joined
    if cv_df.height == 0:
        raise ValueError("No hay filas con split == 'train'.")

    X_cv, num_cols, cat_cols, dropped_protected = prepare_feature_matrix(
        cv_df,
        exclude_protected=exclude_protected,
        protected_cols=protected_cols,
    )
    y_cv = extract_binary_target(cv_df)
    folds = cv_df["fold"].to_numpy()
    cv_ids = cv_df[PRIMARY_KEY].cast(pl.Int32)
    cv_folds_col = cv_df["fold"].cast(pl.Int8)
    cv_target_col = cv_df[TARGET_COL].cast(pl.Int8)
    del cv_df
    unique_folds = sorted(int(f) for f in np.unique(folds))

    ordered_feature_names = num_cols + cat_cols
    preproc_type: PreprocessorType = "tree"
    effective_cv_params = _serialize_params_for_json(
        _resolve_estimator_params(
            model_type=model_type,
            random_state=random_state,
            n_jobs=n_jobs,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric=eval_metric,
            params_override=params_override,
        )
    )

    oof_preds = np.full(len(y_cv), np.nan, dtype=np.float64)
    fold_metrics: list[dict] = []
    best_iterations: list[int] = []

    for fold_idx in unique_folds:
        va_mask = folds == fold_idx
        tr_mask = ~va_mask

        X_tr, y_tr = X_cv.iloc[tr_mask], y_cv[tr_mask]
        X_va, y_va = X_cv.iloc[va_mask], y_cv[va_mask]

        preprocessor = build_preprocessor(preproc_type, num_cols, cat_cols)
        X_tr_proc = preprocessor.fit_transform(X_tr)
        X_va_proc = preprocessor.transform(X_va)

        clf = _build_estimator(
            model_type=model_type,
            random_state=random_state + fold_idx,
            n_jobs=n_jobs,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric=eval_metric,
            params_override=params_override,
        )

        if model_type == "lgbm":
            clf.fit(
                X_tr_proc,
                y_tr,
                eval_X=X_va_proc,
                eval_y=y_va,
                eval_metric=native_eval_metric,
                categorical_feature="auto",
                callbacks=[
                    lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)
                ],
            )
            best_iter = int(clf.best_iteration_) if clf.best_iteration_ else int(clf.n_estimators)
        else:
            clf.fit(
                X_tr_proc,
                y_tr,
                eval_set=[(X_va_proc, y_va)],
                verbose=False,
            )
            # En XGBoost best_iteration es 0-based -> sumar 1 para número de árboles
            raw_best = getattr(clf, "best_iteration", None)
            best_iter = int(raw_best) + 1 if raw_best is not None else int(clf.n_estimators)

        va_proba = clf.predict_proba(X_va_proc)[:, 1]
        oof_preds[va_mask] = va_proba
        best_iterations.append(best_iter)

        fold_record = {
            "fold": fold_idx,
            "n_val": int(va_mask.sum()),
            "best_iteration": best_iter,
            "roc_auc": round(float(roc_auc_score(y_va, va_proba)), 5),
            "pr_auc": round(float(average_precision_score(y_va, va_proba)), 5),
            "brier_score": round(float(brier_score_loss(y_va, va_proba)), 5),
        }
        fold_metrics.append(fold_record)

        logger.info(
            "  [%s | excl_prot=%s] Fold %d (iter=%4d) -> ROC-AUC=%.5f | PR-AUC=%.5f | Brier=%.5f",
            model_type,
            exclude_protected,
            fold_idx,
            best_iter,
            fold_record["roc_auc"],
            fold_record["pr_auc"],
            fold_record["brier_score"],
        )

        del X_tr, y_tr, X_va, y_va, preprocessor, X_tr_proc, X_va_proc, clf
        gc.collect()

    if np.isnan(oof_preds).any():
        raise RuntimeError("Quedaron filas sin predicción OOF tras completar el CV.")

    configured_n_estimators = int((params_override or {}).get("n_estimators", 2000))
    floor_iters = 20 if configured_n_estimators >= 20 else 1
    mean_best_iter = max(
        floor_iters,
        min(configured_n_estimators, int(round(float(np.mean(best_iterations))))),
    )
    variant_name = "without_protected" if exclude_protected else "with_protected"

    metrics: dict = {
        "model": model_type,
        "variant": variant_name,
        "exclude_protected": exclude_protected,
        "dropped_protected_cols": dropped_protected,
        "random_state": int(random_state),
        "early_stopping_rounds": int(
            effective_cv_params.get("early_stopping_rounds", early_stopping_rounds)
        ),
        "eval_metric": native_eval_metric,
        "params": effective_cv_params,
        "n_train_cv_rows": int(len(y_cv)),
        "n_features": int(X_cv.shape[1]),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "n_folds": len(unique_folds),
        "mean_best_iteration": mean_best_iter,
        "oof_roc_auc": round(float(roc_auc_score(y_cv, oof_preds)), 5),
        "oof_pr_auc": round(float(average_precision_score(y_cv, oof_preds)), 5),
        "oof_brier_score": round(float(brier_score_loss(y_cv, oof_preds)), 5),
        "mean_fold_roc_auc": round(float(np.mean([m["roc_auc"] for m in fold_metrics])), 5),
        "std_fold_roc_auc": round(float(np.std([m["roc_auc"] for m in fold_metrics])), 5),
        "folds": fold_metrics,
    }

    oof_df = pl.DataFrame(
        {
            PRIMARY_KEY: cv_ids,
            "fold": cv_folds_col,
            TARGET_COL: cv_target_col,
            "y_pred_proba": pl.Series(oof_preds.astype(np.float32), dtype=pl.Float32),
        }
    )

    final_pipeline: Pipeline | None = None
    holdout_df: pl.DataFrame | None = None

    if fit_final:
        # Ajuste sobre el 100 % de split == 'train' usando mean_best_iter del CV
        # (nunca se usa el Hold-out Test para early stopping)
        final_preprocessor = build_preprocessor(preproc_type, num_cols, cat_cols)
        excluded_final_keys = {
            "n_estimators",
            "num_iterations",
            "num_boost_round",
            "early_stopping_rounds",
            "early_stopping_round",
            "early_stopping",
            "n_iter_no_change",
        }
        final_overrides = {
            k: v
            for k, v in (params_override or {}).items()
            if k not in excluded_final_keys
        }
        final_clf = _build_estimator(
            model_type=model_type,
            random_state=random_state,
            n_jobs=n_jobs,
            n_estimators=mean_best_iter,
            early_stopping_rounds=None,
            eval_metric=eval_metric,
            params_override=final_overrides,
        )
        final_pipeline = Pipeline(
            steps=[
                ("preprocessor", final_preprocessor),
                ("model", final_clf),
            ]
        )
        final_pipeline.fit(X_cv, y_cv)
        del X_cv, y_cv
        gc.collect()

        metrics["final_n_estimators"] = mean_best_iter
        metrics["feature_importance_type"] = str(getattr(final_clf, "importance_type", "gain"))
        metrics["feature_importance_top20"] = _extract_feature_importance(
            final_clf, ordered_feature_names, top_k=20
        )

        if evaluate_holdout:
            assert test_df is not None
            X_test, _, _, _ = prepare_feature_matrix(
                test_df,
                exclude_protected=exclude_protected,
                protected_cols=protected_cols,
            )
            y_test = extract_binary_target(test_df)
            test_proba = final_pipeline.predict_proba(X_test)[:, 1]

            metrics["holdout"] = {
                "n_test_rows": int(len(y_test)),
                "roc_auc": round(float(roc_auc_score(y_test, test_proba)), 5),
                "pr_auc": round(float(average_precision_score(y_test, test_proba)), 5),
                "brier_score": round(float(brier_score_loss(y_test, test_proba)), 5),
            }
            holdout_df = pl.DataFrame(
                {
                    PRIMARY_KEY: test_df[PRIMARY_KEY].cast(pl.Int32),
                    TARGET_COL: test_df[TARGET_COL].cast(pl.Int8),
                    "y_pred_proba": pl.Series(test_proba.astype(np.float32), dtype=pl.Float32),
                }
            )
            logger.info(
                "  HOLD-OUT [%s | %s] -> ROC-AUC=%.5f | PR-AUC=%.5f | Brier=%.5f",
                model_type,
                variant_name,
                metrics["holdout"]["roc_auc"],
                metrics["holdout"]["pr_auc"],
                metrics["holdout"]["brier_score"],
            )
            del X_test, y_test, test_df
            gc.collect()
    else:
        del X_cv, y_cv
        gc.collect()

    return oof_df, metrics, final_pipeline, holdout_df


def run_training_experiments(
    input_path: Path = DEFAULT_MASTER_PATH,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    tag: str = DEFAULT_TAG,
    models: tuple[TrainModelType, ...] = ("lgbm",),
    variants: tuple[bool, ...] = (False,),
    oof_dir: Path = DEFAULT_OOF_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    fit_final: bool = False,
    evaluate_holdout: bool = False,
    early_stopping_rounds: int = 50,
    eval_metric: EvalMetricType = "auc",
    params_by_model: dict[str, dict] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
    overwrite_metrics: bool = False,
    protected_cols: tuple[str, ...] = REQUIRED_AUDIT_COLS_ROL1,
) -> list[dict]:
    """Ejecuta entrenamiento CV (y artefactos opcionales) y guarda OOF, .joblib y métricas."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"No existe {input_path}. Genera primero el dataset (p. ej. python -m src.merge_master)."
        )
    if not splits_path.exists():
        raise FileNotFoundError(
            f"No existe {splits_path}. Ejecuta primero: python -m src.splits"
        )

    logger.info("Cargando %s y %s con Polars...", input_path, splits_path)
    df_data = pl.read_parquet(input_path)
    df_splits = pl.read_parquet(splits_path)

    oof_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    rel_input_path = format_artifact_path(input_path)
    rel_splits_path = format_artifact_path(splits_path)
    splits_sha256 = compute_file_sha256(splits_path)
    library_versions = get_library_versions()
    metrics_path = models_dir / f"{tag}_metrics.json"
    metadata = {
        "tag": tag,
        "input_path": rel_input_path,
        "splits_path": rel_splits_path,
        "splits_sha256": splits_sha256,
        "library_versions": library_versions,
    }

    results: list[dict] = []
    for model_type in models:
        for exclude_protected in variants:
            label = "without_protected" if exclude_protected else "with_protected"
            logger.info(
                "Iniciando entrenamiento [%s] -> model=%s | variant=%s",
                tag,
                model_type,
                label,
            )

            model_params = (params_by_model or {}).get(model_type)
            oof_df, metrics, final_pipeline, holdout_df = train_model_cv(
                df_data=df_data,
                df_splits=df_splits,
                model_type=model_type,
                exclude_protected=exclude_protected,
                protected_cols=protected_cols,
                early_stopping_rounds=early_stopping_rounds,
                eval_metric=eval_metric,
                fit_final=fit_final,
                evaluate_holdout=evaluate_holdout,
                params_override=model_params,
                random_state=random_state,
                n_jobs=n_jobs,
            )

            oof_path = oof_dir / f"oof_{tag}_{model_type}_{label}.parquet"
            oof_df.write_parquet(oof_path, compression="zstd", compression_level=3)
            metrics["tag"] = tag
            metrics["input_path"] = rel_input_path
            metrics["splits_path"] = rel_splits_path
            metrics["splits_sha256"] = splits_sha256
            metrics["library_versions"] = library_versions
            metrics["oof_path"] = format_artifact_path(oof_path)

            if final_pipeline is not None:
                model_path = models_dir / f"{tag}_{model_type}_{label}.joblib"
                joblib.dump(final_pipeline, model_path, compress=3)
                metrics["model_path"] = format_artifact_path(model_path)
                logger.info("Pipeline final guardado en %s", model_path)

            if holdout_df is not None:
                holdout_path = oof_dir / f"holdout_{tag}_{model_type}_{label}.parquet"
                holdout_df.write_parquet(holdout_path, compression="zstd", compression_level=3)
                metrics["holdout_path"] = format_artifact_path(holdout_path)

            results.append(metrics)
            # Solo el primer experimento puede sobrescribir; los siguientes se acumulan
            upsert_metrics_json(
                metrics_path=metrics_path,
                new_experiments=[metrics],
                metadata=metadata,
                overwrite=overwrite_metrics and len(results) == 1,
            )
            logger.info("Métricas guardadas en %s", metrics_path)
            logger.info(
                "RESUMEN [%s | %s | %s] -> OOF ROC-AUC=%.5f | PR-AUC=%.5f | Brier=%.5f",
                tag,
                model_type,
                label,
                metrics["oof_roc_auc"],
                metrics["oof_pr_auc"],
                metrics["oof_brier_score"],
            )

            del oof_df, final_pipeline, holdout_df
            gc.collect()

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena LightGBM / XGBoost sobre master_table.parquet (o features de rol)."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_MASTER_PATH)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--tag", type=str, default=DEFAULT_TAG)
    parser.add_argument(
        "--model",
        choices=("lgbm", "xgb", "all"),
        default="lgbm",
        help="Algoritmo a entrenar (por defecto: lgbm).",
    )
    parser.add_argument(
        "--variant",
        choices=("with_protected", "without_protected", "both"),
        default="with_protected",
        help="Variante respecto a atributos sensibles (ADR-003 pendiente de consenso; por defecto: with_protected).",
    )
    parser.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        "--fit-final",
        action="store_true",
        help="Reentrena el Pipeline final sobre el 100 %% de split=='train' y lo guarda en .joblib.",
    )
    parser.add_argument(
        "--evaluate-holdout",
        action="store_true",
        help="Evalúa el modelo final sobre Hold-out Test 20 %% (solo evaluación final T11/T12).",
    )
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument(
        "--eval-metric",
        choices=("auc", "logloss"),
        default="auc",
        help="Métrica de early stopping en CV (por defecto: auc).",
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--overwrite-metrics",
        action="store_true",
        help="Sobrescribe por completo {tag}_metrics.json en lugar de hacer upsert.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    models: tuple[TrainModelType, ...] = (
        ("lgbm", "xgb") if args.model == "all" else (args.model,)
    )
    variants_map: dict[str, tuple[bool, ...]] = {
        "with_protected": (False,),
        "without_protected": (True,),
        "both": (False, True),
    }
    run_training_experiments(
        input_path=args.input,
        splits_path=args.splits_path,
        tag=args.tag,
        models=models,
        variants=variants_map[args.variant],
        oof_dir=args.oof_dir,
        models_dir=args.models_dir,
        fit_final=args.fit_final,
        evaluate_holdout=args.evaluate_holdout,
        early_stopping_rounds=args.early_stopping_rounds,
        eval_metric=args.eval_metric,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        overwrite_metrics=args.overwrite_metrics,
    )


if __name__ == "__main__":
    main()
