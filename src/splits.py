"""Generación determinista y validación de particiones (ADR-001) para CreditFlow.

Crea un índice fijo en data/processed/splits.parquet a partir de application_train.parquet:
    - Hold-out Test estratificado (20 %, intocable hasta evaluación final): split='test', fold=-1
    - Train + CV estratificado (80 %, StratifiedKFold(5)): split='train', fold in {0..4}

Uso desde la raíz del repositorio:
    python -m src.splits
"""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.contracts import EXPECTED_TRAIN_ROWS, PRIMARY_KEY, TARGET_COL

DEFAULT_TRAIN_PATH = Path("data/interim/application_train.parquet")
DEFAULT_SPLITS_PATH = Path("data/processed/splits.parquet")
DEFAULT_TEST_SIZE = 0.20
DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_STATE = 42
TEST_FOLD_VALUE = -1
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1

REQUIRED_SPLIT_COLS = (PRIMARY_KEY, "split", "fold")

logger = logging.getLogger(__name__)


def create_splits_dataframe(
    df: pl.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pl.DataFrame:
    """Construye el DataFrame determinista de particiones (Hold-out + StratifiedKFold)."""
    missing_cols = [c for c in (PRIMARY_KEY, TARGET_COL) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Faltan columnas obligatorias para crear splits: {missing_cols}")

    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size debe estar en (0, 1); recibido: {test_size}")
    if n_splits < 2:
        raise ValueError(f"n_splits debe ser >= 2; recibido: {n_splits}")

    base = df.select([PRIMARY_KEY, TARGET_COL])
    if not base[PRIMARY_KEY].dtype.is_integer():
        raise ValueError(
            f"'{PRIMARY_KEY}' debe ser de tipo entero (recibido: {base[PRIMARY_KEY].dtype})."
        )
    if not base[TARGET_COL].dtype.is_integer():
        raise ValueError(
            f"'{TARGET_COL}' debe ser entero binario (recibido: {base[TARGET_COL].dtype})."
        )
    if base[PRIMARY_KEY].null_count() > 0 or base[TARGET_COL].null_count() > 0:
        raise ValueError("SK_ID_CURR y TARGET no pueden contener nulos.")
    if base[PRIMARY_KEY].n_unique() != base.height:
        raise ValueError("SK_ID_CURR contiene duplicados.")

    invalid_targets = set(base[TARGET_COL].unique().to_list()) - {0, 1}
    if invalid_targets:
        raise ValueError(f"TARGET debe ser binario {{0, 1}}; encontrados: {invalid_targets}")

    class_counts = base[TARGET_COL].value_counts()
    counts_by_class = dict(zip(class_counts[TARGET_COL].to_list(), class_counts["count"].to_list()))
    if set(counts_by_class) != {0, 1}:
        raise ValueError(
            f"TARGET debe contener ambas clases {{0, 1}}; encontradas: {set(counts_by_class)}."
        )
    if min(counts_by_class.values()) < 2:
        raise ValueError(
            "Cada clase de TARGET necesita al menos 2 muestras para estratificar; "
            f"recuentos: {counts_by_class}."
        )

    pk_min, pk_max = base[PRIMARY_KEY].min(), base[PRIMARY_KEY].max()
    if pk_min < INT32_MIN or pk_max > INT32_MAX:
        raise ValueError(
            f"'{PRIMARY_KEY}' excede el rango Int32 [{INT32_MIN}, {INT32_MAX}]: "
            f"min={pk_min}, max={pk_max}."
        )

    # Ordenar por clave primaria garantiza determinismo independiente del orden de entrada
    base = base.sort(PRIMARY_KEY)
    n_rows = base.height
    ids_series = base[PRIMARY_KEY].cast(pl.Int32)
    y = base[TARGET_COL].to_numpy()

    idx_all = np.arange(n_rows)
    idx_train, _idx_test = train_test_split(
        idx_all,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    min_train_class = int(np.bincount(y[idx_train], minlength=2).min())
    if min_train_class < n_splits:
        raise ValueError(
            f"La clase minoritaria en train tiene {min_train_class} muestras, "
            f"menos que n_splits={n_splits}; no se puede aplicar StratifiedKFold."
        )

    splits = np.full(n_rows, "test", dtype=object)
    splits[idx_train] = "train"

    folds = np.full(n_rows, TEST_FOLD_VALUE, dtype=np.int8)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold_idx, (_, val_pos) in enumerate(skf.split(idx_train, y[idx_train])):
        folds[idx_train[val_pos]] = fold_idx

    return pl.DataFrame(
        {
            PRIMARY_KEY: ids_series,
            "split": pl.Series(splits.tolist(), dtype=pl.String),
            "fold": pl.Series(folds, dtype=pl.Int8),
        }
    )


def validate_splits_dataframe(
    splits_df: pl.DataFrame,
    target_df: pl.DataFrame | None = None,
    expected_rows: int | None = None,
    n_splits: int | None = DEFAULT_N_SPLITS,
    max_rate_diff: float = 0.02,
    expected_test_size: float | None = None,
    test_size_tol: float = 0.01,
    max_fold_size_diff: int | None = 1,
) -> list[str]:
    """Valida integridad, no solapamiento y estratificación del archivo de splits."""
    errors: list[str] = []

    missing_cols = [c for c in REQUIRED_SPLIT_COLS if c not in splits_df.columns]
    if missing_cols:
        return [f"Faltan columnas obligatorias en splits: {missing_cols}"]

    if not splits_df[PRIMARY_KEY].dtype.is_integer():
        errors.append(
            f"'{PRIMARY_KEY}' en splits debe ser entero (recibido: {splits_df[PRIMARY_KEY].dtype})."
        )
    if not splits_df["fold"].dtype.is_integer():
        errors.append(
            f"'fold' en splits debe ser entero (recibido: {splits_df['fold'].dtype})."
        )

    if expected_rows is not None and splits_df.height != expected_rows:
        errors.append(
            f"Número de filas incorrecto: {splits_df.height} (esperado: {expected_rows})."
        )

    for col in REQUIRED_SPLIT_COLS:
        n_nulls = splits_df[col].null_count()
        if n_nulls > 0:
            errors.append(f"La columna '{col}' contiene {n_nulls} nulos.")

    if splits_df[PRIMARY_KEY].n_unique() != splits_df.height:
        errors.append(f"'{PRIMARY_KEY}' contiene duplicados en splits.")

    split_values = set(splits_df["split"].drop_nulls().unique().to_list())
    if split_values != {"train", "test"}:
        errors.append(
            f"Valores inválidos en 'split': {split_values} (esperado: {{'train', 'test'}})."
        )

    test_folds = set(
        splits_df.filter(pl.col("split") == "test")["fold"].drop_nulls().unique().to_list()
    )
    if test_folds and test_folds != {TEST_FOLD_VALUE}:
        errors.append(
            f"Las filas de test deben tener fold={TEST_FOLD_VALUE}; encontrado: {test_folds}."
        )

    train_only = splits_df.filter(pl.col("split") == "train")
    train_folds = set(train_only["fold"].drop_nulls().unique().to_list())
    if n_splits is not None:
        expected_train_folds = set(range(n_splits))
        folds_valid = train_folds == expected_train_folds
        if not folds_valid:
            errors.append(
                f"Los folds de train deben ser {expected_train_folds}; encontrado: {train_folds}."
            )
    else:
        expected_train_folds = set(range(len(train_folds)))
        folds_valid = len(train_folds) >= 2 and train_folds == expected_train_folds
        if not folds_valid:
            errors.append(
                f"Los folds de train deben ser contiguos 0..k-1 con k>=2; encontrado: {train_folds}."
            )

    if folds_valid and max_fold_size_diff is not None and train_only.height > 0:
        fold_counts = (
            train_only.group_by("fold").agg(pl.len().alias("n"))["n"].to_list()
        )
        if fold_counts and (max(fold_counts) - min(fold_counts)) > max_fold_size_diff:
            errors.append(
                f"Tamaños desbalanceados entre folds de train: min={min(fold_counts)}, "
                f"max={max(fold_counts)} (diferencia máxima permitida: {max_fold_size_diff})."
            )

    if expected_test_size is not None and splits_df.height > 0:
        actual_test_size = (
            splits_df.filter(pl.col("split") == "test").height / splits_df.height
        )
        if abs(actual_test_size - expected_test_size) > test_size_tol:
            errors.append(
                f"Proporción de test fuera de tolerancia: {actual_test_size:.4f} "
                f"(esperado: {expected_test_size:.4f} ± {test_size_tol:.4f})."
            )

    if target_df is not None:
        if PRIMARY_KEY not in target_df.columns or TARGET_COL not in target_df.columns:
            errors.append("target_df debe contener SK_ID_CURR y TARGET para validar estratificación.")
        elif not target_df[PRIMARY_KEY].dtype.is_integer():
            errors.append(
                f"'{PRIMARY_KEY}' en target_df debe ser entero (recibido: {target_df[PRIMARY_KEY].dtype})."
            )
        elif not target_df[TARGET_COL].dtype.is_integer():
            errors.append(
                f"'{TARGET_COL}' en target_df debe ser entero binario (recibido: {target_df[TARGET_COL].dtype})."
            )
        else:
            split_ids = set(splits_df[PRIMARY_KEY].to_list())
            target_ids = set(target_df[PRIMARY_KEY].to_list())
            if split_ids != target_ids:
                errors.append(
                    "Los SK_ID_CURR de splits no coinciden exactamente con application_train."
                )
            else:
                pk_dtype = splits_df.schema[PRIMARY_KEY]
                joined = splits_df.join(
                    target_df.select(
                        [pl.col(PRIMARY_KEY).cast(pk_dtype), pl.col(TARGET_COL)]
                    ),
                    on=PRIMARY_KEY,
                    how="inner",
                )
                if joined.height == 0:
                    errors.append("El cruce entre splits y target_df quedó vacío.")
                else:
                    global_rate = float(joined[TARGET_COL].mean())

                    by_split = joined.group_by("split").agg(
                        pl.col(TARGET_COL).mean().alias("rate")
                    )
                    for row in by_split.iter_rows(named=True):
                        if abs(row["rate"] - global_rate) > max_rate_diff:
                            errors.append(
                                f"Desviación de estratificación en split='{row['split']}': "
                                f"{row['rate']:.4f} vs global {global_rate:.4f}."
                            )

                    by_fold = (
                        joined.filter(pl.col("split") == "train")
                        .group_by("fold")
                        .agg(pl.col(TARGET_COL).mean().alias("rate"))
                    )
                    for row in by_fold.iter_rows(named=True):
                        if abs(row["rate"] - global_rate) > max_rate_diff:
                            errors.append(
                                f"Desviación de estratificación en fold={row['fold']}: "
                                f"{row['rate']:.4f} vs global {global_rate:.4f}."
                            )

    return errors


def build_splits_file(
    train_path: Path = DEFAULT_TRAIN_PATH,
    output_path: Path = DEFAULT_SPLITS_PATH,
    test_size: float = DEFAULT_TEST_SIZE,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    expected_rows: int | None = EXPECTED_TRAIN_ROWS,
    max_rate_diff: float = 0.005,
    overwrite: bool = False,
) -> pl.DataFrame:
    """Lee SK_ID_CURR y TARGET en Polars, genera splits.parquet y registra el resumen."""
    train_path = Path(train_path)
    output_path = Path(output_path)
    if output_path.suffix != ".parquet":
        raise ValueError(f"La ruta de salida debe tener sufijo .parquet: {output_path}")
    if output_path.resolve() == train_path.resolve():
        raise ValueError("La ruta de salida no puede coincidir con la ruta de entrada (train_path).")
    if not train_path.exists():
        raise FileNotFoundError(
            f"No existe {train_path}. Ejecuta primero: python scripts/convert_csv_to_parquet.py"
        )
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Ya existe {output_path}. Usa overwrite=True (--overwrite) para sobrescribirlo."
        )

    logger.info("Leyendo claves y target desde %s ...", train_path)
    df_raw = pl.read_parquet(train_path, columns=[PRIMARY_KEY, TARGET_COL])
    if expected_rows is not None and df_raw.height != expected_rows:
        raise ValueError(
            f"Número de filas incorrecto en {train_path}: {df_raw.height} (esperado: {expected_rows})."
        )
    if not df_raw[PRIMARY_KEY].dtype.is_integer():
        raise ValueError(
            f"'{PRIMARY_KEY}' en {train_path} debe ser entero (recibido: {df_raw[PRIMARY_KEY].dtype})."
        )
    pk_min, pk_max = df_raw[PRIMARY_KEY].min(), df_raw[PRIMARY_KEY].max()
    if pk_min is not None and (pk_min < INT32_MIN or pk_max > INT32_MAX):
        raise ValueError(
            f"'{PRIMARY_KEY}' en {train_path} excede el rango Int32 [{INT32_MIN}, {INT32_MAX}]."
        )
    df_target = df_raw.with_columns(pl.col(PRIMARY_KEY).cast(pl.Int32))

    splits_df = create_splits_dataframe(
        df_target,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
    )

    errors = validate_splits_dataframe(
        splits_df,
        target_df=df_target,
        expected_rows=expected_rows,
        n_splits=n_splits,
        max_rate_diff=max_rate_diff,
        expected_test_size=test_size,
    )
    if errors:
        raise ValueError("Falló la validación de splits:\n  - " + "\n  - ".join(errors))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        splits_df.write_parquet(tmp_path, compression="zstd", compression_level=3)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    summary = (
        splits_df.join(df_target, on=PRIMARY_KEY, how="inner")
        .group_by(["split", "fold"])
        .agg(
            pl.len().alias("n_rows"),
            pl.col(TARGET_COL).mean().alias("target_rate"),
        )
        .sort(["split", "fold"])
    )
    logger.info("Particiones guardadas en %s (%d filas):", output_path, splits_df.height)
    for row in summary.iter_rows(named=True):
        logger.info(
            "  split=%-5s | fold=%2d | filas=%6d | target_rate=%.4f",
            row["split"],
            row["fold"],
            row["n_rows"],
            row["target_rate"],
        )

    return splits_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera data/processed/splits.parquet (Hold-out 20% + StratifiedKFold(5))."
    )
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_TRAIN_ROWS)
    parser.add_argument("--overwrite", action="store_true", help="Sobrescribe el splits existente.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    build_splits_file(
        train_path=args.train_path,
        output_path=args.output,
        test_size=args.test_size,
        n_splits=args.n_splits,
        random_state=args.random_state,
        expected_rows=args.expected_rows,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
