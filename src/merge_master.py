"""Ensamblaje validado del Tablón Maestro (master_table.parquet) para CreditFlow.

Une las entregas de los tres roles de Fase 1 mediante LEFT JOIN sobre SK_ID_CURR:
    features_rol1.parquet (base: 307.511 filas + TARGET)
    + features_rol2.parquet (buró)
    + features_rol3.parquet (historial interno)

Uso desde la raíz del repositorio:
    python -m src.merge_master
"""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import (
    EXPECTED_TRAIN_ROWS,
    PRIMARY_KEY,
    REQUIRED_AUDIT_COLS_ROL1,
    ROLE_PATHS,
    TARGET_COL,
    VALID_COL_REGEX,
    float_byte_width,
    is_supported_feature_series,
    validate_role_dataframe,
)

DEFAULT_MASTER_PATH = Path("data/processed/master_table.parquet")

logger = logging.getLogger(__name__)


def check_column_collisions(role_dfs: dict[str, pd.DataFrame]) -> list[str]:
    """Detecta columnas duplicadas entre roles (excluyendo la clave primaria)."""
    seen: dict[str, str] = {}
    errors: list[str] = []

    for role, df in role_dfs.items():
        for col in df.columns:
            if col == PRIMARY_KEY:
                continue
            if col in seen:
                errors.append(
                    f"Colisión de columna '{col}' entre '{seen[col]}' y '{role}'."
                )
            else:
                seen[col] = role

    return errors


def _prepare_satellite_for_left_join(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas bool NumPy a boolean nullable para evitar promoción a object en LEFT JOIN."""
    numpy_bool_cols = [
        c for c in df.columns if c != PRIMARY_KEY and df[c].dtype == np.dtype("bool")
    ]
    if not numpy_bool_cols:
        return df
    return df.astype({c: "boolean" for c in numpy_bool_cols})


def validate_master_dataframe(
    df: pd.DataFrame,
    expected_rows: int = EXPECTED_TRAIN_ROWS,
) -> list[str]:
    """Valida invariantes críticos del Tablón Maestro tras el ensamblaje."""
    errors: list[str] = []

    dup_cols = df.columns[df.columns.duplicated()].tolist()
    if dup_cols:
        errors.append(f"Columnas duplicadas en master_table: {dup_cols}.")
        return errors

    if len(df) != expected_rows:
        errors.append(
            f"Número de filas incorrecto en master_table: {len(df)} (esperado: {expected_rows})."
        )

    if PRIMARY_KEY not in df.columns:
        errors.append(f"Falta la clave primaria '{PRIMARY_KEY}'.")
    else:
        pk_dtype = df[PRIMARY_KEY].dtype
        if not pd.api.types.is_integer_dtype(pk_dtype) or pd.api.types.is_bool_dtype(pk_dtype):
            errors.append(
                f"'{PRIMARY_KEY}' debe ser de tipo entero (recibido: {pk_dtype})."
            )
        if df[PRIMARY_KEY].isna().any():
            errors.append(f"'{PRIMARY_KEY}' contiene valores nulos tras el merge.")
        if not df[PRIMARY_KEY].is_unique:
            errors.append(f"'{PRIMARY_KEY}' contiene duplicados tras el merge.")

    if TARGET_COL not in df.columns:
        errors.append(f"Falta la columna objetivo '{TARGET_COL}'.")
    else:
        target_dtype = df[TARGET_COL].dtype
        if not pd.api.types.is_integer_dtype(target_dtype) or pd.api.types.is_bool_dtype(
            target_dtype
        ):
            errors.append(
                f"'{TARGET_COL}' debe ser entero binario (recibido: {target_dtype})."
            )
        if df[TARGET_COL].isna().any():
            errors.append(f"'{TARGET_COL}' contiene valores nulos.")
        invalid_targets = set(df[TARGET_COL].dropna().unique().tolist()) - {0, 1}
        if invalid_targets:
            errors.append(f"'{TARGET_COL}' contiene valores no binarios: {invalid_targets}.")

    missing_audit = [c for c in REQUIRED_AUDIT_COLS_ROL1 if c not in df.columns]
    if missing_audit:
        errors.append(
            f"Faltan columnas obligatorias para auditoría Fairness (ADR-003): {missing_audit}."
        )

    feature_cols = [c for c in df.columns if c not in (PRIMARY_KEY, TARGET_COL)]
    bad_names = [c for c in feature_cols if not VALID_COL_REGEX.match(str(c))]
    if bad_names:
        errors.append(
            f"Nombres no conformes a UPPER_SNAKE_CASE ASCII ({len(bad_names)}): {bad_names[:5]}."
        )

    unsupported_cols = [
        f"{c}:{df[c].dtype}"
        for c in feature_cols
        if not is_supported_feature_series(df[c])
    ]
    if unsupported_cols:
        errors.append(
            f"Columnas con tipos no soportados tras el merge ({len(unsupported_cols)}): "
            f"{unsupported_cols[:5]}."
        )

    float_cols = [c for c in feature_cols if pd.api.types.is_float_dtype(df[c].dtype)]
    oversized_float_cols = [
        c for c in float_cols if (float_byte_width(df[c].dtype) or 0) > 4
    ]
    if oversized_float_cols:
        errors.append(
            f"Columnas en float64 (> 4 bytes) tras el merge ({len(oversized_float_cols)}): "
            f"{oversized_float_cols[:5]}."
        )

    inf_cols = [
        c
        for c in float_cols
        if np.isinf(df[c].to_numpy(dtype=np.float64, na_value=np.nan)).any()
    ]
    if inf_cols:
        errors.append(f"Columnas con valores ±inf ({len(inf_cols)}): {inf_cols[:5]}.")

    return errors


def merge_role_dataframes(
    df_rol1: pd.DataFrame,
    df_rol2: pd.DataFrame,
    df_rol3: pd.DataFrame,
    validate_inputs: bool = True,
) -> pd.DataFrame:
    """Valida y ensambla en memoria los DataFrames de rol1, rol2 y rol3."""
    if validate_inputs:
        all_errors: list[str] = []

        rol1_errors = validate_role_dataframe(df_rol1, "rol1")
        all_errors.extend(rol1_errors)

        valid_ids = (
            df_rol1[PRIMARY_KEY]
            if df_rol1.columns.tolist().count(PRIMARY_KEY) == 1
            and not df_rol1[PRIMARY_KEY].isna().any()
            else None
        )
        rol2_errors = validate_role_dataframe(df_rol2, "rol2", valid_ids=valid_ids)
        all_errors.extend(rol2_errors)

        rol3_errors = validate_role_dataframe(df_rol3, "rol3", valid_ids=valid_ids)
        all_errors.extend(rol3_errors)

        collision_errors = check_column_collisions(
            {"rol1": df_rol1, "rol2": df_rol2, "rol3": df_rol3}
        )
        all_errors.extend(f"[merge] {e}" for e in collision_errors)

        if all_errors:
            formatted = "\n  - ".join(all_errors)
            raise ValueError(
                f"Se aborta el ensamblaje por fallos de contrato:\n  - {formatted}"
            )

    n_base = len(df_rol1)
    pk_dtype = df_rol1[PRIMARY_KEY].dtype
    cov_rol2 = df_rol1[PRIMARY_KEY].isin(df_rol2[PRIMARY_KEY]).mean() * 100
    cov_rol3 = df_rol1[PRIMARY_KEY].isin(df_rol3[PRIMARY_KEY]).mean() * 100
    logger.info(
        "Cobertura sobre rol1 (%d filas) -> rol2: %.2f%% | rol3: %.2f%%",
        n_base,
        cov_rol2,
        cov_rol3,
    )

    # Ensamblaje escalonado liberando copias intermedias para reducir el pico de RAM en T07
    df_rol2_join = _prepare_satellite_for_left_join(df_rol2)
    master = pd.merge(
        df_rol1,
        df_rol2_join,
        on=PRIMARY_KEY,
        how="left",
        validate="one_to_one",
    )
    del df_rol2_join
    gc.collect()

    df_rol3_join = _prepare_satellite_for_left_join(df_rol3)
    master = pd.merge(
        master,
        df_rol3_join,
        on=PRIMARY_KEY,
        how="left",
        validate="one_to_one",
    )
    del df_rol3_join
    gc.collect()

    # Preservar el dtype compacto de SK_ID_CURR
    if master[PRIMARY_KEY].dtype != pk_dtype:
        master[PRIMARY_KEY] = master[PRIMARY_KEY].astype(pk_dtype)

    # En un LEFT JOIN, columnas enteras de rol2/rol3 con clientes sin match
    # reciben NaN y pandas las promociona a float64 -> bajarlas a float32 (incl. Float64 nullable).
    promoted_float64 = [
        c for c in master.columns if (float_byte_width(master[c].dtype) or 0) > 4
    ]
    if promoted_float64:
        logger.info(
            "Downcast de %d columnas promocionadas a float64 por NaN en LEFT JOIN -> float32",
            len(promoted_float64),
        )
        for col in promoted_float64:
            master[col] = master[col].to_numpy(dtype=np.float32, na_value=np.nan)

    master_errors = validate_master_dataframe(master, expected_rows=n_base)
    if master_errors:
        formatted = "\n  - ".join(master_errors)
        raise ValueError(
            f"master_table no cumple las invariantes post-merge:\n  - {formatted}"
        )

    return master


def build_master_table(
    rol1_path: Path = ROLE_PATHS["rol1"],
    rol2_path: Path = ROLE_PATHS["rol2"],
    rol3_path: Path = ROLE_PATHS["rol3"],
    output_path: Path = DEFAULT_MASTER_PATH,
) -> pd.DataFrame:
    """Lee los Parquet de los 3 roles, los valida, ensambla y guarda master_table.parquet."""
    input_paths = {"rol1": rol1_path, "rol2": rol2_path, "rol3": rol3_path}
    missing = [f"{role}: {path}" for role, path in input_paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Faltan ficheros de entrada en data/processed/:\n  - "
            + "\n  - ".join(missing)
        )

    logger.info("Leyendo features de rol1, rol2 y rol3...")
    df_rol1 = pd.read_parquet(rol1_path)
    df_rol2 = pd.read_parquet(rol2_path)
    df_rol3 = pd.read_parquet(rol3_path)

    logger.info(
        "Dimensiones de entrada -> rol1: %s | rol2: %s | rol3: %s",
        df_rol1.shape,
        df_rol2.shape,
        df_rol3.shape,
    )

    master = merge_role_dataframes(df_rol1, df_rol2, df_rol3, validate_inputs=True)
    del df_rol1, df_rol2, df_rol3
    gc.collect()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(output_path, index=False, compression="zstd")

    ram_mb = master.memory_usage(deep=True).sum() / (1024 * 1024)
    disk_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(
        "Tablón Maestro guardado en %s | shape=%s | RAM=%.1f MB | disco=%.1f MB",
        output_path,
        master.shape,
        ram_mb,
        disk_mb,
    )
    return master


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Valida y ensambla features_rol1/2/3 en master_table.parquet."
    )
    parser.add_argument("--rol1", type=Path, default=ROLE_PATHS["rol1"])
    parser.add_argument("--rol2", type=Path, default=ROLE_PATHS["rol2"])
    parser.add_argument("--rol3", type=Path, default=ROLE_PATHS["rol3"])
    parser.add_argument("--output", type=Path, default=DEFAULT_MASTER_PATH)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    build_master_table(
        rol1_path=args.rol1,
        rol2_path=args.rol2,
        rol3_path=args.rol3,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
