"""Contrato de datos y esquema de columnas para CreditFlow (Fase 1 -> Fase 2)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# =============================================================================
# Constantes globales del proyecto
# =============================================================================
PRIMARY_KEY: str = "SK_ID_CURR"
TARGET_COL: str = "TARGET"
EXPECTED_TRAIN_ROWS: int = 307_511
SENTINEL_DAYS_EMPLOYED: int = 365_243

# Regex estricta para nombres compatibles con LightGBM/XGBoost
VALID_COL_REGEX = re.compile(r"^[A-Z0-9_]+$")

# Rutas estándar de entrega de Fase 1
PROCESSED_DIR = Path("data/processed")
ROLE_PATHS = {
    "rol1": PROCESSED_DIR / "features_rol1.parquet",
    "rol2": PROCESSED_DIR / "features_rol2.parquet",
    "rol3": PROCESSED_DIR / "features_rol3.parquet",
    "master": PROCESSED_DIR / "master_table.parquet",
}

# =============================================================================
# Clasificación de columnas para Fase 2 (XAI / DiCE / Fairness EU AI Act)
# =============================================================================
PROTECTED_AUDIT_COLS: tuple[str, ...] = (
    "CODE_GENDER",
    "DAYS_BIRTH",
    "APP_AGE_YEARS",
)

DICE_ACTIONABLE_COLS: tuple[str, ...] = (
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "NAME_CONTRACT_TYPE",
)

IMMUTABLE_PREFIXES: tuple[str, ...] = (
    "PREV_",
    "BUR_",
    "BUR_BAL_",
    "INS_",
    "POS_",
    "CC_",
)


@dataclass(frozen=True)
class RoleContract:
    """Reglas contractuales que debe cumplir cada fichero de features."""

    role_name: str
    allowed_prefixes: tuple[str, ...]
    require_exact_rows: bool
    allow_target: bool
    allow_raw_app_cols: bool = False
    max_float_bytes: int = 4  # Exige float32 (4 bytes)


ROLE_CONTRACTS: dict[str, RoleContract] = {
    "rol1": RoleContract(
        role_name="rol1",
        allowed_prefixes=("APP_", "PREV_"),
        require_exact_rows=True,
        allow_target=True,
        allow_raw_app_cols=True,
    ),
    "rol2": RoleContract(
        role_name="rol2",
        allowed_prefixes=("BUR_", "BUR_BAL_"),
        require_exact_rows=False,
        allow_target=False,
    ),
    "rol3": RoleContract(
        role_name="rol3",
        allowed_prefixes=("INS_", "POS_", "CC_"),
        require_exact_rows=False,
        allow_target=False,
    ),
}


def validate_role_dataframe(
    df: pd.DataFrame,
    role: str,
    valid_ids: Iterable[int] | None = None,
) -> list[str]:
    """Valida un DataFrame frente a su contrato y devuelve la lista de errores."""
    contract = ROLE_CONTRACTS[role]
    errors: list[str] = []

    # 1. Clave primaria
    if PRIMARY_KEY not in df.columns:
        errors.append(f"[{role}] Falta la columna clave '{PRIMARY_KEY}'.")
        return errors

    if df[PRIMARY_KEY].isna().any():
        errors.append(f"[{role}] '{PRIMARY_KEY}' contiene valores nulos.")
    if not df[PRIMARY_KEY].is_unique:
        n_dup = int(df[PRIMARY_KEY].duplicated().sum())
        errors.append(f"[{role}] '{PRIMARY_KEY}' tiene {n_dup} duplicados.")

    # 2. Cardinalidad y subconjunto de llaves
    if contract.require_exact_rows and len(df) != EXPECTED_TRAIN_ROWS:
        errors.append(
            f"[{role}] Se esperaban {EXPECTED_TRAIN_ROWS} filas, recibidas {len(df)}."
        )
    if not contract.require_exact_rows and len(df) > EXPECTED_TRAIN_ROWS:
        errors.append(
            f"[{role}] Supera el máximo de {EXPECTED_TRAIN_ROWS} filas ({len(df)})."
        )
    if valid_ids is not None:
        orphan_ids = set(df[PRIMARY_KEY]) - set(valid_ids)
        if orphan_ids:
            errors.append(
                f"[{role}] Contiene {len(orphan_ids)} SK_ID_CURR inexistentes en train."
            )

    # 3. Control de TARGET (anti-leakage)
    if contract.allow_target:
        if TARGET_COL not in df.columns:
            errors.append(f"[{role}] Falta la columna '{TARGET_COL}'.")
        elif not set(df[TARGET_COL].dropna().unique()).issubset({0, 1}):
            errors.append(f"[{role}] '{TARGET_COL}' tiene valores fuera de {{0, 1}}.")
    elif TARGET_COL in df.columns:
        errors.append(f"[{role}] Prohibido incluir '{TARGET_COL}' en este fichero.")

    # 4. Convención de nombres y prefijos
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        errors.append(f"[{role}] Columnas duplicadas: {dups[:5]}")

    feature_cols = [c for c in df.columns if c not in (PRIMARY_KEY, TARGET_COL)]
    bad_names = [c for c in feature_cols if not VALID_COL_REGEX.match(str(c))]
    if bad_names:
        errors.append(
            f"[{role}] Nombres no conformes a UPPER_SNAKE_CASE ASCII: {bad_names[:5]}"
        )

    if not contract.allow_raw_app_cols:
        bad_prefix = [
            c for c in feature_cols if not c.startswith(contract.allowed_prefixes)
        ]
        if bad_prefix:
            errors.append(
                f"[{role}] Columnas sin prefijo permitido "
                f"{contract.allowed_prefixes}: {bad_prefix[:5]}"
            )

    # 5. Infinitos, tipos float64 y columnas constantes
    num_df = df[feature_cols].select_dtypes(include=[np.number])
    inf_cols = [c for c in num_df.columns if np.isinf(num_df[c].to_numpy()).any()]
    if inf_cols:
        errors.append(f"[{role}] Columnas con valores ±inf: {inf_cols[:5]}")

    float64_cols = [
        c for c in feature_cols if df[c].dtype == np.float64
    ]
    if float64_cols:
        errors.append(
            f"[{role}] Columnas en float64 (convertir a float32): {float64_cols[:5]}"
        )

    const_cols = [c for c in feature_cols if df[c].nunique(dropna=True) <= 1]
    if const_cols:
        errors.append(f"[{role}] Columnas constantes (sin varianza): {const_cols[:5]}")

    # 6. Regla específica centinela 365243 en rol1
    if role == "rol1" and "DAYS_EMPLOYED" in df.columns:
        if (df["DAYS_EMPLOYED"] == SENTINEL_DAYS_EMPLOYED).any():
            errors.append(
                f"[{role}] Quedan registros con centinela DAYS_EMPLOYED == "
                f"{SENTINEL_DAYS_EMPLOYED}."
            )

    return errors
