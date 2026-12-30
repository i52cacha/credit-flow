"""Contrato de datos y esquema de columnas para CreditFlow (Fase 1 -> Fase 2)."""

from __future__ import annotations

import re
import warnings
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
VALID_COL_REGEX = re.compile(r"[A-Z][A-Z0-9_]*")  # usar siempre con fullmatch

# Rutas estándar de entrega de Fase 1
PROCESSED_DIR = Path("data/processed")
ROLE_PATHS = {
    "rol1": PROCESSED_DIR / "features_rol1.parquet",
    "rol2": PROCESSED_DIR / "features_rol2.parquet",
    "rol3": PROCESSED_DIR / "features_rol3.parquet",
    "master": PROCESSED_DIR / "master_table.parquet",
}

# =============================================================================
# Metadatos mínimos obligatorios para auditoría Fairness (ADR-003 / Rol 3 - T14)
# Nota: la política de exclusión en entrenamiento y la identificación de proxies
# quedan pendientes de consenso en ADR-003 junto a Rol 3 (T14).
# =============================================================================
REQUIRED_AUDIT_COLS_ROL1: tuple[str, ...] = (
    "CODE_GENDER",
    "DAYS_BIRTH",
)

# 120 columnas predictoras crudas permitidas sin prefijo en features_rol1.parquet
RAW_APPLICATION_TRAIN_COLS: frozenset[str] = frozenset(
    {
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "CNT_CHILDREN",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "NAME_TYPE_SUITE",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE",
        "REGION_POPULATION_RELATIVE",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH",
        "OWN_CAR_AGE",
        "FLAG_MOBIL",
        "FLAG_EMP_PHONE",
        "FLAG_WORK_PHONE",
        "FLAG_CONT_MOBILE",
        "FLAG_PHONE",
        "FLAG_EMAIL",
        "OCCUPATION_TYPE",
        "CNT_FAM_MEMBERS",
        "REGION_RATING_CLIENT",
        "REGION_RATING_CLIENT_W_CITY",
        "WEEKDAY_APPR_PROCESS_START",
        "HOUR_APPR_PROCESS_START",
        "REG_REGION_NOT_LIVE_REGION",
        "REG_REGION_NOT_WORK_REGION",
        "LIVE_REGION_NOT_WORK_REGION",
        "REG_CITY_NOT_LIVE_CITY",
        "REG_CITY_NOT_WORK_CITY",
        "LIVE_CITY_NOT_WORK_CITY",
        "ORGANIZATION_TYPE",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "APARTMENTS_AVG",
        "BASEMENTAREA_AVG",
        "YEARS_BEGINEXPLUATATION_AVG",
        "YEARS_BUILD_AVG",
        "COMMONAREA_AVG",
        "ELEVATORS_AVG",
        "ENTRANCES_AVG",
        "FLOORSMAX_AVG",
        "FLOORSMIN_AVG",
        "LANDAREA_AVG",
        "LIVINGAPARTMENTS_AVG",
        "LIVINGAREA_AVG",
        "NONLIVINGAPARTMENTS_AVG",
        "NONLIVINGAREA_AVG",
        "APARTMENTS_MODE",
        "BASEMENTAREA_MODE",
        "YEARS_BEGINEXPLUATATION_MODE",
        "YEARS_BUILD_MODE",
        "COMMONAREA_MODE",
        "ELEVATORS_MODE",
        "ENTRANCES_MODE",
        "FLOORSMAX_MODE",
        "FLOORSMIN_MODE",
        "LANDAREA_MODE",
        "LIVINGAPARTMENTS_MODE",
        "LIVINGAREA_MODE",
        "NONLIVINGAPARTMENTS_MODE",
        "NONLIVINGAREA_MODE",
        "APARTMENTS_MEDI",
        "BASEMENTAREA_MEDI",
        "YEARS_BEGINEXPLUATATION_MEDI",
        "YEARS_BUILD_MEDI",
        "COMMONAREA_MEDI",
        "ELEVATORS_MEDI",
        "ENTRANCES_MEDI",
        "FLOORSMAX_MEDI",
        "FLOORSMIN_MEDI",
        "LANDAREA_MEDI",
        "LIVINGAPARTMENTS_MEDI",
        "LIVINGAREA_MEDI",
        "NONLIVINGAPARTMENTS_MEDI",
        "NONLIVINGAREA_MEDI",
        "FONDKAPREMONT_MODE",
        "HOUSETYPE_MODE",
        "TOTALAREA_MODE",
        "WALLSMATERIAL_MODE",
        "EMERGENCYSTATE_MODE",
        "OBS_30_CNT_SOCIAL_CIRCLE",
        "DEF_30_CNT_SOCIAL_CIRCLE",
        "OBS_60_CNT_SOCIAL_CIRCLE",
        "DEF_60_CNT_SOCIAL_CIRCLE",
        "DAYS_LAST_PHONE_CHANGE",
        "FLAG_DOCUMENT_2",
        "FLAG_DOCUMENT_3",
        "FLAG_DOCUMENT_4",
        "FLAG_DOCUMENT_5",
        "FLAG_DOCUMENT_6",
        "FLAG_DOCUMENT_7",
        "FLAG_DOCUMENT_8",
        "FLAG_DOCUMENT_9",
        "FLAG_DOCUMENT_10",
        "FLAG_DOCUMENT_11",
        "FLAG_DOCUMENT_12",
        "FLAG_DOCUMENT_13",
        "FLAG_DOCUMENT_14",
        "FLAG_DOCUMENT_15",
        "FLAG_DOCUMENT_16",
        "FLAG_DOCUMENT_17",
        "FLAG_DOCUMENT_18",
        "FLAG_DOCUMENT_19",
        "FLAG_DOCUMENT_20",
        "FLAG_DOCUMENT_21",
        "AMT_REQ_CREDIT_BUREAU_HOUR",
        "AMT_REQ_CREDIT_BUREAU_DAY",
        "AMT_REQ_CREDIT_BUREAU_WEEK",
        "AMT_REQ_CREDIT_BUREAU_MON",
        "AMT_REQ_CREDIT_BUREAU_QRT",
        "AMT_REQ_CREDIT_BUREAU_YEAR",
    }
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


def float_byte_width(dtype: object) -> int | None:
    """Devuelve el ancho en bytes si dtype es flotante (NumPy, nullable pandas o PyArrow)."""
    if not pd.api.types.is_float_dtype(dtype):
        return None
    if isinstance(dtype, pd.ArrowDtype):
        return dtype.pyarrow_dtype.bit_width // 8
    numpy_dtype = getattr(dtype, "numpy_dtype", dtype)
    return np.dtype(numpy_dtype).itemsize


# Alias interno de compatibilidad
_float_byte_width = float_byte_width


def is_supported_feature_series(series: pd.Series) -> bool:
    """Comprueba que la serie tenga un dtype compatible con Parquet y el motor ML."""
    dtype = series.dtype
    if (
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_integer_dtype(dtype)
        or pd.api.types.is_float_dtype(dtype)
    ):
        return True
    if isinstance(dtype, pd.CategoricalDtype):
        return all(isinstance(v, str) for v in dtype.categories)
    if isinstance(dtype, pd.StringDtype):
        return True
    if isinstance(dtype, pd.ArrowDtype):
        return bool(
            pd.api.types.is_string_dtype(dtype)
            and not pd.api.types.is_object_dtype(dtype)
        )
    if pd.api.types.is_object_dtype(dtype):
        return pd.api.types.infer_dtype(series, skipna=True) in ("string", "empty")
    return False


def validate_role_dataframe(
    df: pd.DataFrame,
    role: str,
    valid_ids: Iterable[int] | None = None,
) -> list[str]:
    """Valida un DataFrame frente a su contrato y devuelve la lista de errores."""
    contract = ROLE_CONTRACTS[role]
    errors: list[str] = []

    # 0. Columnas duplicadas (retorno temprano para evitar que df[col] devuelva un DataFrame)
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        errors.append(f"[{role}] Columnas duplicadas: {dups[:5]}")
        return errors

    # 1. Clave primaria
    if PRIMARY_KEY not in df.columns:
        errors.append(f"[{role}] Falta la columna clave '{PRIMARY_KEY}'.")
        return errors

    pk_dtype = df[PRIMARY_KEY].dtype
    if not pd.api.types.is_integer_dtype(pk_dtype) or pd.api.types.is_bool_dtype(pk_dtype):
        errors.append(
            f"[{role}] '{PRIMARY_KEY}' debe ser de tipo entero (recibido: {pk_dtype})."
        )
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
    if valid_ids is None and role in ("rol2", "rol3"):
        warnings.warn(
            f"[{role}] valid_ids=None: no se comprueban IDs huérfanos frente a rol1/train.",
            UserWarning,
            stacklevel=2,
        )
    if valid_ids is not None:
        orphan_ids = set(df[PRIMARY_KEY].dropna().tolist()) - set(valid_ids)
        if orphan_ids:
            errors.append(
                f"[{role}] Contiene {len(orphan_ids)} SK_ID_CURR inexistentes en train."
            )

    # 3. Control de TARGET (anti-leakage)
    if contract.allow_target:
        if TARGET_COL not in df.columns:
            errors.append(f"[{role}] Falta la columna '{TARGET_COL}'.")
        else:
            target_dtype = df[TARGET_COL].dtype
            if not pd.api.types.is_integer_dtype(target_dtype) or pd.api.types.is_bool_dtype(
                target_dtype
            ):
                errors.append(
                    f"[{role}] '{TARGET_COL}' debe ser entero binario (recibido: {target_dtype})."
                )
            if df[TARGET_COL].isna().any():
                errors.append(f"[{role}] '{TARGET_COL}' contiene valores nulos.")
            if not set(df[TARGET_COL].dropna().unique().tolist()).issubset({0, 1}):
                errors.append(f"[{role}] '{TARGET_COL}' tiene valores fuera de {{0, 1}}.")
    elif TARGET_COL in df.columns:
        errors.append(f"[{role}] Prohibido incluir '{TARGET_COL}' en este fichero.")

    # 4. Convención de nombres y prefijos
    feature_cols = [c for c in df.columns if c not in (PRIMARY_KEY, TARGET_COL)]
    non_str_names = [c for c in feature_cols if not isinstance(c, str)]
    if non_str_names:
        errors.append(
            f"[{role}] Nombres de columna que no son str: {non_str_names[:5]}"
        )
    str_cols = [c for c in feature_cols if isinstance(c, str)]
    bad_names = [c for c in str_cols if not VALID_COL_REGEX.fullmatch(c)]
    if bad_names:
        errors.append(
            f"[{role}] Nombres no conformes a UPPER_SNAKE_CASE ASCII: {bad_names[:5]}"
        )

    if contract.allow_raw_app_cols:
        bad_prefix = [
            c
            for c in str_cols
            if not c.startswith(contract.allowed_prefixes)
            and c not in RAW_APPLICATION_TRAIN_COLS
        ]
    else:
        bad_prefix = [
            c for c in str_cols if not c.startswith(contract.allowed_prefixes)
        ]
    if bad_prefix:
        errors.append(
            f"[{role}] Columnas sin prefijo permitido "
            f"{contract.allowed_prefixes}: {bad_prefix[:5]}"
        )

    # 5. Tipos soportados, infinitos, flotantes > max_float_bytes (float64) y constantes
    unsupported_col_names = {
        c for c in feature_cols if not is_supported_feature_series(df[c])
    }
    if unsupported_col_names:
        unsupported_desc = [
            f"{c}:{df[c].dtype}" for c in feature_cols if c in unsupported_col_names
        ]
        errors.append(
            f"[{role}] Columnas con tipos no soportados por el motor ML: "
            f"{unsupported_desc[:5]}"
        )

    supported_feature_cols = [
        c for c in feature_cols if c not in unsupported_col_names
    ]

    float_cols = [
        c for c in supported_feature_cols if pd.api.types.is_float_dtype(df[c].dtype)
    ]
    inf_cols = [
        c
        for c in float_cols
        if np.isinf(df[c].to_numpy(dtype=np.float64, na_value=np.nan)).any()
    ]
    if inf_cols:
        errors.append(f"[{role}] Columnas con valores ±inf: {inf_cols[:5]}")

    oversized_float_cols = [
        c
        for c in float_cols
        if (float_byte_width(df[c].dtype) or 0) > contract.max_float_bytes
    ]
    if oversized_float_cols:
        errors.append(
            f"[{role}] Columnas en float64 (> {contract.max_float_bytes} bytes; "
            f"convertir a float32): {oversized_float_cols[:5]}"
        )

    const_cols = [
        c for c in supported_feature_cols if df[c].nunique(dropna=True) <= 1
    ]
    if const_cols:
        errors.append(f"[{role}] Columnas constantes (sin varianza): {const_cols[:5]}")

    # 6. Reglas específicas de rol1 (centinela 365243 y metadatos Fairness ADR-003)
    if role == "rol1":
        missing_audit = [c for c in REQUIRED_AUDIT_COLS_ROL1 if c not in df.columns]
        if missing_audit:
            errors.append(
                f"[{role}] Faltan columnas obligatorias para auditoría Fairness (ADR-003): "
                f"{missing_audit}"
            )
        if (
            "DAYS_EMPLOYED" in supported_feature_cols
            and pd.api.types.is_numeric_dtype(df["DAYS_EMPLOYED"].dtype)
            and not pd.api.types.is_bool_dtype(df["DAYS_EMPLOYED"].dtype)
        ):
            if df["DAYS_EMPLOYED"].eq(SENTINEL_DAYS_EMPLOYED).fillna(False).any():
                errors.append(
                    f"[{role}] Quedan registros con centinela DAYS_EMPLOYED == "
                    f"{SENTINEL_DAYS_EMPLOYED}."
                )

    return errors
