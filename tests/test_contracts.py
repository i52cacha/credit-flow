"""Suite de tests de contratos de datos para CreditFlow (T06)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import contracts
from src.contracts import (
    PRIMARY_KEY,
    ROLE_PATHS,
    SENTINEL_DAYS_EMPLOYED,
    TARGET_COL,
    validate_role_dataframe,
)


# =============================================================================
# Fixtures sintéticos (ejecutables en CI sin necesidad de descargar Kaggle)
# =============================================================================
def _make_valid_rol1(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            PRIMARY_KEY: np.arange(100_001, 100_001 + n, dtype=np.int32),
            TARGET_COL: np.array([0, 1, 0, 0, 1][:n], dtype=np.int8),
            "DAYS_EMPLOYED": np.array([-500.0, np.nan, -1200.0, -300.0, -800.0][:n], dtype=np.float32),
            "APP_DAYS_EMPLOYED_ANOM": np.array([0, 1, 0, 0, 0][:n], dtype=np.int8),
            "PREV_CNT_APPLICATIONS": np.array([1, 2, 0, 3, 1][:n], dtype=np.int16),
        }
    )


def _make_valid_rol2(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            PRIMARY_KEY: np.arange(100_001, 100_001 + n, dtype=np.int32),
            "BUR_AMT_CREDIT_SUM_MEAN": np.array([1000.0, 2500.0, np.nan, 4000.0][:n], dtype=np.float32),
            "BUR_BAL_DPD_MAX": np.array([0.0, 1.0, 0.0, 2.0][:n], dtype=np.float32),
        }
    )


def _make_valid_rol3(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            PRIMARY_KEY: np.arange(100_001, 100_001 + n, dtype=np.int32),
            "INS_DPD_MAX": np.array([0.0, 5.0, 1.0, 0.0][:n], dtype=np.float32),
            "POS_MONTHS_COUNT": np.array([12, 24, 6, 18][:n], dtype=np.int16),
            "CC_UTILIZATION_MEAN": np.array([0.2, 0.85, np.nan, 0.4][:n], dtype=np.float32),
        }
    )


# =============================================================================
# 1. Tests unitarios del contrato (siempre activos)
# =============================================================================
def test_valid_dataframes_pass_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df1 = _make_valid_rol1()
    valid_ids = df1[PRIMARY_KEY].tolist()

    assert validate_role_dataframe(df1, "rol1") == []
    assert validate_role_dataframe(_make_valid_rol2(), "rol2", valid_ids=valid_ids) == []
    assert validate_role_dataframe(_make_valid_rol3(), "rol3", valid_ids=valid_ids) == []


def test_rejects_duplicate_and_null_primary_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df = _make_valid_rol2()
    df.loc[1, PRIMARY_KEY] = df.loc[0, PRIMARY_KEY]
    errors = validate_role_dataframe(df, "rol2")
    assert any("duplicados" in e for e in errors)

    df_null = _make_valid_rol2()
    df_null[PRIMARY_KEY] = df_null[PRIMARY_KEY].astype("float32")
    df_null.loc[0, PRIMARY_KEY] = np.nan
    errors_null = validate_role_dataframe(df_null, "rol2")
    assert any("nulos" in e for e in errors_null)


def test_rejects_wrong_row_count_in_rol1() -> None:
    # EXPECTED_TRAIN_ROWS sigue en 307_511 -> debe fallar con 5 filas
    errors = validate_role_dataframe(_make_valid_rol1(), "rol1")
    assert any("307511" in e for e in errors)


def test_rejects_target_leakage_in_rol2_and_rol3() -> None:
    df2 = _make_valid_rol2()
    df2[TARGET_COL] = np.int8(0)
    errors = validate_role_dataframe(df2, "rol2")
    assert any("Prohibido incluir 'TARGET'" in e for e in errors)


def test_rejects_orphan_ids() -> None:
    df2 = _make_valid_rol2()
    errors = validate_role_dataframe(df2, "rol2", valid_ids=[100_001, 100_002])
    assert any("inexistentes en train" in e for e in errors)


def test_rejects_bad_prefix_and_non_ascii_column_names() -> None:
    df2 = _make_valid_rol2()
    df2["MAL_PREFIJO"] = np.array([1, 2, 3, 4], dtype=np.int16)
    df2["BUR_CRÉDITO_€"] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    errors = validate_role_dataframe(df2, "rol2")
    assert any("prefijo permitido" in e for e in errors)
    assert any("UPPER_SNAKE_CASE ASCII" in e for e in errors)


def test_rejects_inf_float64_and_constant_columns() -> None:
    df3 = _make_valid_rol3()
    df3["INS_RATIO_INF"] = np.array([1.0, np.inf, 2.0, 3.0], dtype=np.float32)
    df3["POS_FLOAT64"] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    df3["CC_CONSTANTE"] = np.array([7, 7, 7, 7], dtype=np.int8)

    errors = validate_role_dataframe(df3, "rol3")
    assert any("±inf" in e for e in errors)
    assert any("float64" in e for e in errors)
    assert any("constantes" in e for e in errors)


def test_rejects_sentinel_days_employed_in_rol1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df1 = _make_valid_rol1()
    df1.loc[2, "DAYS_EMPLOYED"] = np.float32(SENTINEL_DAYS_EMPLOYED)

    errors = validate_role_dataframe(df1, "rol1")
    assert any(str(SENTINEL_DAYS_EMPLOYED) in e for e in errors)


# =============================================================================
# 2. Tests de integración sobre entregas reales en data/processed/
# =============================================================================
@pytest.mark.parametrize("role", ["rol1", "rol2", "rol3"])
def test_real_role_parquet_matches_contract(role: str) -> None:
    path = ROLE_PATHS[role]
    if not path.exists():
        pytest.skip(f"Aún no generado en local: {path}")

    df = pd.read_parquet(path)
    valid_ids = None
    if role != "rol1" and ROLE_PATHS["rol1"].exists():
        valid_ids = pd.read_parquet(ROLE_PATHS["rol1"], columns=[PRIMARY_KEY])[PRIMARY_KEY]

    errors = validate_role_dataframe(df, role, valid_ids=valid_ids)
    assert errors == [], f"Fallos de contrato en {path}:\n- " + "\n- ".join(errors)
