"""Suite de tests de contratos de datos para CreditFlow (T06)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src import contracts
from src.contracts import (
    PRIMARY_KEY,
    ROLE_PATHS,
    SENTINEL_DAYS_EMPLOYED,
    TARGET_COL,
    validate_role_dataframe,
)
from src.splits import DEFAULT_TRAIN_PATH

# Los tests unitarios validan otras reglas; el warning de valid_ids=None se prueba aparte.
pytestmark = pytest.mark.filterwarnings("ignore:.*valid_ids=None:UserWarning")


# =============================================================================
# Fixtures sintéticos (ejecutables en CI sin necesidad de descargar Kaggle)
# =============================================================================
def _make_valid_rol1(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            PRIMARY_KEY: np.arange(100_001, 100_001 + n, dtype=np.int32),
            TARGET_COL: np.array([0, 1, 0, 0, 1][:n], dtype=np.int8),
            "CODE_GENDER": pd.Series(["F", "M", "F", "F", "M"][:n], dtype="object"),
            "DAYS_BIRTH": np.array([-12000, -15000, -18000, -11000, -16000][:n], dtype=np.int32),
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


def test_rejects_satellite_exceeding_expected_train_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 3)
    errors = validate_role_dataframe(_make_valid_rol2(4), "rol2")
    assert any("Supera el máximo" in e for e in errors)


def test_rejects_target_leakage_in_rol2_and_rol3() -> None:
    df2 = _make_valid_rol2()
    df2[TARGET_COL] = np.int8(0)
    errors = validate_role_dataframe(df2, "rol2")
    assert any("Prohibido incluir 'TARGET'" in e for e in errors)


def test_rejects_null_and_invalid_target_in_rol1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)

    df_null = _make_valid_rol1()
    df_null[TARGET_COL] = df_null[TARGET_COL].astype("float32")
    df_null.loc[0, TARGET_COL] = np.nan
    errors_null = validate_role_dataframe(df_null, "rol1")
    assert any(TARGET_COL in e and "nulos" in e for e in errors_null)

    df_bad = _make_valid_rol1()
    df_bad.loc[0, TARGET_COL] = np.int8(2)
    errors_bad = validate_role_dataframe(df_bad, "rol1")
    assert any(TARGET_COL in e and "fuera de {0, 1}" in e for e in errors_bad)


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


def test_rol1_non_numeric_days_employed_does_not_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DAYS_EMPLOYED con dtype no numérico (datetime/Categorical) no debe lanzar TypeError."""
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df1_dt = _make_valid_rol1()
    df1_dt["DAYS_EMPLOYED"] = pd.date_range("2026-01-01", periods=5)
    errors_dt = validate_role_dataframe(df1_dt, "rol1")
    assert any("tipos no soportados" in e and "DAYS_EMPLOYED" in e for e in errors_dt)

    df1_cat = _make_valid_rol1()
    df1_cat["DAYS_EMPLOYED"] = pd.Categorical(["A", "B", "A", "B", "A"])
    errors_cat = validate_role_dataframe(df1_cat, "rol1")
    assert errors_cat == []


def test_rejects_duplicate_columns_without_crashing() -> None:
    df2 = pd.DataFrame(
        [[100_001, 1.0, 2.0], [100_002, 3.0, 4.0]],
        columns=[PRIMARY_KEY, "BUR_DUP", "BUR_DUP"],
    )
    errors = validate_role_dataframe(df2, "rol2")
    assert any("Columnas duplicadas" in e for e in errors)


def test_handles_nullable_dtypes_and_rejects_nullable_float64() -> None:
    df3 = pd.DataFrame(
        {
            PRIMARY_KEY: pd.Series([100_001, 100_002, 100_003], dtype="Int32"),
            "INS_CNT_NULLABLE": pd.Series([1, pd.NA, 3], dtype="Int32"),
            "POS_RATIO_OK": pd.Series([0.1, pd.NA, 0.5], dtype="Float32"),
            "CC_BAD_F64": pd.Series([0.2, pd.NA, 0.8], dtype="Float64"),
        }
    )
    errors = validate_role_dataframe(df3, "rol3")
    assert any("float64" in e and "CC_BAD_F64" in e for e in errors)
    assert not any("INS_CNT_NULLABLE" in e for e in errors)


def test_handles_pyarrow_dtypes_correctly() -> None:
    df2 = pd.DataFrame(
        {
            PRIMARY_KEY: pd.Series([100_001, 100_002, 100_003], dtype="Int32"),
            "BUR_ARROW_F32": pd.Series([0.1, None, 0.5], dtype=pd.ArrowDtype(pa.float32())),
            "BUR_ARROW_STR": pd.Series(["A", None, "B"], dtype=pd.ArrowDtype(pa.string())),
            "BUR_ARROW_F64": pd.Series([1.0, 2.0, 3.0], dtype=pd.ArrowDtype(pa.float64())),
        }
    )
    errors = validate_role_dataframe(df2, "rol2")
    assert any("float64" in e and "BUR_ARROW_F64" in e for e in errors)
    assert not any("BUR_ARROW_F32" in e for e in errors)
    assert not any("BUR_ARROW_STR" in e for e in errors)


def test_rejects_non_integer_primary_key_and_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df1 = _make_valid_rol1()
    df1[PRIMARY_KEY] = df1[PRIMARY_KEY].astype(np.float32)
    df1[TARGET_COL] = df1[TARGET_COL].astype(np.float32)

    errors = validate_role_dataframe(df1, "rol1")
    assert any(PRIMARY_KEY in e and "entero" in e for e in errors)
    assert any(TARGET_COL in e and "entero" in e for e in errors)


def test_rol1_requires_audit_cols_and_validates_custom_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df1 = _make_valid_rol1().drop(columns=["CODE_GENDER"])
    df1["CUSTOM_SIN_PREFIJO"] = np.array([1, 2, 3, 4, 5], dtype=np.int16)

    errors = validate_role_dataframe(df1, "rol1")
    assert any("CODE_GENDER" in e and "Fairness" in e for e in errors)
    assert any("prefijo permitido" in e and "CUSTOM_SIN_PREFIJO" in e for e in errors)


def test_rejects_unsupported_dtypes_without_crashing() -> None:
    df2 = _make_valid_rol2()
    df2["BUR_DATE"] = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"])
    df2["BUR_MIXED_OBJ"] = pd.Series([1, "A", 2, "B"], dtype="object")
    df2["BUR_LIST_OBJ"] = pd.Series([[1], [2], [3], [4]], dtype="object")
    df2["BUR_INT_CAT"] = pd.Categorical([1, 2, 1, 2])

    errors = validate_role_dataframe(df2, "rol2")
    assert any("tipos no soportados" in e for e in errors)
    for bad_col in ("BUR_DATE", "BUR_MIXED_OBJ", "BUR_LIST_OBJ", "BUR_INT_CAT"):
        assert any(bad_col in e for e in errors)


@pytest.mark.parametrize("bad_name", ["BUR_A\n", "123", "___", "BUR-X", "_BUR"])
def test_rejects_invalid_column_names_with_fullmatch(bad_name: str) -> None:
    df2 = _make_valid_rol2()
    df2[bad_name] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    errors = validate_role_dataframe(df2, "rol2", valid_ids=df2[PRIMARY_KEY])
    assert any("UPPER_SNAKE_CASE ASCII" in e for e in errors)


def test_rejects_non_str_column_name_without_crashing() -> None:
    df2 = _make_valid_rol2()
    df2[7] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    errors = validate_role_dataframe(df2, "rol2", valid_ids=df2[PRIMARY_KEY])
    assert any("no son str" in e for e in errors)


@pytest.mark.parametrize("role,maker", [("rol2", _make_valid_rol2), ("rol3", _make_valid_rol3)])
def test_warns_when_valid_ids_is_none_for_satellites(role: str, maker) -> None:
    with pytest.warns(UserWarning, match="valid_ids=None"):
        validate_role_dataframe(maker(), role)


def test_rejects_same_length_but_different_ids() -> None:
    df2 = _make_valid_rol2()
    errors = validate_role_dataframe(df2, "rol2", valid_ids=[1, 2, 3, 4])
    assert any("inexistentes en train" in e for e in errors)


@pytest.mark.parametrize(
    "series",
    [
        pd.Series([0.5, pd.NA, np.inf, 1.0], dtype="Float32"),
        pd.Series([0.5, pd.NA, -np.inf, 1.0], dtype="Float64"),
        pd.Series([0.5, None, np.inf, 1.0], dtype=pd.ArrowDtype(pa.float32())),
    ],
    ids=["Float32", "Float64", "Arrow-float32"],
)
def test_rejects_inf_in_nullable_and_arrow_floats(series: pd.Series) -> None:
    df2 = _make_valid_rol2()
    df2["BUR_INF"] = series
    errors = validate_role_dataframe(df2, "rol2", valid_ids=df2[PRIMARY_KEY])
    assert any("±inf" in e and "BUR_INF" in e for e in errors)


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
    if role == "rol1":
        if DEFAULT_TRAIN_PATH.exists():
            valid_ids = pd.read_parquet(
                DEFAULT_TRAIN_PATH, columns=[PRIMARY_KEY]
            )[PRIMARY_KEY]
    else:
        ref_path = (
            ROLE_PATHS["rol1"]
            if ROLE_PATHS["rol1"].exists()
            else DEFAULT_TRAIN_PATH
        )
        if ref_path.exists():
            valid_ids = pd.read_parquet(ref_path, columns=[PRIMARY_KEY])[PRIMARY_KEY]

    errors = validate_role_dataframe(df, role, valid_ids=valid_ids)
    assert errors == [], f"Fallos de contrato en {path}:\n- " + "\n- ".join(errors)

    if role == "rol1" and valid_ids is not None:
        rol1_ids = set(df[PRIMARY_KEY].astype(np.int64).tolist())
        train_ids = set(valid_ids.astype(np.int64).tolist())
        assert rol1_ids == train_ids, (
            f"Los SK_ID_CURR de {path} no coinciden exactamente con {DEFAULT_TRAIN_PATH}."
        )
