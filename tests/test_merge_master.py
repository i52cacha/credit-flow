"""Tests unitarios y de integración para src/merge_master.py (T06 / T07)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import contracts
from src.contracts import EXPECTED_TRAIN_ROWS, PRIMARY_KEY, TARGET_COL
from src.merge_master import (
    DEFAULT_MASTER_PATH,
    build_master_table,
    check_column_collisions,
    merge_role_dataframes,
    validate_master_dataframe,
)
from src.splits import DEFAULT_SPLITS_PATH


def _make_rol1() -> pd.DataFrame:
    return pd.DataFrame(
        {
            PRIMARY_KEY: np.array([100_001, 100_002, 100_003, 100_004, 100_005], dtype=np.int32),
            TARGET_COL: np.array([0, 1, 0, 0, 1], dtype=np.int8),
            "DAYS_EMPLOYED": np.array([-500.0, np.nan, -1200.0, -300.0, -800.0], dtype=np.float32),
            "APP_DAYS_EMPLOYED_ANOM": np.array([0, 1, 0, 0, 0], dtype=np.int8),
            "APP_MACRO_SECTOR": pd.Categorical(
                ["Finanzas", "Industria", "Otros", "Finanzas", "Industria"]
            ),
            "PREV_CNT_APPLICATIONS": np.array([1, 2, 0, 3, 1], dtype=np.int16),
            "CODE_GENDER": pd.Series(["F", "M", "F", "F", "M"], dtype="object"),
            "DAYS_BIRTH": np.array([-12000, -15000, -18000, -11000, -16000], dtype=np.int32),
        }
    )


def _make_rol2() -> pd.DataFrame:
    # Solo 4 de los 5 clientes tienen historial de buró -> fuerza NaN en LEFT JOIN
    return pd.DataFrame(
        {
            PRIMARY_KEY: np.array([100_001, 100_002, 100_003, 100_004], dtype=np.int32),
            "BUR_AMT_CREDIT_SUM_MEAN": np.array([1000.0, 2500.0, np.nan, 4000.0], dtype=np.float32),
            "BUR_CNT_LOANS": np.array([2, 5, 1, 3], dtype=np.int16),
        }
    )


def _make_rol3() -> pd.DataFrame:
    # Solo 3 clientes tienen historial interno
    return pd.DataFrame(
        {
            PRIMARY_KEY: np.array([100_001, 100_003, 100_005], dtype=np.int32),
            "INS_DPD_MAX": np.array([0.0, 5.0, 1.0], dtype=np.float32),
            "POS_MONTHS_COUNT": np.array([12, 24, 6], dtype=np.int16),
            "CC_UTILIZATION_MEAN": np.array([0.2, 0.85, np.nan], dtype=np.float32),
        }
    )


def test_merge_role_dataframes_preserves_rows_and_downcasts_float32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)

    master = merge_role_dataframes(_make_rol1(), _make_rol2(), _make_rol3())

    assert len(master) == 5
    assert master[PRIMARY_KEY].is_unique
    assert master[PRIMARY_KEY].dtype == np.int32
    assert isinstance(master["APP_MACRO_SECTOR"].dtype, pd.CategoricalDtype)
    # Las columnas enteras con NaN tras LEFT JOIN deben bajar de float64 -> float32
    assert master["BUR_CNT_LOANS"].dtype == np.float32
    assert master["POS_MONTHS_COUNT"].dtype == np.float32
    assert master.select_dtypes(include=["float64"]).empty
    # Cliente 100_005 sin match en rol2 debe tener NaN en columnas de buró
    row_missing = master.loc[master[PRIMARY_KEY] == 100_005].iloc[0]
    assert pd.isna(row_missing["BUR_CNT_LOANS"])


def test_merge_rejects_column_collisions() -> None:
    df2 = _make_rol2()
    df3 = _make_rol3()
    df3["BUR_CNT_LOANS"] = np.array([1, 2, 3], dtype=np.int16)

    errors = check_column_collisions({"rol2": df2, "rol3": df3})
    assert any("Colisión" in e and "BUR_CNT_LOANS" in e for e in errors)


def test_merge_aborts_on_contract_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df2_bad = _make_rol2()
    df2_bad[TARGET_COL] = np.int8(0)  # Prohibido en rol2

    with pytest.raises(ValueError, match="Se aborta el ensamblaje"):
        merge_role_dataframes(_make_rol1(), df2_bad, _make_rol3())


def test_merge_aborts_cleanly_on_duplicated_primary_key_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Una columna SK_ID_CURR duplicada en rol1 debe reportar fallo de contrato sin crash de pandas."""
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df1_dup_pk = pd.concat([_make_rol1(), _make_rol1()[[PRIMARY_KEY]]], axis=1)

    with pytest.raises(ValueError, match="Columnas duplicadas"):
        merge_role_dataframes(df1_dup_pk, _make_rol2(), _make_rol3())


def test_validate_master_dataframe_detects_schema_and_numeric_violations() -> None:
    bad_master = pd.DataFrame(
        {
            PRIMARY_KEY: np.array([100_001, 100_001, 100_003], dtype=np.int32),
            TARGET_COL: np.array([0, 1, 2], dtype=np.int8),
            "BUR_RATIO_F64": np.array([1.0, np.inf, 2.5], dtype=np.float64),
        }
    )

    errors = validate_master_dataframe(bad_master, expected_rows=5)
    assert any("Número de filas incorrecto" in e for e in errors)
    assert any("duplicados" in e for e in errors)
    assert any("no binarios" in e for e in errors)
    assert any("Fairness" in e and "CODE_GENDER" in e for e in errors)
    assert any("float64" in e for e in errors)
    assert any("±inf" in e for e in errors)


def test_validate_master_dataframe_detects_non_integer_pk_target_and_bad_names() -> None:
    bad_master = pd.DataFrame(
        {
            PRIMARY_KEY: np.array([100_001.0, 100_002.0, 100_003.0], dtype=np.float32),
            TARGET_COL: np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "DAYS_BIRTH": np.array([-12000, -15000, -18000], dtype=np.int32),
            "bur_nombre_mal": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        }
    )

    errors = validate_master_dataframe(bad_master, expected_rows=3)
    assert any(PRIMARY_KEY in e and "entero" in e for e in errors)
    assert any(TARGET_COL in e and "entero binario" in e for e in errors)
    assert any("CODE_GENDER" in e and "Fairness" in e for e in errors)
    assert any("UPPER_SNAKE_CASE" in e and "bur_nombre_mal" in e for e in errors)


def test_build_master_table_end_to_end_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)

    p1 = tmp_path / "features_rol1.parquet"
    p2 = tmp_path / "features_rol2.parquet"
    p3 = tmp_path / "features_rol3.parquet"
    out = tmp_path / "master_table.parquet"

    _make_rol1().to_parquet(p1, index=False, compression="zstd")
    _make_rol2().to_parquet(p2, index=False, compression="zstd")
    _make_rol3().to_parquet(p3, index=False, compression="zstd")

    master = build_master_table(p1, p2, p3, out)

    assert out.exists()
    reloaded = pd.read_parquet(out)
    assert reloaded.shape == master.shape == (5, 13)
    assert reloaded.select_dtypes(include=["float64"]).empty


def test_build_master_table_raises_when_files_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Faltan ficheros de entrada"):
        build_master_table(
            rol1_path=tmp_path / "missing1.parquet",
            rol2_path=tmp_path / "missing2.parquet",
            rol3_path=tmp_path / "missing3.parquet",
            output_path=tmp_path / "master.parquet",
        )


def test_merge_handles_int64_primary_key_in_satellite_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserva el dtype int32 de rol1 aunque rol2 o rol3 lleguen con SK_ID_CURR en int64."""
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df1 = _make_rol1()
    df2 = _make_rol2()
    df3 = _make_rol3()
    df2[PRIMARY_KEY] = df2[PRIMARY_KEY].astype(np.int64)
    df3[PRIMARY_KEY] = df3[PRIMARY_KEY].astype(np.int64)

    master = merge_role_dataframes(df1, df2, df3)
    assert len(master) == 5
    assert master[PRIMARY_KEY].dtype == np.int32
    assert master["BUR_CNT_LOANS"].notna().sum() == 4
    assert master["POS_MONTHS_COUNT"].notna().sum() == 3


def test_merge_handles_nullable_dtypes_and_bool_satellite_columns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserva dtypes nullables (Int32/Float32/boolean) y evita promoción de bool a object en LEFT JOIN."""
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df1 = _make_rol1()
    df2 = _make_rol2()
    df3 = _make_rol3()

    df2["BUR_HAS_OVERDUE"] = np.array([True, False, True, False], dtype=bool)
    df2["BUR_CNT_NULLABLE"] = pd.Series([1, pd.NA, 3, 2], dtype="Int32")
    df3["INS_RATIO_NULLABLE"] = pd.Series([0.1, pd.NA, 0.5], dtype="Float32")
    df3["POS_FLAG_NULLABLE"] = pd.Series([True, pd.NA, False], dtype="boolean")

    master = merge_role_dataframes(df1, df2, df3)

    assert str(master["BUR_HAS_OVERDUE"].dtype) == "boolean"
    assert pd.isna(master.loc[master[PRIMARY_KEY] == 100_005, "BUR_HAS_OVERDUE"].iloc[0])
    assert str(master["BUR_CNT_NULLABLE"].dtype) == "Int32"
    assert str(master["INS_RATIO_NULLABLE"].dtype) == "Float32"
    assert str(master["POS_FLAG_NULLABLE"].dtype) == "boolean"
    assert validate_master_dataframe(master, expected_rows=5) == []

    # Verificar round-trip limpio a Parquet
    out_path = tmp_path / "master_nullable.parquet"
    master.to_parquet(out_path, index=False, compression="zstd")
    reloaded = pd.read_parquet(out_path)
    assert validate_master_dataframe(reloaded, expected_rows=5) == []


def test_validate_master_dataframe_detects_nullable_float64_nullable_inf_and_unsupported_dtypes() -> None:
    bad_master = pd.DataFrame(
        {
            PRIMARY_KEY: np.array([100_001, 100_002, 100_003], dtype=np.int32),
            TARGET_COL: np.array([0, 1, 0], dtype=np.int8),
            "CODE_GENDER": pd.Series(["F", "M", "F"], dtype="object"),
            "DAYS_BIRTH": np.array([-12000, -15000, -18000], dtype=np.int32),
            "BUR_NULLABLE_F64": pd.Series([1.0, pd.NA, 2.5], dtype="Float64"),
            "INS_NULLABLE_INF": pd.Series([0.5, pd.NA, np.inf], dtype="Float32"),
            "POS_BAD_DATE": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
            "CC_BOOL_OBJ": pd.Series([True, False, np.nan], dtype="object"),
        }
    )

    errors = validate_master_dataframe(bad_master, expected_rows=3)
    assert any("float64" in e and "BUR_NULLABLE_F64" in e for e in errors)
    assert any("±inf" in e and "INS_NULLABLE_INF" in e for e in errors)
    assert any("tipos no soportados" in e and "POS_BAD_DATE" in e for e in errors)
    assert any("tipos no soportados" in e and "CC_BOOL_OBJ" in e for e in errors)


@pytest.mark.skipif(
    not DEFAULT_MASTER_PATH.exists(),
    reason="data/processed/master_table.parquet aún no generado en local",
)
def test_real_master_table_matches_contract_and_splits() -> None:
    """Valida el Tablón Maestro real cuando exista en local (T07)."""
    master = pd.read_parquet(DEFAULT_MASTER_PATH)

    errors = validate_master_dataframe(master, expected_rows=EXPECTED_TRAIN_ROWS)
    assert errors == [], "Errores en master_table.parquet:\n" + "\n".join(errors)

    cols = list(master.columns)
    assert any(c.startswith(("APP_", "PREV_")) for c in cols), "Faltan columnas de rol1 (APP_/PREV_)."
    assert any(c.startswith(("BUR_", "BUR_BAL_")) for c in cols), "Faltan columnas de rol2 (BUR_/BUR_BAL_)."
    assert any(c.startswith(("INS_", "POS_", "CC_")) for c in cols), "Faltan columnas de rol3 (INS_/POS_/CC_)."

    # Metadatos obligatorios para auditoría Fairness (ADR-003)
    assert "CODE_GENDER" in cols and "DAYS_BIRTH" in cols

    # Alineación exacta de claves con splits.parquet (ADR-001)
    if DEFAULT_SPLITS_PATH.exists():
        splits_ids = set(
            pd.read_parquet(DEFAULT_SPLITS_PATH, columns=[PRIMARY_KEY])[PRIMARY_KEY]
            .astype(np.int64)
            .tolist()
        )
        master_ids = set(master[PRIMARY_KEY].astype(np.int64).tolist())
        assert master_ids == splits_ids, "Los SK_ID_CURR de master_table no coinciden con splits.parquet."
