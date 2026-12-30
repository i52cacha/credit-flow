"""Tests unitarios y de integración para src/merge_master.py (T06 / T07)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from src import contracts
from src.contracts import PRIMARY_KEY, TARGET_COL
from src.merge_master import (
    DEFAULT_MASTER_PATH,
    build_master_table,
    check_column_collisions,
    merge_role_dataframes,
    validate_master_dataframe,
    validate_rol1_ids_against_splits,
)
from src.splits import DEFAULT_SPLITS_PATH

EXPECTED_TRAIN_ROWS = contracts.EXPECTED_TRAIN_ROWS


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


# =============================================================================
# Endurecimiento de rutas, colisiones, precisión y alineación con rol1
# =============================================================================
def test_merge_collisions_checked_even_without_input_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df3 = _make_rol3()
    df3["BUR_CNT_LOANS"] = np.array([1, 2, 3], dtype=np.int16)
    with pytest.raises(ValueError, match="Colisión"):
        merge_role_dataframes(_make_rol1(), _make_rol2(), df3, validate_inputs=False)


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    paths = tuple(tmp_path / f"features_rol{i}.parquet" for i in (1, 2, 3))
    for path, df in zip(paths, (_make_rol1(), _make_rol2(), _make_rol3())):
        df.to_parquet(path, index=False, compression="zstd")
    return paths  # type: ignore[return-value]


@pytest.mark.parametrize("target", ["rol1", "rol3"])
def test_build_master_table_rejects_output_equal_to_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    p1, p2, p3 = _write_inputs(tmp_path)
    out = {"rol1": p1, "rol3": p3}[target]
    before = out.read_bytes()
    with pytest.raises(ValueError, match="coincide con la entrada"):
        build_master_table(p1, p2, p3, out)
    assert out.read_bytes() == before


@pytest.mark.parametrize("name", ["master.csv", "master", "master.parquet.bak"])
def test_build_master_table_rejects_invalid_output_suffix(tmp_path: Path, name: str) -> None:
    p1, p2, p3 = _write_inputs(tmp_path)
    with pytest.raises(ValueError, match=r"\.parquet"):
        build_master_table(p1, p2, p3, tmp_path / name)


def test_build_master_table_atomic_write_cleans_temp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    p1, p2, p3 = _write_inputs(tmp_path)
    out = tmp_path / "sub" / "master.parquet"

    def boom(self, *args, **kwargs):
        raise RuntimeError("fallo simulado")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(RuntimeError):
        build_master_table(str(p1), str(p2), str(p3), str(out))
    assert not out.exists()
    assert list(out.parent.iterdir()) == []


def test_warns_on_integer_precision_loss_above_2_pow_24(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    df2 = _make_rol2()
    df2["BUR_BIG_ID"] = np.array([2**24 + 1, 1, 2, 3], dtype=np.int64)
    with pytest.warns(UserWarning, match="BUR_BIG_ID"):
        merge_role_dataframes(_make_rol1(), df2, _make_rol3())


@pytest.mark.parametrize("variant", ["other_ids", "missing_row"])
def test_validate_rol1_ids_against_splits(tmp_path: Path, variant: str) -> None:
    ids = _make_rol1()[PRIMARY_KEY].to_numpy()
    path = tmp_path / "splits.parquet"
    if variant == "other_ids":  # misma longitud, IDs distintos
        splits_ids = ids + 1000
    else:
        splits_ids = ids[:-1]
    pd.DataFrame({PRIMARY_KEY: splits_ids}).to_parquet(path, index=False)
    assert validate_rol1_ids_against_splits(_make_rol1(), path)

    pd.DataFrame({PRIMARY_KEY: ids}).to_parquet(path, index=False)
    assert validate_rol1_ids_against_splits(_make_rol1(), path) == []


def test_build_master_table_aborts_on_splits_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    p1, p2, p3 = _write_inputs(tmp_path)
    splits = tmp_path / "splits.parquet"
    pd.DataFrame({PRIMARY_KEY: np.arange(1, 6, dtype=np.int32)}).to_parquet(splits, index=False)
    with pytest.raises(ValueError, match="splits"):
        build_master_table(p1, p2, p3, tmp_path / "m.parquet", splits_path=splits)


@pytest.mark.parametrize("mutation", ["order", "target"])
def test_validate_master_detects_misaligned_reference_rol1(mutation: str) -> None:
    ref = _make_rol1()
    master = ref.copy()
    if mutation == "order":
        master = master.iloc[::-1].reset_index(drop=True)
    else:
        master.loc[0, TARGET_COL] = np.int8(1)
    errors = validate_master_dataframe(master, expected_rows=5, reference_rol1=ref)
    assert any("no coincide" in e and "rol1" in e for e in errors)
    assert not any(
        "no coincide" in e for e in validate_master_dataframe(ref, 5, reference_rol1=ref)
    )


def test_validate_master_default_expected_rows_resolves_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    errors = validate_master_dataframe(_make_rol1())
    assert not any("Número de filas" in e for e in errors)


@pytest.mark.parametrize(
    "series",
    [
        pd.Series([0.5, pd.NA, np.inf], dtype="Float64"),
        pd.Series([0.5, None, -np.inf], dtype=pd.ArrowDtype(pa.float32())),
    ],
    ids=["Float64", "Arrow-float32"],
)
def test_validate_master_detects_inf_in_nullable_and_arrow(series: pd.Series) -> None:
    master = _make_rol1().iloc[:3].copy()
    master["BUR_INF"] = series
    errors = validate_master_dataframe(master, expected_rows=3)
    assert any("±inf" in e and "BUR_INF" in e for e in errors)


# =============================================================================
# Interoperabilidad Polars -> Parquet -> pandas -> build_master_table
# =============================================================================
def _build_from_polars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sat2: dict, sat3: dict
) -> pd.DataFrame:
    monkeypatch.setattr(contracts, "EXPECTED_TRAIN_ROWS", 5)
    p1 = tmp_path / "features_rol1.parquet"
    p2 = tmp_path / "features_rol2.parquet"
    p3 = tmp_path / "features_rol3.parquet"
    _make_rol1().to_parquet(p1, index=False, compression="zstd")
    ids = [100_001, 100_002, 100_003, 100_004]
    pl.DataFrame(
        {PRIMARY_KEY: pl.Series(ids, dtype=pl.Int32), **sat2}
    ).write_parquet(p2, compression="zstd", compression_level=3)
    pl.DataFrame(
        {PRIMARY_KEY: pl.Series(ids, dtype=pl.Int32), **sat3}
    ).write_parquet(p3, compression="zstd", compression_level=3)
    return build_master_table(p1, p2, p3, tmp_path / "master.parquet")


def test_polars_interop_valid_dtypes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    master = _build_from_polars(
        tmp_path,
        monkeypatch,
        sat2={
            "BUR_I32": pl.Series([1, 2, 3, 4], dtype=pl.Int32),
            "BUR_F32": pl.Series([1.0, None, float("nan"), 2.0], dtype=pl.Float32),
            "BUR_BOOL": pl.Series([True, False, True, False], dtype=pl.Boolean),
            "BUR_CAT": pl.Series(["a", "b", "a", "b"], dtype=pl.Categorical),
        },
        sat3={"INS_ENUM": pl.Series(["x", "y", "x", "y"], dtype=pl.Enum(["x", "y"]))},
    )
    assert len(master) == 5
    assert master["BUR_F32"].dtype == np.float32
    assert isinstance(master["BUR_CAT"].dtype, pd.CategoricalDtype)
    assert isinstance(master["INS_ENUM"].dtype, pd.CategoricalDtype)


@pytest.mark.parametrize(
    "column",
    [
        pl.Series("BUR_BAD", [1, None, 3, 4], dtype=pl.Int32),
        pl.Series("BUR_BAD", [True, None, False, True], dtype=pl.Boolean),
        pl.Series("BUR_BAD", [None, None, None, None], dtype=pl.Null),
        pl.Series("BUR_BAD", [1, 2, 3, 4], dtype=pl.Decimal(10, 2)),
        pl.Series("BUR_BAD", [1.0, float("inf"), 2.0, 3.0], dtype=pl.Float32),
        pl.Series("BUR_BAD", [1.0, float("-inf"), 2.0, 3.0], dtype=pl.Float32),
    ],
    ids=["Int32-nulls", "Boolean-nulls", "Null", "Decimal", "Float32-inf", "Float32--inf"],
)
def test_polars_interop_rejected_dtypes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, column: pl.Series
) -> None:
    with pytest.raises(ValueError):
        _build_from_polars(
            tmp_path,
            monkeypatch,
            sat2={column.name: column},
            sat3={"INS_OK": pl.Series([0.0, 5.0, 1.0, 2.0], dtype=pl.Float32)},
        )
