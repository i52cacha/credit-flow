"""Convierte las 7 tablas de Home Credit a Parquet (zstd) en data/interim/.

Si existen CSV en data/raw/, los usa directamente. Si data/raw/ está vacía,
descarga los ficheros automáticamente mediante kagglehub (dependencia opcional).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import polars as pl

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/interim")

SKIP_FILES = {
    "HomeCredit_columns_description.csv",
    "sample_submission.csv",
}


def resolve_source_dir() -> Path:
    """Devuelve data/raw/ si contiene CSV; si no, descarga vía kagglehub."""
    local_csvs = [p for p in RAW_DIR.glob("*.csv") if p.name not in SKIP_FILES]
    if local_csvs:
        print(f"Usando CSV locales en {RAW_DIR}/")
        return RAW_DIR

    try:
        import kagglehub
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "data/raw/ no contiene CSV de datos y 'kagglehub' no está instalado. "
            "Coloca los CSV en data/raw/ (desde Kaggle o Drive del equipo) "
            "o instala la dependencia opcional con: pip install kagglehub"
        ) from exc

    print("data/raw/ sin CSV de datos. Descargando con kagglehub...")
    return Path(kagglehub.competition_download("home-credit-default-risk"))


def optimize_schema(schema: pl.Schema) -> dict[str, pl.DataType]:
    """Reduce Int64 -> Int32 y Float64 -> Float32 para ahorrar RAM."""
    overrides: dict[str, pl.DataType] = {}
    for col_name, dtype in schema.items():
        if dtype == pl.Int64:
            overrides[col_name] = pl.Int32
        elif dtype == pl.Float64:
            overrides[col_name] = pl.Float32
    return overrides


def convert_all_csvs(source_dir: Path, out_dir: Path, overwrite: bool = False) -> None:
    """Convierte todos los CSV válidos de source_dir a Parquet (zstd) en streaming.

    Si el Parquet destino ya existe y ``overwrite`` es False, se omite. La escritura
    es atómica (temporal ``.parquet.tmp`` + ``os.replace``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(source_dir.glob("*.csv"))

    if not csv_files:
        print(f"No se encontraron archivos CSV en: {source_dir}")
        return

    print(f"Se encontraron {len(csv_files)} archivos CSV. Iniciando conversión...\n")

    for csv_path in csv_files:
        if csv_path.name in SKIP_FILES:
            print(f"Omitiendo: {csv_path.name}\n")
            continue

        out_path = out_dir / f"{csv_path.stem}.parquet"
        if out_path.exists() and not overwrite:
            print(f"Omitiendo {csv_path.name}: {out_path} ya existe (usa --overwrite).\n")
            continue

        start_time = time.perf_counter()
        csv_bytes = csv_path.stat().st_size
        if csv_bytes <= 0:
            raise ValueError(f"El CSV {csv_path} está vacío (0 bytes).")
        csv_size_mb = csv_bytes / (1024 * 1024)

        print(f"Procesando: {csv_path.name} ({csv_size_mb:.1f} MB)...")

        # utf8-lossy y Float32 (ahorro de memoria) son intencionales; "XNA"/"NA" se conservan intactos.
        # 1. Inferir esquema completo sin cargar datos en RAM
        raw_schema = pl.scan_csv(
            csv_path,
            encoding="utf8-lossy",
            infer_schema_length=None,
        ).collect_schema()
        schema_overrides = optimize_schema(raw_schema)

        lazy = pl.scan_csv(
            csv_path,
            encoding="utf8-lossy",
            schema=raw_schema,
        )
        if lazy.head(1).collect().height == 0:
            raise ValueError(f"El CSV {csv_path} no contiene filas de datos (solo cabecera).")

        # 2. Reutilizar el esquema inferido, aplicar downcast y escribir en streaming
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        try:
            lazy.cast(schema_overrides).sink_parquet(
                tmp_path,
                compression="zstd",
                compression_level=3,
                maintain_order=True,
                row_group_size=500_000,
                statistics=True,
            )
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        elapsed = time.perf_counter() - start_time
        pq_size_mb = out_path.stat().st_size / (1024 * 1024)
        ratio = (1 - (pq_size_mb / csv_size_mb)) * 100 if csv_size_mb > 0 else 0.0

        print(
            f"  -> Completado en {elapsed:.1f}s | "
            f"Parquet: {pq_size_mb:.1f} MB (Ahorro: {ratio:.1f}%)\n"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convierte los CSV de Home Credit a Parquet.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Sobrescribe los Parquet ya existentes."
    )
    args = parser.parse_args(argv)
    source_dir = resolve_source_dir()
    convert_all_csvs(source_dir, OUT_DIR, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
