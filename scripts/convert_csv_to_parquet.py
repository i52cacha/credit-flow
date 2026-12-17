"""Convierte las 7 tablas de Home Credit a Parquet (zstd) en data/interim/.

Si existen CSV en data/raw/, los usa directamente. Si data/raw/ está vacía,
descarga los ficheros automáticamente mediante kagglehub.
"""

from pathlib import Path
import polars as pl

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/interim")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SKIP_FILES = {
    "HomeCredit_columns_description.csv",
    "sample_submission.csv"
}


def resolve_source_dir() -> Path:
    """Devuelve data/raw/ si contiene CSV; si no, descarga vía kagglehub."""
    local_csvs = [p for p in RAW_DIR.glob("*.csv") if p.name not in SKIP_FILES]
    if local_csvs:
        print(f"Usando CSV locales en {RAW_DIR}/")
        return RAW_DIR

    import kagglehub

    print("data/raw/ sin CSV de datos. Descargando con kagglehub...")
    return Path(kagglehub.competition_download("home-credit-default-risk"))


def main() -> None:
    source_dir = resolve_source_dir()
    for csv_path in sorted(source_dir.glob("*.csv")):
        if csv_path.name in SKIP_FILES:
            print(f"Omitiendo: {csv_path.name}")
            continue

        out_path = OUT_DIR / f"{csv_path.stem}.parquet"
        print(f"Convirtiendo {csv_path.name} -> {out_path.name} ...")
        pl.scan_csv(
            csv_path,
            encoding="utf8-lossy",
            infer_schema_length=None,
        ).sink_parquet(
            out_path,
            compression="zstd",
            compression_level=3,
        )
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  OK ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
