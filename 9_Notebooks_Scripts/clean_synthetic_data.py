#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Limpia los CSV sintéticos eliminando filas con valores nulos y deja versiones *_clean en 1_Data/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def find_repo_root(start: Path) -> Path:
    current = start.resolve()
    for path in [current, *current.parents]:
        if (path / ".git").exists() or (path / "README.md").exists():
            if (path / "1_Data").exists():
                return path
    raise RuntimeError("No se encontró FinanSmart-AI en el árbol de directorios.")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera versiones limpias (sin nulos) de los CSV en 1_Data/Synthetic_data"
    )
    parser.add_argument(
        "--input-dir",
        default="1_Data/Synthetic_data",
        help="Directorio con los CSV originales (por defecto 1_Data/Synthetic_data)",
    )
    parser.add_argument(
        "--output-dir",
        default="1_Data",
        help="Directorio donde guardar los archivos *_clean.csv (por defecto 1_Data/)",
    )
    parser.add_argument(
        "--suffix",
        default="_clean",
        help="Sufijo a añadir al nombre del archivo (por defecto _clean)",
    )
    parser.add_argument(
        "--drop-thresh",
        type=float,
        default=1.0,
        help="Proporción mínima de celdas no nulas para conservar una fila (1.0 elimina cualquier fila con nulos).",
    )
    return parser.parse_args()


def main() -> None:
    args = get_args()

    repo_root = find_repo_root(Path(__file__))
    input_dir = (repo_root / args.input_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        print(f"[WARN] No se encontraron CSV en {input_dir}")
        return

    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] No se pudo leer {csv_path.name}: {exc}")
            continue

        initial_rows = len(df)
        if args.drop_thresh >= 1.0:
            df_clean = df.dropna()
        else:
            required = max(1, int(df.shape[1] * args.drop_thresh))
            df_clean = df.dropna(thresh=required)

        output_path = output_dir / f"{csv_path.stem}{args.suffix}.csv"
        df_clean.to_csv(output_path, index=False)
        print(
            f"[OK] {csv_path.name} → {output_path.name} (filas {initial_rows} -> {len(df_clean)})"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

