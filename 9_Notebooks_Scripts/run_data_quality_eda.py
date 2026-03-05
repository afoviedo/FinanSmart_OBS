#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CLI helper to execute the 01_data_quality_eda.ipynb notebook using repo-relative paths.
Generates an HTML report (and optionally stores the executed notebook) under 8_Reports/.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_NOTEBOOK = Path("5_Notebooks/01_data_quality_eda.ipynb")
DEFAULT_REPORT_DIR = Path("8_Reports/data_quality")


def find_repo_root(start: Path) -> Path:
    current = start.resolve()
    for path in [current, *current.parents]:
        if (path / ".git").exists() or (path / "README.md").exists():
            if (path / "1_Data").exists():
                return path
    raise RuntimeError("Unable to locate FinanSmart-AI repository root.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ejecuta el cuaderno 01_data_quality_eda.ipynb y genera el reporte HTML."
    )
    parser.add_argument(
        "--notebook",
        default=str(DEFAULT_NOTEBOOK),
        help="Ruta al cuaderno .ipynb que se debe ejecutar.",
    )
    parser.add_argument(
        "--out-html",
        default=None,
        help="Ruta de salida del reporte HTML (por defecto se guarda en 8_Reports/data_quality/).",
    )
    parser.add_argument(
        "--store-executed-nb",
        default=None,
        help="Ruta opcional para guardar el notebook ya ejecutado.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Timeout (segundos) para la ejecución del cuaderno.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    repo_root = find_repo_root(Path(__file__).resolve())
    notebook_path = (repo_root / args.notebook).resolve()
    if not notebook_path.exists():
        raise FileNotFoundError(f"No se encontró el notebook en {notebook_path}")

    report_dir = DEFAULT_REPORT_DIR if args.out_html is None else Path(args.out_html).parent
    report_dir = (repo_root / report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    if args.out_html:
        html_path = (repo_root / args.out_html).resolve()
        output_name = html_path.name
        output_dir = html_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = report_dir
        output_name = "FinanSmart_Data_Quality_Report.html"

    cmd = [
        sys.executable,
        "-m",
        "nbconvert",
        "--to",
        "html",
        "--execute",
        f"--ExecutePreprocessor.timeout={args.timeout}",
        "--output",
        output_name,
        "--output-dir",
        str(output_dir),
        str(notebook_path),
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)

    print("[INFO] Ejecutando notebook de data quality…")
    subprocess.run(cmd, check=True, cwd=repo_root, env=env)
    print(f"[OK] Reporte generado en {output_dir / output_name}")

    if args.store_executed_nb:
        executed_path = (repo_root / args.store_executed_nb).resolve()
        executed_path.parent.mkdir(parents=True, exist_ok=True)
        cmd_nb = [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            f"--ExecutePreprocessor.timeout={args.timeout}",
            "--output",
            executed_path.name,
            "--output-dir",
            str(executed_path.parent),
            str(notebook_path),
        ]
        subprocess.run(cmd_nb, check=True, cwd=repo_root, env=env)
        print(f"[OK] Notebook ejecutado guardado en {executed_path}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"[ERROR] Falló la ejecución del cuaderno (returncode={exc.returncode})", file=sys.stderr)
        sys.exit(exc.returncode)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

