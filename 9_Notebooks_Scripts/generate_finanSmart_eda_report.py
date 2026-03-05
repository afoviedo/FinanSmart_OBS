#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""CLI utility to generate un informe EDA interactivo para datasets FinanSmart."""
# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
import os
from textwrap import dedent
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
from plotly.graph_objects import Figure


def _ordered_union(seqs: Sequence[Iterable[str]]) -> List[str]:
    """Return unique elements preserving first appearance order."""
    seen: Dict[str, None] = {}
    for seq in seqs:
        for item in seq:
            if item not in seen:
                seen[item] = None
    return list(seen)


def detect_types(
    df: pd.DataFrame,
    max_card_cat: int = 50,
    treat_bool_as_cat: bool = True,
) -> Tuple[List[str], List[str], List[str]]:
    """Return candidate numeric, categorical and datetime columns."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    bool_cols: List[str] = []
    if treat_bool_as_cat:
        bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
        numeric = [c for c in numeric if c not in bool_cols]

    low_card_numeric = [
        c for c in numeric if df[c].nunique(dropna=True) <= max_card_cat
    ]
    numeric = [c for c in numeric if c not in low_card_numeric]

    categorical_candidates = _ordered_union(
        [
            df.select_dtypes(include=["object", "category", "string"]).columns.tolist(),
            bool_cols,
            low_card_numeric,
        ]
    )

    datetime_guess: List[str] = []
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            datetime_guess.append(column)
            continue
        if series.dtype in ("object", "string"):
            try:
                parsed = pd.to_datetime(series, errors="raise", utc=False)
            except (ValueError, TypeError, OverflowError):
                continue
            else:
                datetime_guess.append(column)
                df[column] = parsed

    categorical = [
        c for c in categorical_candidates if c not in datetime_guess
    ]

    return numeric, categorical, datetime_guess


def fig_missingness(df: pd.DataFrame) -> Figure:
    miss = df.isna().sum().sort_values(ascending=False)
    if not miss.any():
        raise ValueError("No missing values")
    rate = (miss / len(df) * 100).round(2)
    data = pd.DataFrame(
        {"column": miss.index, "missing": miss.values, "pct": rate.values}
    )
    fig = px.bar(
        data,
        x="column",
        y="missing",
        hover_data={"pct": True},
        title="Valores faltantes por columna",
    )
    fig.update_layout(xaxis_tickangle=-45, margin=dict(l=20, r=20, t=60, b=100))
    return fig


def fig_distribution_numeric(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    max_cols: int = 12,
) -> List[Figure]:
    figs: List[Figure] = []
    for col in numeric_cols[:max_cols]:
        clean_series = df[col].dropna()
        if clean_series.empty:
            continue
        clean_df = clean_series.to_frame(name=col)
        fig = px.histogram(
            clean_df,
            x=col,
            nbins=40,
            marginal="box",
            title=f"Distribución: {col}",
        )
        fig.update_layout(margin=dict(l=20, r=20, t=60, b=60))
        figs.append(fig)
    return figs


def fig_box_numeric(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    max_cols: int = 12,
) -> List[Figure]:
    figs: List[Figure] = []
    for col in numeric_cols[:max_cols]:
        if df[col].dropna().empty:
            continue
        fig = px.box(df, y=col, points="outliers", title=f"Boxplot: {col}")
        fig.update_layout(margin=dict(l=20, r=20, t=60, b=60))
        figs.append(fig)
    return figs


def fig_bar_categorical(
    df: pd.DataFrame,
    cat_cols: Sequence[str],
    max_cols: int = 10,
    topk: int = 20,
) -> List[Figure]:
    figs: List[Figure] = []
    for col in cat_cols[:max_cols]:
        series = df[col]
        value_counts = (
            series.astype("string").fillna("<NA>").value_counts(dropna=False).head(topk)
        )
        if value_counts.empty:
            continue
        vc = value_counts.rename_axis(col).reset_index(name="count")
        fig = px.bar(vc, x=col, y="count", title=f"Top {topk} categorías: {col}")
        fig.update_layout(xaxis_tickangle=-30, margin=dict(l=20, r=20, t=60, b=80))
        figs.append(fig)
    return figs


def fig_corr_heatmap(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
) -> Figure | None:
    if len(numeric_cols) < 2:
        return None
    corr = df[numeric_cols].corr(numeric_only=True)
    if corr.isna().all().all():
        return None
    fig = px.imshow(
        corr,
        text_auto=False,
        title="Matriz de correlación (Pearson)",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=60))
    return fig


def fig_target_relationships(
    df: pd.DataFrame,
    target: str,
    numeric_cols: Sequence[str],
    cat_cols: Sequence[str],
    max_num: int = 8,
    max_cat: int = 6,
) -> List[Figure]:
    figs: List[Figure] = []
    if target not in df.columns:
        return figs

    target_is_numeric = pd.api.types.is_numeric_dtype(df[target])

    if target_is_numeric:
        for col in [c for c in numeric_cols if c != target][:max_num]:
            if df[col].dropna().empty:
                continue
            fig = px.scatter(
                df,
                x=col,
                y=target,
                trendline="ols",
                title=f"{col} vs {target}",
            )
            fig.update_layout(margin=dict(l=20, r=20, t=60, b=60))
            figs.append(fig)
        for col in [c for c in cat_cols if c != target][:max_cat]:
            if df[col].dropna().empty:
                continue
            fig = px.box(
                df,
                x=col,
                y=target,
                points=False,
                title=f"{target} por {col}",
            )
            fig.update_layout(xaxis_tickangle=-30, margin=dict(l=20, r=20, t=60, b=80))
            figs.append(fig)
    else:
        for col in [c for c in numeric_cols if c != target][:max_num]:
            if df[col].dropna().empty:
                continue
            fig = px.box(
                df,
                x=target,
                y=col,
                points="outliers",
                title=f"{col} por {target}",
            )
            fig.update_layout(margin=dict(l=20, r=20, t=60, b=60))
            figs.append(fig)
        for col in [c for c in cat_cols if c != target][:max_cat]:
            ct = (
                df[[col, target]]
                .value_counts(dropna=False)
                .rename("count")
                .reset_index()
            )
            if ct.empty:
                continue
            fig = px.bar(
                ct,
                x=col,
                y="count",
                color=target,
                title=f"{col} vs {target} (conteo)",
            )
            fig.update_layout(xaxis_tickangle=-30, margin=dict(l=20, r=20, t=60, b=80))
            figs.append(fig)
    return figs


def html_wrap(sections: Sequence[Dict[str, object]], title: str) -> str:
    toc_items = "\n".join(
        [f'<li><a href="#{s["id"]}">{s["title"]}</a></li>' for s in sections]
    )
    body = []
    for section in sections:
        body.append(f'<section id="{section["id"]}" class="section"><h2>{section["title"]}</h2>')
        for block in section["blocks"]:
            body.append(block)
        body.append("</section>")
    body_html = "\n".join(body)

    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
  :root {{
    --bg:#0b0e14; --card:#111522; --ink:#e6e6e6; --muted:#9aa5b1; --accent:#ffb86c;
  }}
  body {{ margin:0; font-family:Inter,system-ui,Segoe UI,Roboto,Arial; background:var(--bg); color:var(--ink); }}
  header {{ position:sticky; top:0; backdrop-filter:saturate(140%) blur(8px);
           background:rgba(11,14,20,.75); border-bottom:1px solid #1c2130; z-index:10; }}
  .wrap {{ max-width:1200px; margin:0 auto; padding:14px 18px; }}
  h1 {{ font-size:22px; margin:6px 0; }}
  main {{ max-width:1200px; margin:0 auto; padding:16px 18px 80px; }}
  .container {{ display:grid; grid-template-columns:280px 1fr; gap:18px; }}
  nav {{ position:sticky; top:62px; align-self:start; background:var(--card); border:1px solid #1e2333; border-radius:14px; padding:14px; }}
  nav h3 {{ margin:6px 0 10px; font-size:14px; color:var(--muted) }}
  nav ul {{ list-style:none; padding:0; margin:0; }}
  nav li {{ margin:8px 0; }}
  nav a {{ color:var(--ink); text-decoration:none; }}
  nav a:hover {{ color:var(--accent); }}
  .section {{ background:var(--card); border:1px solid #1e2333; border-radius:16px; padding:14px; margin-bottom:18px; }}
  h2 {{ font-size:18px; margin:8px 0 10px; }}
  .cardgrid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:12px; }}
  .stat {{ background:#0f1424; border:1px solid #21263a; border-radius:14px; padding:12px; }}
  .stat h4 {{ margin:4px 0 8px; font-weight:600; color:var(--muted); }}
  .muted {{ color:var(--muted); font-size:13px; }}
  footer {{ color:var(--muted); font-size:12px; text-align:center; padding:18px; }}
</style>
</head>
<body>
  <header><div class="wrap"><h1>FinanSmart – Exploratory Data Analysis (EDA)</h1></div></header>
  <main>
    <div class="container">
      <nav>
        <h3>Contenido</h3>
        <ul>
          {toc_items}
        </ul>
      </nav>
      <div>
        {body_html}
      </div>
    </div>
  </main>
  <footer>Reporte generado automáticamente con Plotly – © FinanSmart</footer>
</body>
</html>"""


def plot_div(fig: Figure | None, idx: int) -> str:
    if fig is None:
        return ""
    return pio.to_html(
        fig,
        include_plotlyjs=False,
        full_html=False,
        div_id=f"fig_{idx}",
    )


def _format_feature_list(features: Sequence[str], limit: int = 6) -> str:
    if not features:
        return "–"
    clipped = ", ".join(features[:limit])
    if len(features) > limit:
        clipped = f"{clipped}, …"
    return clipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Generar FinanSmart_EDA_Report.html")
    parser.add_argument("--input", "-i", required=True, help="Ruta al CSV (dataset)")
    parser.add_argument("--target", "-t", default=None, help="Variable objetivo")
    parser.add_argument("--sep", default=",", help="Separador del CSV")
    parser.add_argument("--encoding", default="utf-8", help="Encoding del CSV")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Número de filas aleatorias a muestrear antes del análisis",
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Semilla para el muestreo"
    )
    parser.add_argument(
        "--max-num-cols",
        type=int,
        default=12,
        help="Máximo de columnas numéricas por sección",
    )
    parser.add_argument(
        "--max-cat-cols",
        type=int,
        default=10,
        help="Máximo de columnas categóricas por sección",
    )
    parser.add_argument(
        "--target-max-num",
        type=int,
        default=8,
        help="Máximo de columnas numéricas contra el target",
    )
    parser.add_argument(
        "--target-max-cat",
        type=int,
        default=6,
        help="Máximo de columnas categóricas contra el target",
    )
    parser.add_argument(
        "--max-cardinality",
        type=int,
        default=50,
        help="Cardinalidad máxima para tratar numéricas como categóricas",
    )
    parser.add_argument(
        "--out",
        "-o",
        default="./reports/FinanSmart_EDA_Report.html",
        help="Ruta HTML de salida",
    )
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input, sep=args.sep, encoding=args.encoding)
    except FileNotFoundError as exc:
        raise SystemExit(f"[ERROR] Archivo no encontrado: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[ERROR] No se pudo leer el CSV: {exc}") from exc

    if args.sample:
        if args.sample <= 0:
            raise SystemExit("[ERROR] --sample debe ser positivo.")
        if len(df) > args.sample:
            df = df.sample(args.sample, random_state=args.random_state)

    n_rows, n_cols = df.shape

    numeric_cols, cat_cols, dt_guess = detect_types(
        df,
        max_card_cat=args.max_cardinality,
        treat_bool_as_cat=True,
    )

    overview_cards = dedent(
        f"""
      <div class="cardgrid">
        <div class="stat"><h4>Filas</h4><div style="font-size:28px;">{n_rows:,}</div></div>
        <div class="stat"><h4>Columnas</h4><div style="font-size:28px;">{n_cols:,}</div></div>
        <div class="stat"><h4>Numéricas</h4><div style="font-size:28px;">{len(numeric_cols)}</div><div class="muted">{_format_feature_list(numeric_cols)}</div></div>
        <div class="stat"><h4>Categóricas</h4><div style="font-size:28px;">{len(cat_cols)}</div><div class="muted">{_format_feature_list(cat_cols)}</div></div>
        <div class="stat"><h4>Fechas</h4><div style="font-size:28px;">{len(dt_guess)}</div><div class="muted">{_format_feature_list(dt_guess)}</div></div>
      </div>
    """
    )

    sections: List[Dict[str, object]] = [
        {"id": "overview", "title": "Overview", "blocks": [overview_cards]}
    ]

    idx = 0

    if df.isna().any().any():
        sections.append(
            {
                "id": "missing",
                "title": "Valores faltantes",
                "blocks": [plot_div(fig_missingness(df), idx)],
            }
        )
        idx += 1

    num_hists = fig_distribution_numeric(df, numeric_cols, max_cols=args.max_num_cols)
    if num_hists:
        blocks = []
        for offset, figure in enumerate(num_hists, start=idx):
            html_block = plot_div(figure, offset)
            if html_block:
                blocks.append(html_block)
        sections.append(
            {
                "id": "num_dist",
                "title": "Distribuciones numéricas (Histogramas + Box)",
                "blocks": blocks,
            }
        )
        idx += len(blocks)

    num_boxes = fig_box_numeric(df, numeric_cols, max_cols=args.max_num_cols)
    if num_boxes:
        blocks = []
        for offset, figure in enumerate(num_boxes, start=idx):
            html_block = plot_div(figure, offset)
            if html_block:
                blocks.append(html_block)
        sections.append(
            {"id": "num_box", "title": "Outliers (Boxplots)", "blocks": blocks}
        )
        idx += len(blocks)

    cat_topk = 20 if args.sample is None else min(20, args.sample)
    cat_bars = fig_bar_categorical(
        df,
        cat_cols,
        max_cols=args.max_cat_cols,
        topk=cat_topk,
    )
    if cat_bars:
        blocks = []
        for offset, figure in enumerate(cat_bars, start=idx):
            html_block = plot_div(figure, offset)
            if html_block:
                blocks.append(html_block)
        sections.append(
            {
                "id": "cat",
                "title": "Categóricas (Top-k frecuencias)",
                "blocks": blocks,
            }
        )
        idx += len(blocks)

    corr_fig = fig_corr_heatmap(df, numeric_cols)
    if corr_fig:
        sections.append(
            {"id": "corr", "title": "Correlaciones", "blocks": [plot_div(corr_fig, idx)]}
        )
        idx += 1

    if args.target:
        rel_figs = fig_target_relationships(
            df,
            args.target,
            numeric_cols,
            cat_cols,
            max_num=args.target_max_num,
            max_cat=args.target_max_cat,
        )
        if rel_figs:
            blocks = []
            for offset, figure in enumerate(rel_figs, start=idx):
                html_block = plot_div(figure, offset)
                if html_block:
                    blocks.append(html_block)
            if blocks:
                sections.append(
                    {
                        "id": "target",
                        "title": f"Relaciones con la variable objetivo ({args.target})",
                        "blocks": blocks,
                    }
                )
            idx += len(blocks)

    html = html_wrap(sections, title="FinanSmart EDA Report")
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[OK] Reporte generado: {out_path}")


if __name__ == "__main__":
    main()

