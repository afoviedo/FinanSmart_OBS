#!/usr/bin/env python3
"""
Script para regenerar el dataset unificado SIN DATA LEAKAGE.
Filtra pagos solo hasta fecha_corte para evitar usar información futura.
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 60)
print("REGENERACIÓN DE DATASET - SIN DATA LEAKAGE")
print("=" * 60)

DATA_DIR = Path(__file__).resolve().parents[2] / "1_Data" / "Processed"
OUTPUT_PATH = DATA_DIR / "training_dataset_unificado.csv"

print(f"\nDirectorio de datos: {DATA_DIR}")
print(f"Archivo de salida: {OUTPUT_PATH}")

# Cargar datos
print("\n[1/6] Cargando archivos CSV...")
clients = pd.read_csv(DATA_DIR / "clients_clean.csv")
current_apps = pd.read_csv(
    DATA_DIR / "current_applications_clean.csv",
    parse_dates=["fecha_solicitud"],
)
payments = pd.read_csv(
    DATA_DIR / "payments_clean.csv",
    parse_dates=["fecha_periodo", "fecha_pago"],
)
credit_history = pd.read_csv(DATA_DIR / "credit_history_clean.csv")
documents = pd.read_csv(
    DATA_DIR / "documents.csv",
    parse_dates=["fecha_emision", "fecha_expiracion", "fecha_recepcion"],
)
targets = pd.read_csv(DATA_DIR / "targets.csv")

print(f"  ✓ clients: {clients.shape}")
print(f"  ✓ current_apps: {current_apps.shape}")
print(f"  ✓ payments: {payments.shape}")
print(f"  ✓ credit_history: {credit_history.shape}")
print(f"  ✓ documents: {documents.shape}")
print(f"  ✓ targets: {targets.shape}")

# Features de aplicaciones
print("\n[2/6] Procesando features de aplicaciones...")
apps_features = (
    current_apps.sort_values("fecha_solicitud", ascending=False)
    .drop_duplicates(subset="id_solicitud")
)

cols_to_keep = [
    "id_cliente",
    "id_solicitud",
    "id_credito",
    "fecha_solicitud",
    "proposito_prestamo",
    "monto_solicitado",
    "duracion_meses",
    "tasa_interes_ofrecida",
    "cuota_mensual",
    "ratio_dti",
    "ratio_monto_ingreso",
    "categoria_riesgo",
    "pd_estimada",
    "indicador_incumplimiento",
]
apps_features = apps_features[cols_to_keep]
apps_features = apps_features.rename(
    columns={
        c: f"app_{c}"
        for c in apps_features.columns
        if c not in ["id_cliente", "id_solicitud"]
    }
)
print(f"  ✓ Features de aplicaciones: {apps_features.shape}")

# CORRECCIÓN DE DATA LEAKAGE: Filtrar pagos
print("\n[3/6] CORRIGIENDO DATA LEAKAGE - Filtrando pagos...")
targets_cutoff = targets[["id_prestamo", "fecha_corte"]].copy()
targets_cutoff["fecha_corte"] = pd.to_datetime(targets_cutoff["fecha_corte"])

payments_with_cutoff = payments.merge(
    targets_cutoff, on="id_prestamo", how="left"
)

# Filtrar pagos SOLO hasta fecha_corte
payments_historical = payments_with_cutoff[
    payments_with_cutoff["fecha_periodo"] < payments_with_cutoff["fecha_corte"]
].copy()

total_payments = len(payments_with_cutoff)
historical_payments = len(payments_historical)
filtered_payments = total_payments - historical_payments

print(f"  ✓ Pagos totales: {total_payments:,}")
print(f"  ✓ Pagos históricos (antes de fecha_corte): {historical_payments:,}")
print(f"  ✓ Pagos filtrados (data leakage eliminado): {filtered_payments:,}")
print(f"  ✓ Porcentaje filtrado: {100 * filtered_payments / total_payments:.2f}%")

# Calcular features de pagos SOLO con pagos históricos
payments_aug = payments_historical.assign(
    ratio_pagado_facturado=lambda df: np.where(
        df["monto_facturado"] == 0,
        np.nan,
        df["monto_pagado"] / df["monto_facturado"],
    ),
    flag_atraso=lambda df: (df["estado_pago"] == "atrasado").astype(int),
)

payments_features = (
    payments_aug.groupby("id_prestamo")
    .agg(
        pay_id_cliente=("id_cliente", "first"),
        pay_id_solicitud=("id_solicitud", "first"),
        pay_num_periodos=("indice_periodo", "count"),
        pay_total_facturado=("monto_facturado", "sum"),
        pay_total_pagado=("monto_pagado", "sum"),
        pay_ratio_mean=("ratio_pagado_facturado", "mean"),
        pay_atraso_promedio=("dias_atraso", "mean"),
        pay_atraso_max=("dias_atraso", "max"),
        pay_flag_30=("flag_30_dias", "max"),
        pay_flag_60=("flag_60_dias", "max"),
        pay_flag_prepago=("flag_prepago", "max"),
        pay_flag_castigo=("flag_castigo", "max"),
        pay_mora_ratio=("flag_atraso", "mean"),
    )
    .reset_index()
)
payments_features["pay_gap_pagado_vs_facturado"] = (
    payments_features["pay_total_pagado"] - payments_features["pay_total_facturado"]
)
print(f"  ✓ Features de pagos: {payments_features.shape}")

# Features de historial crediticio
print("\n[4/6] Procesando features de historial crediticio...")
credit_features = (
    credit_history.groupby("id_cliente")
    .agg(
        credit_num_creditos=("id_credito", "nunique"),
        credit_monto_total=("monto_credito", "sum"),
        credit_monto_promedio=("monto_credito", "mean"),
        credit_tasa_media=("tasa_interes", "mean"),
        credit_morosidad_max=("tasa_morosidad", "max"),
        credit_utilizacion_media=("utilizacion_credito", "mean"),
        credit_pagos_atrasados=("pagos_atrasados", "sum"),
        credit_incumplimientos_previos=("incumplimiento_previo", "sum"),
        credit_score_promedio=("puntaje_credito_sim", "mean"),
    )
    .reset_index()
)
print(f"  ✓ Features de historial: {credit_features.shape}")

# Features de documentos
print("\n[5/6] Procesando features de documentos...")
docs_clean = documents.copy()

float_cols = ["ocr_confianza", "puntaje_alteracion"]
binary_cols = ["comprobante_domicilio_valido", "duplicado_detectado"]
flag_cols = ["campos_inconsistentes"]

for col in float_cols:
    docs_clean[col] = pd.to_numeric(docs_clean[col], errors="coerce")

for col in binary_cols:
    docs_clean[col] = (
        docs_clean[col]
        .replace({"Sí": 1, "No": 0, True: 1, False: 0})
        .fillna(0)
        .astype(int)
    )

for col in flag_cols:
    docs_clean[col] = (
        docs_clean[col]
        .fillna("")
        .apply(lambda x: 0 if x == "" else len(str(x).split(",")))
    )

doc_summary = (
    docs_clean.groupby("id_cliente")
    .agg(
        doc_total=("id_documento", "count"),
        doc_avg_confianza=("ocr_confianza", "mean"),
        doc_max_alteracion=("puntaje_alteracion", "max"),
        doc_avg_alteracion=("puntaje_alteracion", "mean"),
        doc_valid_address=("comprobante_domicilio_valido", "max"),
        doc_flag_duplicado=("duplicado_detectado", "max"),
        doc_flag_inconsistencias=("campos_inconsistentes", "max"),
    )
    .reset_index()
)

doc_type_counts = (
    docs_clean.pivot_table(
        index="id_cliente",
        columns="tipo_documento",
        values="id_documento",
        aggfunc="count",
        fill_value=0,
    )
    .add_prefix("doc_count_")
    .reset_index()
)

doc_features = doc_summary.merge(doc_type_counts, how="left", on="id_cliente")
print(f"  ✓ Features de documentos: {doc_features.shape}")

# Unificar dataset
print("\n[6/6] Unificando dataset...")
target_cols = [
    "id_cliente",
    "id_prestamo",
    "id_solicitud",
    "flag_default",
    "flag_30_dias",
    "flag_60_dias",
    "flag_90_dias",
    "lgd",
    "ead_en_default",
    "split",
]
target_features = targets[target_cols].copy()

base = target_features.merge(apps_features, on=["id_cliente", "id_solicitud"], how="left")

dataset = (
    base.merge(clients, on="id_cliente", how="left")
    .merge(payments_features, on="id_prestamo", how="left")
    .merge(credit_features, on="id_cliente", how="left")
    .merge(doc_features, on="id_cliente", how="left")
)

cols_to_drop = ["pay_id_cliente", "pay_id_solicitud"]
dataset = dataset.drop(columns=[c for c in cols_to_drop if c in dataset.columns])

# Limpiar valores nulos
numeric_cols = dataset.select_dtypes(include=[np.number]).columns
categorical_cols = dataset.select_dtypes(include=["object"]).columns.difference(
    ["id_cliente"]
)

dataset[numeric_cols] = dataset[numeric_cols].fillna(0)
dataset[categorical_cols] = dataset[categorical_cols].fillna("Desconocido")

print(f"  ✓ Dataset final: {dataset.shape}")

# Guardar
print(f"\n[GUARDANDO] Dataset unificado en: {OUTPUT_PATH}")
dataset.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 60)
print("✓ DATASET REGENERADO EXITOSAMENTE")
print("=" * 60)
print(f"✓ Filas: {dataset.shape[0]:,}")
print(f"✓ Columnas: {dataset.shape[1]}")
print(f"✓ Data leakage corregido: {filtered_payments:,} pagos filtrados")
print(f"✓ Archivo guardado: {OUTPUT_PATH}")
print("=" * 60)

