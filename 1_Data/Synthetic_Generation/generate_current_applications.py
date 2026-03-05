#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinanSmart S.A. – Synthetic Data Generator (Current Applications) v1.0
Genera un CSV con solicitudes de crédito vigentes enlazadas con clients.csv.

Variables generadas:
- id_solicitud
- id_cliente (FK a clients.csv)
- id_credito
- fecha_solicitud
- proposito_prestamo
- monto_solicitado
- duracion_meses
- tasa_interes_ofrecida
- cuota_mensual
- ratio_dti
- ratio_monto_ingreso
- categoria_riesgo
- recomendacion_aprobacion
- pd_estimada
- indicador_incumplimiento
- version_caracteristicas

Uso:
    python generate_current_applications.py --n_apps 8000 --seed 7
    python generate_current_applications.py --pd_threshold 0.28 --target_rate 0.20
    python generate_current_applications.py --clients ../Synthetic_data/clients.csv --out ../Synthetic_data/current_applications.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
import math
from datetime import datetime, timedelta

# -------------------------
# Constantes y helpers
# -------------------------

LOAN_PURPOSES = ["Consumo", "Educación", "Vehículo", "Vivienda", "Negocio"]
LOAN_PURPOSE_PROBS = [0.45, 0.10, 0.20, 0.15, 0.10]
FEATURES_VERSION = "v1.0"

def clipped_normal(mean, std, lower, upper, size):
    """Genera valores de una distribución normal recortada dentro de [lower, upper]."""
    x = np.random.normal(mean, std, size)
    return np.clip(x, lower, upper)

def categorical(choices, probs=None, size=1):
    """Genera categorías aleatorias con probabilidades opcionales."""
    if probs is None:
        probs = np.ones(len(choices)) / len(choices)
    return np.random.choice(choices, p=probs, size=size)

def calculate_monthly_installment(principal, annual_rate, months):
    """
    Calcula la cuota mensual usando fórmula de anualidad.
    installment = P * (r * (1 + r)^n) / ((1 + r)^n - 1)
    donde r = tasa mensual = annual_rate / 12
    """
    if months == 0 or annual_rate == 0:
        return principal / max(months, 1)
    
    monthly_rate = annual_rate / 12.0
    if monthly_rate == 0:
        return principal / months
    
    # Fórmula de anualidad
    numerator = monthly_rate * (1 + monthly_rate) ** months
    denominator = (1 + monthly_rate) ** months - 1
    installment = principal * (numerator / denominator)
    
    return float(installment)

def calculate_score_base(row):
    """
    Calcula un score base (no observable) para determinar riesgo.
    score_raw = 100
              + 25 * income_stability_index
              + 0.015 * ingreso_verificado
              - 2.0 * dti_ratio * 100
              + region_rating * 2
              + f(education_level)
              + f(employment_type)
              - dependents * 1.5
    """
    score = 100.0
    
    # Income stability
    score += 25.0 * row['indice_estabilidad_ingreso']
    
    # Verified income (normalized)
    score += 0.015 * row['ingreso_verificado']
    
    # DTI ratio (penaliza alto DTI)
    score -= 2.0 * row.get('dti_ratio', 0.3) * 100
    
    # Region rating
    score += row['calificacion_region'] * 2.0
    
    # Education level
    edu_map = {
        "Primaria": -6,
        "Secundaria": 0,
        "Universidad": 4,
        "Posgrado": 8
    }
    score += edu_map.get(row['nivel_educativo'], 0)
    
    # Employment type
    emp_map = {
        "Permanente": 6,
        "Temporal": -8,
        "Independiente": -2
    }
    score += emp_map.get(row['tipo_empleo'], 0)
    
    # Dependents (penaliza)
    score -= row['dependientes'] * 1.5
    
    return score

def calculate_pd_estimated(score_raw, dti_ratio, noise_std=0.4):
    """
    Calcula probabilidad de default usando función logística.
    pd_estimated = 1 / (1 + exp(-(a + b * score_raw + c * dti_ratio + ε)))
    """
    a = 1.5
    b = -0.03
    c = 0.8
    
    # Ruido aleatorio
    epsilon = np.random.normal(0, noise_std)
    
    # Logit
    logit = a + b * score_raw + c * dti_ratio + epsilon
    
    # PD (probabilidad de default)
    prob_default = 1.0 / (1.0 + math.exp(-logit))
    
    # Clip a rango razonable
    prob_default = float(np.clip(prob_default, 0.01, 0.85))
    
    return prob_default

def calculate_interest_rate(pd_estimated):
    """
    Mapea PD a tasa de interés ofrecida (5% a 40%).
    Con ligera aleatoriedad para realismo.
    """
    # Mapeo lineal base: PD 0.01 -> 5%, PD 0.85 -> 40%
    base_rate = 5.0 + (pd_estimated - 0.01) / (0.85 - 0.01) * (40.0 - 5.0)
    
    # Añadir aleatoriedad (±2%)
    noise = np.random.normal(0, 1.0)
    rate = base_rate + noise
    
    # Clip al rango [5, 40]
    rate = float(np.clip(rate, 5.0, 40.0))
    
    return rate

def get_risk_tier(pd_estimated):
    """
    Asigna risk_tier por quintiles de PD.
    A: mejor (menor PD), E: peor (mayor PD)
    """
    if pd_estimated < 0.17:
        return "A"
    elif pd_estimated < 0.34:
        return "B"
    elif pd_estimated < 0.51:
        return "C"
    elif pd_estimated < 0.68:
        return "D"
    else:
        return "E"

def generate_application_date(n):
    """
    Genera fechas de solicitud en los últimos 18 meses.
    Distribución sesgada a los últimos 6 meses.
    Nota: Asume que np.random ya está inicializado con la semilla correcta.
    """
    end_date = datetime.now()
    
    dates = []
    for _ in range(n):
        # 70% probabilidad en últimos 6 meses, 30% en meses 6-18
        if np.random.rand() < 0.7:
            # Últimos 6 meses
            days_ago = np.random.uniform(0, 6*30)
        else:
            # Meses 6-18
            days_ago = np.random.uniform(6*30, 18*30)
        
        app_date = end_date - timedelta(days=int(days_ago))
        dates.append(app_date.strftime("%Y-%m-%d"))
    
    return dates

def make_application_ids(n, prefix="A"):
    """Genera IDs únicos para aplicaciones."""
    return [f"{prefix}{i:07d}" for i in range(1, n + 1)]

def make_loan_ids(n, prefix="L"):
    """Genera IDs únicos para préstamos."""
    return [f"{prefix}{i:08d}" for i in range(1, n + 1)]

# -------------------------
# Generación principal
# -------------------------

def generate_applications(
    clients_df,
    n_apps=None,
    apps_per_client_mean=1.2,
    pd_threshold=0.25,
    target_rate=None,
    seed=42
):
    """
    Genera un DataFrame con solicitudes de crédito vigentes.
    
    Args:
        clients_df: DataFrame con datos de clientes
        n_apps: Número total de aplicaciones (si se especifica, ignora apps_per_client_mean)
        apps_per_client_mean: Promedio de aplicaciones por cliente
        pd_threshold: Umbral de PD para aprobación (default: 0.25)
        target_rate: Tasa objetivo de defaults (opcional, para recalibrar)
        seed: Semilla aleatoria
    
    Returns:
        DataFrame con las columnas especificadas
    """
    np.random.seed(seed)
    
    n_clients = len(clients_df)
    
    # Determinar número de aplicaciones
    if n_apps is None:
        # Usar distribución de Poisson para número de apps por cliente
        apps_per_client = np.random.poisson(lam=apps_per_client_mean, size=n_clients)
        apps_per_client = np.clip(apps_per_client, 1, 5)  # Límite razonable
        n_apps = int(apps_per_client.sum())
    else:
        n_apps = int(n_apps)
    
    # Muestrear clientes con reemplazo
    client_indices = np.random.choice(n_clients, size=n_apps, replace=True)
    sampled_clients = clients_df.iloc[client_indices].copy().reset_index(drop=True)
    
    # Generar IDs
    application_ids = make_application_ids(n_apps)
    loan_ids = make_loan_ids(n_apps)
    
    # Generar fechas de solicitud
    application_dates = generate_application_date(n_apps)
    
    # Loan purpose
    loan_purposes = categorical(LOAN_PURPOSES, probs=LOAN_PURPOSE_PROBS, size=n_apps)
    
    # Requested amount: proporcional a ingreso_verificado (0.2x a 1.2x anual)
    # Con límites 1,500 - 120,000 USD
    requested_amounts = []
    for idx, row in sampled_clients.iterrows():
        annual_income = row['ingreso_verificado']
        # Factor entre 0.2 y 1.2
        factor = np.random.uniform(0.2, 1.2)
        amount = annual_income * factor
        amount = float(np.clip(amount, 1500, 120000))
        requested_amounts.append(amount)
    
    requested_amounts = np.array(requested_amounts)
    
    # Duration months: normal 36±18, clip 6-84
    duration_months = clipped_normal(mean=36, std=18, lower=6, upper=84, size=n_apps).astype(int)
    
    # Inicializar listas para variables que dependen de cálculos iterativos
    interest_rates = []
    monthly_installments = []
    dti_ratios = []
    app_to_income_ratios = []
    score_raws = []
    pd_estimates = []
    risk_tiers = []
    approval_recommendations = []
    
    # Calcular iterativamente (algunas variables dependen de otras)
    for idx, row in sampled_clients.iterrows():
        requested_amount = requested_amounts[idx]
        duration = duration_months[idx]
        monthly_income = row['ingreso_verificado'] / 12.0
        
        # Calcular score base (sin DTI aún, usamos estimación inicial)
        row_temp = row.copy()
        row_temp['dti_ratio'] = 0.3  # Estimación inicial
        score_raw = calculate_score_base(row_temp)
        
        # Calcular PD inicial
        pd_est = calculate_pd_estimated(score_raw, dti_ratio=0.3)
        
        # Calcular tasa de interés
        interest_rate = calculate_interest_rate(pd_est)
        
        # Calcular cuota mensual
        monthly_installment = calculate_monthly_installment(
            requested_amount, interest_rate / 100.0, duration
        )
        
        # Calcular DTI ratio
        dti_ratio = monthly_installment / monthly_income if monthly_income > 0 else 2.0
        dti_ratio = float(np.clip(dti_ratio, 0.0, 2.0))
        
        # Recalcular score y PD con DTI real
        row_temp['dti_ratio'] = dti_ratio
        score_raw = calculate_score_base(row_temp)
        pd_est = calculate_pd_estimated(score_raw, dti_ratio)
        
        # App to income ratio
        app_to_income = requested_amount / monthly_income if monthly_income > 0 else 40.0
        app_to_income = float(np.clip(app_to_income, 0.0, 40.0))
        
        # Risk tier
        risk_tier = get_risk_tier(pd_est)
        
        # Approval recommendation
        approval = 1 if pd_est <= pd_threshold else 0
        
        # Guardar valores
        interest_rates.append(interest_rate)
        monthly_installments.append(monthly_installment)
        dti_ratios.append(dti_ratio)
        app_to_income_ratios.append(app_to_income)
        score_raws.append(score_raw)
        pd_estimates.append(pd_est)
        risk_tiers.append(risk_tier)
        approval_recommendations.append(approval)
    
    # Recalibrar PD si se especifica target_rate
    if target_rate is not None:
        current_rate = np.mean(pd_estimates)
        if current_rate > 0:
            adjustment_factor = target_rate / current_rate
            # Ajustar intercepto a para aproximar target_rate
            # Ajustamos ligeramente las PDs manteniendo el orden relativo
            pd_estimates = [min(0.85, max(0.01, pd * adjustment_factor)) for pd in pd_estimates]
            # Recalcular risk_tiers y approvals
            risk_tiers = [get_risk_tier(pd) for pd in pd_estimates]
            approval_recommendations = [1 if pd <= pd_threshold else 0 for pd in pd_estimates]
    
    # Generar default_flag basado en PD (sin fuga de información)
    default_flags = []
    for pd_est in pd_estimates:
        # Muestra binomial: 1 con probabilidad pd_est, 0 con probabilidad (1-pd_est)
        default_flag = np.random.binomial(1, pd_est)
        default_flags.append(int(default_flag))
    
    # Crear DataFrame
    df = pd.DataFrame({
        "id_solicitud": application_ids,
        "id_cliente": sampled_clients['id_cliente'].values,
        "id_credito": loan_ids,
        "fecha_solicitud": application_dates,
        "proposito_prestamo": loan_purposes,
        "monto_solicitado": np.round(requested_amounts, 2),
        "duracion_meses": duration_months,
        "tasa_interes_ofrecida": np.round(interest_rates, 2),
        "cuota_mensual": np.round(monthly_installments, 2),
        "ratio_dti": np.round(dti_ratios, 4),
        "ratio_monto_ingreso": np.round(app_to_income_ratios, 2),
        "categoria_riesgo": risk_tiers,
        "recomendacion_aprobacion": approval_recommendations,
        "pd_estimada": np.round(pd_estimates, 4),
        "indicador_incumplimiento": default_flags,
        "version_caracteristicas": [FEATURES_VERSION] * n_apps
    })
    
    # Validaciones
    assert df["tasa_interes_ofrecida"].between(5, 40).all(), "Tasas de interés fuera del rango [5, 40]"
    assert df["duracion_meses"].between(6, 84).all(), "Duración fuera del rango [6, 84]"
    assert df["ratio_dti"].between(0, 2).all(), "DTI ratio fuera del rango [0, 2]"
    assert df["pd_estimada"].between(0, 1).all(), "PD estimada fuera del rango [0, 1]"
    assert df["monto_solicitado"].between(1500, 120000).all(), "Monto solicitado fuera del rango [1500, 120000]"
    assert df["indicador_incumplimiento"].isin([0, 1]).all(), "indicador_incumplimiento debe ser 0 o 1"
    assert df["recomendacion_aprobacion"].isin([0, 1]).all(), "recomendacion_aprobacion debe ser 0 o 1"
    assert not df[["id_solicitud", "id_cliente", "id_credito", "pd_estimada", "indicador_incumplimiento"]].isnull().any().any(), "Valores nulos en columnas clave"
    
    return df

# -------------------------
# CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Genera CSV sintético de solicitudes de crédito vigentes enlazadas con clients.csv.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python generate_current_applications.py --n_apps 8000 --seed 7
  python generate_current_applications.py --pd_threshold 0.28 --target_rate 0.20
  python generate_current_applications.py --clients ../Synthetic_data/clients.csv --out ../Synthetic_data/current_applications.csv
        """
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria para reproducibilidad (default: 42)"
    )
    parser.add_argument(
        "--clients",
        type=str,
        default="../Synthetic_data/clients.csv",
        help="Ruta al archivo clients.csv (default: ../Synthetic_data/clients.csv)"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="../Synthetic_data/current_applications.csv",
        help="Ruta de salida del CSV (default: ../Synthetic_data/current_applications.csv)"
    )
    parser.add_argument(
        "--n_apps",
        type=int,
        default=None,
        help="Número total de aplicaciones a generar (si se especifica, ignora apps_per_client_mean)"
    )
    parser.add_argument(
        "--apps_per_client_mean",
        type=float,
        default=1.2,
        help="Promedio de aplicaciones por cliente (default: 1.2)"
    )
    parser.add_argument(
        "--pd_threshold",
        type=float,
        default=0.25,
        help="Umbral de PD para aprobación (default: 0.25)"
    )
    parser.add_argument(
        "--target_rate",
        type=float,
        default=None,
        help="Tasa objetivo de defaults (opcional, p.ej. 0.18 para ~18%%)"
    )
    
    args = parser.parse_args()
    
    # Verificar existencia de clients.csv
    if not os.path.exists(args.clients):
        print(f"[ERROR] No se encuentra el archivo: {args.clients}")
        print("[INFO] Asegúrate de que el archivo clients.csv existe o especifica la ruta correcta con --clients")
        return
    
    # Crear directorio de salida si no existe
    output_dir = os.path.dirname(args.out)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # Leer clients.csv
    print(f"[INFO] Leyendo clientes desde: {args.clients}")
    clients_df = pd.read_csv(args.clients)
    print(f"[INFO] Clientes cargados: {len(clients_df)}")
    
    # Generar aplicaciones
    if args.n_apps:
        print(f"[INFO] Generando {args.n_apps} aplicaciones con semilla {args.seed}...")
    else:
        print(f"[INFO] Generando aplicaciones (promedio {args.apps_per_client_mean} por cliente) con semilla {args.seed}...")
    
    df = generate_applications(
        clients_df=clients_df,
        n_apps=args.n_apps,
        apps_per_client_mean=args.apps_per_client_mean,
        pd_threshold=args.pd_threshold,
        target_rate=args.target_rate,
        seed=args.seed
    )
    
    # Guardar CSV
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[OK] current_applications.csv generado (registros={len(df)})")
    
    # Resumen
    approval_rate = df["recomendacion_aprobacion"].mean() * 100
    default_rate = df["indicador_incumplimiento"].mean() * 100
    avg_dti = df["ratio_dti"].mean()
    avg_rate = df["tasa_interes_ofrecida"].mean()
    
    print(f"Aprobación: {approval_rate:.1f}% | Default simulado: {default_rate:.1f}% | DTI medio: {avg_dti:.2f} | Tasa media: {avg_rate:.1f}%")
    print(f"[INFO] Columnas: {', '.join(df.columns.tolist())}")

if __name__ == "__main__":
    main()

