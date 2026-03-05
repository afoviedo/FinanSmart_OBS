#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinanSmart S.A. – Synthetic Data Generator (Credit History)
Genera un CSV con historial crediticio asociado a los clientes existentes en clients.csv.

Variables generadas:
- id_credito (identificador único del crédito)
- id_cliente (referencia a clients.csv)
- monto_credito (monto del crédito en USD)
- duracion_meses (duración en meses, 6-84)
- tasa_interes (tasa anual %)
- proposito_prestamo (motivo del préstamo)
- pagos_atrasados (número de pagos atrasados)
- incumplimiento_previo (indicador binario de incumplimiento)
- utilizacion_credito (uso promedio de líneas de crédito %)
- tasa_morosidad (porcentaje de pagos en mora %)
- puntaje_credito_sim (puntuación sintética 300-900)

Uso:
    python generate_credit_history.py --seed 42 --out ../Synthetic_data/credit_history.csv --clients ../Synthetic_data/clients.csv
"""

import os
import argparse
import numpy as np
import pandas as pd

# -------------------------
# Helpers de distribución
# -------------------------

LOAN_PURPOSES = ["Consumo", "Educación", "Vehículo", "Vivienda", "Negocio"]
LOAN_PURPOSE_PROBS = [0.40, 0.10, 0.25, 0.15, 0.10]  # Consumo 40%, Vehículo 25%, Vivienda 15%, Educación 10%, Negocio 10%

def clipped_normal(mean, std, lower, upper, size):
    """Genera valores de una distribución normal recortada dentro de [lower, upper]."""
    x = np.random.normal(mean, std, size)
    return np.clip(x, lower, upper)

def categorical(choices, probs=None, size=1):
    """Genera categorías aleatorias con probabilidades opcionales."""
    if probs is None:
        probs = np.ones(len(choices)) / len(choices)
    return np.random.choice(choices, p=probs, size=size)

def make_loan_ids(n, prefix="L"):
    """Genera IDs únicos para préstamos."""
    return [f"{prefix}{i:08d}" for i in range(1, n + 1)]

def generate_credit_amount(annual_income):
    """
    Genera monto del crédito proporcional al ingreso anual.
    Rango: entre 0.3x y 1.5x del ingreso anual.
    """
    multiplier = np.random.uniform(0.3, 1.5)
    amount = annual_income * multiplier
    # Agregar ruido aleatorio ±10%
    amount *= np.random.normal(1.0, 0.10)
    return float(np.clip(amount, 500, 500000))  # Mínimo $500, máximo $500,000

def generate_interest_rate(income_stability_index):
    """
    Genera tasa de interés inversamente proporcional a income_stability_index.
    Rango: 5% - 40%
    Clientes con mayor estabilidad obtienen mejores tasas.
    Ajustado para tasas más realistas (promedio ~12-18% en lugar de ~28%).
    """
    # Base: tasa entre 5% y 25% (rango más realista)
    # Clientes con estabilidad alta (0.8-1.0) → tasas bajas (5-12%)
    # Clientes con estabilidad media (0.4-0.8) → tasas medias (10-18%)
    # Clientes con estabilidad baja (0.0-0.4) → tasas altas (15-40%)
    
    # Ajuste más conservador: rango base 5-25%, con penalización para estabilidad baja
    base_rate = 12 + (1 - income_stability_index) * 13  # Base 12% + penalización por riesgo
    # Agregar ruido aleatorio más pequeño
    rate = base_rate + np.random.normal(0, 2.5)
    return float(np.clip(rate, 5.0, 40.0))

def generate_duration_months():
    """
    Genera duración del crédito en meses.
    Distribución normal entre 12-60 meses, recortada a [6, 84].
    """
    duration = clipped_normal(mean=36, std=15, lower=6, upper=84, size=1)[0]
    return int(duration)

def generate_num_late_payments(income_stability_index, duration_months):
    """
    Genera número de pagos atrasados usando Poisson.
    La media depende inversamente de income_stability_index.
    """
    # Media de pagos tardíos: alta si estabilidad baja, baja si estabilidad alta
    # Ajustado para ser más realista (la mayoría de clientes tienen pocos o ningún pago tardío)
    # Factor de escala reducido para generar menos pagos tardíos en promedio
    # La mayoría de clientes con buena estabilidad (0.7+) tendrán 0-2 pagos tardíos
    lambda_param = (1 - income_stability_index) * (duration_months / 12) * 0.5  # Escalado más conservador
    lambda_param = max(0.02, lambda_param)  # Mínimo muy bajo para clientes con alta estabilidad
    
    num_late = np.random.poisson(lam=lambda_param)
    # No puede exceder el número de pagos (asumiendo pagos mensuales)
    return int(min(num_late, duration_months))

def generate_previous_default(num_late_payments, income_stability_index):
    """
    Genera indicador de incumplimiento previo (binary).
    1 si el cliente tuvo historial de morosidad alta (>8 pagos tardíos) o baja estabilidad (<0.3).
    Ajustado para tasas de incumplimiento más realistas (~5-15% en lugar de >50%).
    """
    # Default solo para casos extremos o combinaciones de factores de riesgo
    if (num_late_payments > 10 and income_stability_index < 0.3) or num_late_payments > 15:
        # Casos extremos: alta probabilidad de default
        prob_default = 0.90
    elif num_late_payments > 8 or (income_stability_index < 0.2 and num_late_payments > 3):
        # Alto riesgo: probabilidad alta
        prob_default = 0.70
    elif num_late_payments > 5 or (income_stability_index < 0.3 and num_late_payments > 2):
        # Riesgo medio-alto
        prob_default = 0.35
    elif num_late_payments > 3 or income_stability_index < 0.4:
        # Riesgo medio
        prob_default = 0.12
    else:
        # Riesgo bajo: probabilidad muy baja
        prob_default = 0.02
    
    return 1 if np.random.rand() < prob_default else 0

def generate_credit_utilization(num_late_payments, annual_income, credit_amount):
    """
    Genera uso promedio de líneas de crédito (%).
    Correlacionada con num_late_payments y annual_income.
    """
    # Base: uso promedio entre 20% y 95%
    # Clientes con más pagos tardíos tienden a usar más crédito
    # Clientes con mayores ingresos pueden tener menor utilización
    
    base_utilization = 40 + (num_late_payments * 3)  # Más pagos tardíos → mayor uso
    # Ajustar por ratio ingreso/crédito (mayor ingreso relativo → menor uso)
    income_ratio = credit_amount / annual_income if annual_income > 0 else 1.0
    if income_ratio < 0.5:
        base_utilization -= 10  # Crédito pequeño relativo a ingreso → menor uso
    elif income_ratio > 1.2:
        base_utilization += 15  # Crédito grande relativo a ingreso → mayor uso
    
    # Agregar ruido aleatorio
    utilization = base_utilization + np.random.normal(0, 8)
    return float(np.clip(utilization, 0.0, 100.0))

def generate_delinquency_rate(num_late_payments, duration_months):
    """
    Calcula porcentaje de pagos en mora.
    Fórmula: num_late_payments / (duration_months / 12) * 100, con ruido ±10%.
    """
    if duration_months == 0:
        return 0.0
    
    years = duration_months / 12.0
    base_rate = (num_late_payments / years) * 100 if years > 0 else 0.0
    
    # Agregar ruido aleatorio ±10%
    noise_factor = np.random.normal(1.0, 0.10)
    rate = base_rate * noise_factor
    
    return float(np.clip(rate, 0.0, 100.0))

def generate_credit_score(num_late_payments, income_stability_index, previous_default):
    """
    Genera puntuación de crédito sintética (300-900).
    Fórmula: 900 - (num_late_payments * 8 + (1 - income_stability_index) * 250 + previous_default * 150)
    """
    score = 900 - (
        num_late_payments * 8 +
        (1 - income_stability_index) * 250 +
        previous_default * 150
    )
    
    # Agregar ruido aleatorio pequeño
    score += np.random.normal(0, 15)
    
    return float(np.clip(score, 300.0, 900.0))

# -------------------------
# Generación principal
# -------------------------

def generate_credit_history(clients_df, seed=42):
    """
    Genera historial crediticio para cada cliente en clients_df.
    Cada cliente puede tener entre 1 y 4 préstamos históricos.
    
    Args:
        clients_df: DataFrame con los datos de clientes (debe incluir id_cliente, ingreso_anual, indice_estabilidad_ingreso)
        seed: Semilla aleatoria para reproducibilidad
    
    Returns:
        DataFrame con el historial crediticio
    """
    np.random.seed(seed)
    
    if clients_df.empty:
        raise ValueError("El DataFrame de clientes está vacío")
    
    # Verificar columnas requeridas
    required_cols = ['id_cliente', 'ingreso_anual', 'indice_estabilidad_ingreso']
    missing_cols = [col for col in required_cols if col not in clients_df.columns]
    if missing_cols:
        raise ValueError(f"Faltan columnas requeridas en clients_df: {missing_cols}")
    
    credit_records = []
    loan_counter = 1
    
    # Para cada cliente, generar entre 1 y 4 préstamos
    for _, client in clients_df.iterrows():
        client_id = client['id_cliente']
        annual_income = client['ingreso_anual']
        income_stability_index = client['indice_estabilidad_ingreso']
        
        # Número de préstamos para este cliente (1-4)
        num_loans = np.random.randint(1, 5)
        
        for _ in range(num_loans):
            # Generar duración del crédito
            duration_months = generate_duration_months()
            
            # Generar monto del crédito
            credit_amount = generate_credit_amount(annual_income)
            
            # Generar tasa de interés
            interest_rate = generate_interest_rate(income_stability_index)
            
            # Generar propósito del préstamo
            loan_purpose = categorical(LOAN_PURPOSES, LOAN_PURPOSE_PROBS, size=1)[0]
            
            # Generar número de pagos atrasados
            num_late_payments = generate_num_late_payments(income_stability_index, duration_months)
            
            # Generar indicador de incumplimiento previo
            previous_default = generate_previous_default(num_late_payments, income_stability_index)
            
            # Generar utilización de crédito
            credit_utilization = generate_credit_utilization(num_late_payments, annual_income, credit_amount)
            
            # Generar tasa de morosidad
            delinquency_rate = generate_delinquency_rate(num_late_payments, duration_months)
            
            # Generar puntuación de crédito sintética
            credit_score_sim = generate_credit_score(num_late_payments, income_stability_index, previous_default)
            
            # Crear registro
            record = {
                'id_credito': f"L{loan_counter:08d}",
                'id_cliente': client_id,
                'monto_credito': round(credit_amount, 2),
                'duracion_meses': duration_months,
                'tasa_interes': round(interest_rate, 2),
                'proposito_prestamo': loan_purpose,
                'pagos_atrasados': num_late_payments,
                'incumplimiento_previo': previous_default,
                'utilizacion_credito': round(credit_utilization, 2),
                'tasa_morosidad': round(delinquency_rate, 2),
                'puntaje_credito_sim': round(credit_score_sim, 2),
            }
            
            credit_records.append(record)
            loan_counter += 1
    
    # Crear DataFrame
    df = pd.DataFrame(credit_records)
    
    # Validaciones
    assert (df['monto_credito'] > 0).all(), "Todos los montos de crédito deben ser positivos"
    assert df['tasa_interes'].between(5, 40).all(), "Las tasas de interés deben estar entre 5% y 40%"
    assert df['duracion_meses'].between(6, 84).all(), "La duración debe estar entre 6 y 84 meses"
    assert df['puntaje_credito_sim'].between(300, 900).all(), "La puntuación de crédito debe estar entre 300 y 900"
    assert df['incumplimiento_previo'].isin([0, 1]).all(), "incumplimiento_previo debe ser 0 o 1"
    assert df['proposito_prestamo'].isin(LOAN_PURPOSES).all(), f"proposito_prestamo debe ser uno de {LOAN_PURPOSES}"
    
    return df

# -------------------------
# CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Genera CSV sintético de historial crediticio asociado a clientes existentes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python generate_credit_history.py --seed 42 --out ../Synthetic_data/credit_history.csv --clients ../Synthetic_data/clients.csv
  python generate_credit_history.py --seed 123 --out ./data/credit_history.csv --clients ./data/clients.csv
        """
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria para reproducibilidad (default: 42)"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="../Synthetic_data/credit_history.csv",
        help="Ruta de salida del CSV (default: ../Synthetic_data/credit_history.csv)"
    )
    parser.add_argument(
        "--clients",
        type=str,
        default="../Synthetic_data/clients.csv",
        help="Ruta del archivo clients.csv (default: ../Synthetic_data/clients.csv)"
    )
    args = parser.parse_args()
    
    # Verificar que el archivo de clientes existe
    if not os.path.exists(args.clients):
        print(f"[ERROR] El archivo de clientes no existe: {args.clients}")
        print("[INFO] Por favor, genera primero el archivo clients.csv usando generate_clients.py")
        return 1
    
    # Leer archivo de clientes
    print(f"[INFO] Leyendo archivo de clientes: {args.clients}")
    try:
        clients_df = pd.read_csv(args.clients)
        print(f"[INFO] Clientes cargados: {len(clients_df)}")
    except (FileNotFoundError, ValueError, OSError) as e:
        print(f"[ERROR] No se pudo leer el archivo de clientes: {e}")
        return 1
    
    # Crear directorio de salida si no existe
    output_dir = os.path.dirname(args.out)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"[INFO] Directorio creado: {output_dir}")
    
    # Generar historial crediticio
    print(f"[INFO] Generando historial crediticio con semilla {args.seed}...")
    try:
        credit_history_df = generate_credit_history(clients_df, seed=args.seed)
    except (ValueError, KeyError, AssertionError) as e:
        print(f"[ERROR] Error al generar historial crediticio: {e}")
        return 1
    
    # Guardar CSV
    credit_history_df.to_csv(args.out, index=False, encoding="utf-8")
    
    # Calcular estadísticas
    total_loans = len(credit_history_df)
    avg_amount = credit_history_df['monto_credito'].mean()
    avg_rate = credit_history_df['tasa_interes'].mean()
    avg_score = credit_history_df['puntaje_credito_sim'].mean()
    default_rate = credit_history_df['incumplimiento_previo'].mean() * 100
    
    # Mostrar resumen
    print(f"[OK] credit_history.csv generado (registros={total_loans})")
    print(f"Promedio monto: ${avg_amount:,.2f} — Tasa media: {avg_rate:.2f}%")
    print(f"Puntuación promedio: {avg_score:.2f} — Tasa de incumplimiento: {default_rate:.2f}%")
    print(f"[INFO] Archivo guardado en: {args.out}")
    
    return 0

if __name__ == "__main__":
    exit(main())

