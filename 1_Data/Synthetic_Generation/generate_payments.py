#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinanSmart S.A. – Generador Sintético de Pagos v1.1
Genera un CSV con historiales de pago mensuales enlazados con current_applications.csv.

Variables generadas (todas en español):
- id_prestamo, id_cliente, id_solicitud
- indice_periodo, fecha_periodo
- cuota_programada, componente_interes, componente_capital
- monto_facturado, monto_pagado, fecha_pago
- dias_atraso, estado_pago
- saldo_restante
- pagos_atrasados_acumulados
- ratio_pago_3m, ratio_pago_6m
- flag_30_dias, flag_60_dias
- flag_prepago, flag_castigo

Uso:
    python generate_payments.py --seed 7
    python generate_payments.py --apps ../Synthetic_data/current_applications.csv --max_loans 200
    python generate_payments.py --credit_history ../Synthetic_data/credit_history.csv --writeoff_rate_adj 1.2
"""

import argparse
from datetime import timedelta
from pathlib import Path

from dateutil.relativedelta import relativedelta
import numpy as np
import pandas as pd

# -------------------------
# Constantes y helpers
# -------------------------

ESTADOS_PAGO = [
    "al_dia",
    "atrasado",
    "pago_parcial",
    "impago",
    "prepago",
    "castigado",
    "cerrado",
]

def clipped_normal(mean, std, lower, upper, size):
    """Genera valores de una distribución normal recortada dentro de [lower, upper]."""
    x = np.random.normal(mean, std, size)
    return np.clip(x, lower, upper)

def calculate_monthly_installment(principal, annual_rate, months):
    """
    Calcula la cuota mensual usando fórmula de anualidad.
    installment = P * (r * (1 + r)^n) / ((1 + r)^n - 1)
    donde r = tasa mensual = annual_rate / 12
    """
    if months == 0:
        return 0.0
    
    monthly_rate = annual_rate / 12.0 / 100.0  # Convertir porcentaje a decimal
    
    if monthly_rate == 0 or abs(monthly_rate) < 1e-10:
        return principal / months
    
    # Fórmula de anualidad
    numerator = monthly_rate * (1 + monthly_rate) ** months
    denominator = (1 + monthly_rate) ** months - 1
    installment = principal * (numerator / denominator)
    
    return float(installment)

def calculate_amortization_schedule(principal, annual_rate, months, scheduled_installment):
    """
    Calcula el calendario de amortización completo.
    Retorna listas de interés y capital por periodo.
    """
    monthly_rate = annual_rate / 12.0 / 100.0
    balance = principal
    interest_components = []
    principal_components = []
    
    for period in range(months):
        if balance <= 0:
            interest_components.append(0.0)
            principal_components.append(0.0)
            continue
        
        # Interés del periodo
        interest = balance * monthly_rate
        
        # Capital del periodo (ajustar en último periodo para cerrar saldo)
        if period == months - 1:
            principal_payment = balance  # Último pago: saldo restante
        else:
            principal_payment = scheduled_installment - interest
        
        # Ajustar si el capital es mayor que el saldo
        principal_payment = min(principal_payment, balance)
        
        interest_components.append(float(interest))
        principal_components.append(float(principal_payment))
        
        # Actualizar saldo
        balance -= principal_payment
    
    return interest_components, principal_components

def add_months(date, months):
    """Suma meses a una fecha usando dateutil."""
    return date + relativedelta(months=months)

def determine_payment_profile(pd_estimated, credit_history=None):
    """
    Determina el perfil de pago según PD estimada.
    Retorna probabilidades para cada estado de pago.
    """
    if pd_estimated <= 0.1:
        # PD baja: mayoría on_time
        base_probs = {
            "al_dia": 0.90,
            "atrasado": 0.08,
            "pago_parcial": 0.01,
            "impago": 0.005,
            "prepago": 0.005,
            "castigado": 0.0,
            "cerrado": 0.0,
        }
    elif pd_estimated <= 0.3:
        # PD media: mezcla
        base_probs = {
            "al_dia": 0.65,
            "atrasado": 0.20,
            "pago_parcial": 0.10,
            "impago": 0.03,
            "prepago": 0.015,
            "castigado": 0.005,
            "cerrado": 0.0,
        }
    else:
        # PD alta: más problemas
        base_probs = {
            "al_dia": 0.40,
            "atrasado": 0.30,
            "pago_parcial": 0.15,
            "impago": 0.10,
            "prepago": 0.002,
            "castigado": 0.048,
            "cerrado": 0.0,
        }
    
    # Ajustar si hay historial crediticio negativo
    if credit_history is not None:
        if credit_history.get("incumplimiento_previo", 0) == 1:
            # Aumentar probabilidad de problemas
            base_probs["al_dia"] *= 0.7
            base_probs["atrasado"] *= 1.3
            base_probs["pago_parcial"] *= 1.3
            base_probs["impago"] *= 1.5
            base_probs["castigado"] *= 1.5
            
            # Normalizar
            total = sum(base_probs.values())
            base_probs = {k: v / total for k, v in base_probs.items()}
        
        if credit_history.get("pagos_atrasados", 0) > 5:
            base_probs["atrasado"] *= 1.2
            base_probs["pago_parcial"] *= 1.2
            base_probs["al_dia"] *= 0.8
            
            total = sum(base_probs.values())
            base_probs = {k: v / total for k, v in base_probs.items()}
    
    return base_probs

def generate_payment_status(payment_profile, period_index, cumulative_late, has_charged_off):
    """
    Genera el estado de pago para un periodo dado.
    """
    if has_charged_off:
        return "castigado"
    
    # Ajustar probabilidades según periodo y historial
    probs = payment_profile.copy()
    period_index = max(1, int(period_index))
    
    if period_index > 24:
        # En etapas tardías aumenta probabilidad de prepago o cierre
        probs["prepago"] *= 1.1
        probs["al_dia"] *= 0.95
    
    # Si hay muchos atrasos acumulados, aumentar probabilidad de problemas
    if cumulative_late > 3:
        probs["impago"] *= 1.5
        probs["castigado"] *= 1.3
        probs["al_dia"] *= 0.7
    
    total = sum(probs.values())
    if total > 0:
        probs = {k: v / total for k, v in probs.items()}
    
    # Seleccionar estado
    states = list(probs.keys())
    probabilities = list(probs.values())
    status = np.random.choice(states, p=probabilities)
    
    return status

def calculate_delay_days(status, pd_estimated):
    """
    Calcula días de atraso según el estado de pago.
    """
    if status == "al_dia":
        return int(np.random.uniform(0, 3))
    elif status == "atrasado":
        # Late leve a moderado
        if pd_estimated <= 0.1:
            return int(np.random.uniform(5, 15))
        elif pd_estimated <= 0.3:
            return int(np.random.uniform(5, 25))
        else:
            return int(np.random.uniform(10, 30))
    elif status == "pago_parcial":
        return int(np.random.uniform(10, 30))
    elif status == "impago":
        if pd_estimated <= 0.1:
            return int(np.random.uniform(30, 45))
        elif pd_estimated <= 0.3:
            return int(np.random.uniform(30, 60))
        else:
            return int(np.random.uniform(45, 90))
    elif status in ["prepago", "castigado", "cerrado"]:
        return 0
    else:
        return 0

def calculate_paid_amount(status, scheduled_installment, remaining_balance, pd_estimated):
    """
    Calcula el monto efectivamente pagado según el estado.
    """
    pd_estimated = float(np.clip(pd_estimated, 0.0, 1.0))
    
    if status == "al_dia":
        # Pago completo con pequeña variación
        variation = np.random.uniform(-0.02, 0.02)
        return float(max(0, scheduled_installment * (1 + variation)))
    elif status == "atrasado":
        # Pago completo pero tardío
        late_markup = 1 + np.random.uniform(-0.01, 0.01)
        return float(scheduled_installment * late_markup)
    elif status == "pago_parcial":
        # Pago parcial (40-80% de la cuota)
        max_partial = 0.8 - 0.3 * pd_estimated
        min_partial = 0.35 - 0.1 * pd_estimated
        partial_ratio = np.random.uniform(max(0.2, min_partial), max(0.4, max_partial))
        return float(scheduled_installment * partial_ratio)
    elif status == "impago":
        return 0.0
    elif status == "prepago":
        # Pago completo + prepago adicional (10-60% del saldo)
        prepayment_ratio = np.random.uniform(0.05, 0.60 * (1 - pd_estimated))
        prepayment_amount = remaining_balance * prepayment_ratio
        return float(scheduled_installment + prepayment_amount)
    elif status in ["castigado", "cerrado"]:
        return 0.0
    else:
        return 0.0

def should_charge_off(status, cumulative_late, period_index, pd_estimated, writeoff_rate_adj=1.0):
    """
    Determina si un préstamo debe ser castigado (charged off).
    """
    if status == "castigado":
        return True
    
    # Probabilidad base según PD
    if pd_estimated > 0.3:
        base_prob = 0.05 * writeoff_rate_adj
    elif pd_estimated > 0.1:
        base_prob = 0.01 * writeoff_rate_adj
    else:
        base_prob = 0.001 * writeoff_rate_adj
    
    # Aumentar probabilidad si hay múltiples misses/lates
    if cumulative_late > 5:
        base_prob *= 2.0
    if status == "impago":
        base_prob *= 1.5
    
    # Solo considerar write-off después del periodo 3
    if period_index < 3:
        base_prob *= 0.1
    
    return np.random.rand() < base_prob

def generate_payments_for_loan(
    loan_row,
    credit_history_dict=None,
    grace_days_mean=2,
    prepayment_rate=0.05,
    writeoff_rate_adj=1.0
):
    """
    Genera todos los pagos mensuales para un préstamo.
    """
    loan_id = loan_row["id_credito"]
    client_id = loan_row["id_cliente"]
    application_id = loan_row["id_solicitud"]
    application_date = pd.to_datetime(loan_row["fecha_solicitud"])
    requested_amount = float(loan_row["monto_solicitado"])
    duration_months = int(loan_row["duracion_meses"])
    interest_rate = float(loan_row["tasa_interes_ofrecida"])
    scheduled_installment = float(loan_row["cuota_mensual"])
    pd_estimated = float(loan_row["pd_estimada"])
    grace_days_mean = float(grace_days_mean) if grace_days_mean is not None else 0.0
    prepayment_rate = float(prepayment_rate) if prepayment_rate is not None else 0.05
    
    # Obtener historial crediticio si existe
    credit_history = credit_history_dict.get(client_id, None) if credit_history_dict else None
    
    # Determinar perfil de pago
    payment_profile = determine_payment_profile(pd_estimated, credit_history)
    
    # Ajustar probabilidad de prepago según parámetro global
    if prepayment_rate >= 0:
        baseline_prepayment = 0.05
        scale = prepayment_rate / baseline_prepayment if baseline_prepayment > 0 else 1.0
        payment_profile["prepago"] = min(0.5, payment_profile["prepago"] * scale)
        total_probs = sum(payment_profile.values())
        if total_probs > 0:
            payment_profile = {k: v / total_probs for k, v in payment_profile.items()}
    
    # Calcular calendario de amortización
    interest_components, principal_components = calculate_amortization_schedule(
        requested_amount, interest_rate, duration_months, scheduled_installment
    )
    
    # Inicializar variables de seguimiento
    remaining_balance = requested_amount
    cumulative_late_payments = 0
    has_charged_off = False
    charge_off_period = duration_months + 1  # Inicializar con un valor mayor que duration_months
    ever_30dpd = 0
    ever_60dpd = 0
    payment_history = []
    paid_amounts_history = []
    billed_amounts_history = []
    
    # Generar pagos para cada periodo
    for period_idx in range(1, duration_months + 1):
        # Fecha de periodo (siempre se calcula)
        period_date = add_months(application_date, period_idx)
        
        # Calcular componentes del periodo
        if period_idx <= len(interest_components):
            interest_component = interest_components[period_idx - 1]
            principal_component = principal_components[period_idx - 1]
        else:
            interest_component = 0.0
            principal_component = 0.0
        
        if has_charged_off:
            # Después de un castigo, todos los periodos restantes quedan en "castigado"
            status = "castigado"
            delay_days = 0
            paid_amount = 0.0
            payment_date = None
            prepayment_flag = 0
            interest_component_paid = 0.0
            principal_component_paid = 0.0
        else:
            # Generar estado de pago
            status = generate_payment_status(
                payment_profile, period_idx, cumulative_late_payments, has_charged_off
            )
            
            # Verificar si debe haber write-off
            if should_charge_off(status, cumulative_late_payments, period_idx, pd_estimated, writeoff_rate_adj):
                status = "castigado"
                has_charged_off = True
                charge_off_period = period_idx
            
            # Calcular días de atraso
            delay_days = calculate_delay_days(status, pd_estimated)
            if status == "al_dia":
                delay_days = max(
                    0,
                    int(
                        np.random.normal(
                            loc=grace_days_mean,
                            scale=max(0.5, grace_days_mean * 0.3),
                        )
                    ),
                )
            
            # Calcular monto pagado
            paid_amount = calculate_paid_amount(
                status, scheduled_installment, remaining_balance, pd_estimated
            )
            
            # Fecha de pago
            if status in ["impago", "castigado"]:
                payment_date = None
            else:
                payment_date = period_date + timedelta(days=delay_days)
            
            # Actualizar contadores de atraso
            if delay_days >= 30:
                ever_30dpd = 1
            if delay_days >= 60:
                ever_60dpd = 1
            
            if status in ["atrasado", "pago_parcial", "impago"]:
                cumulative_late_payments += 1
            
            # Calcular principal e interés pagados
            if status == "prepago":
                # Prepayment: pago completo más extra
                if paid_amount > scheduled_installment:
                    extra_payment = paid_amount - scheduled_installment
                    # El extra va directamente a principal
                    principal_paid = principal_component + extra_payment
                    interest_paid = interest_component
                    prepayment_flag = 1
                else:
                    principal_paid = principal_component
                    interest_paid = interest_component
                    prepayment_flag = 0
            elif status in ["al_dia", "atrasado"]:
                # Pago completo: pagar interés primero, luego principal
                principal_paid = principal_component
                interest_paid = interest_component
                prepayment_flag = 0
            elif status == "pago_parcial":
                # Pago parcial: pagar interés primero, luego principal proporcional
                if paid_amount >= interest_component:
                    interest_paid = interest_component
                    principal_paid = paid_amount - interest_component
                else:
                    interest_paid = paid_amount
                    principal_paid = 0.0
                prepayment_flag = 0
            elif status == "impago":
                # No pago: no se paga nada, pero se acumula interés
                principal_paid = 0.0
                interest_paid = 0.0
                prepayment_flag = 0
            else:
                # Castigado / cerrado
                principal_paid = 0.0
                interest_paid = 0.0
                prepayment_flag = 0
            
            # Limitar principal pagado al saldo disponible
            principal_paid = min(principal_paid, remaining_balance)
            
            # Actualizar saldo restante
            remaining_balance = max(0.0, remaining_balance - principal_paid)
            
            # Ajustar componentes para reflejar lo realmente pagado
            interest_component_paid = min(interest_paid, interest_component)
            principal_component_paid = principal_paid
        
        # Billed amount (normalmente igual a scheduled, excepto en prepagos)
        billed_amount = scheduled_installment
        
        # Writeoff flag
        writeoff_flag = 1 if (has_charged_off and period_idx >= charge_off_period) else 0
        
        # Guardar en historial para métricas rodantes
        paid_amounts_history.append(paid_amount)
        billed_amounts_history.append(billed_amount)
        
        # Calcular métricas rodantes
        rolling_3m_paid_ratio = 0.0
        rolling_6m_paid_ratio = 0.0
        
        if period_idx >= 3:
            last_3_paid = sum(paid_amounts_history[-3:])
            last_3_billed = sum(billed_amounts_history[-3:])
            rolling_3m_paid_ratio = last_3_paid / last_3_billed if last_3_billed > 0 else 0.0
        
        if period_idx >= 6:
            last_6_paid = sum(paid_amounts_history[-6:])
            last_6_billed = sum(billed_amounts_history[-6:])
            rolling_6m_paid_ratio = last_6_paid / last_6_billed if last_6_billed > 0 else 0.0
        
        # Ajustar saldo en último periodo si no hay write-off
        if period_idx == duration_months and not has_charged_off and remaining_balance > 0.01:
            # En el último periodo, el saldo debe ser 0 (ajustar paid_amount si es necesario)
            if status in ["al_dia", "atrasado", "prepago"]:
                # Ajustar el último pago para cerrar el saldo
                paid_amount += remaining_balance
                principal_component_paid += remaining_balance
                remaining_balance = 0.0
        
        # Crear registro del periodo
        record = {
            "id_prestamo": loan_id,
            "id_cliente": client_id,
            "id_solicitud": application_id,
            "indice_periodo": period_idx,
            "fecha_periodo": period_date.strftime("%Y-%m-%d"),
            "cuota_programada": round(scheduled_installment, 2),
            "componente_interes": round(interest_component_paid, 2),
            "componente_capital": round(principal_component_paid, 2),
            "monto_facturado": round(billed_amount, 2),
            "monto_pagado": round(paid_amount, 2),
            "fecha_pago": payment_date.strftime("%Y-%m-%d") if payment_date else None,
            "dias_atraso": delay_days,
            "estado_pago": status,
            "saldo_restante": round(remaining_balance, 2),
            "pagos_atrasados_acumulados": cumulative_late_payments,
            "ratio_pago_3m": round(rolling_3m_paid_ratio, 4),
            "ratio_pago_6m": round(rolling_6m_paid_ratio, 4),
            "flag_30_dias": ever_30dpd,
            "flag_60_dias": ever_60dpd,
            "flag_prepago": prepayment_flag,
            "flag_castigo": writeoff_flag,
        }
        
        payment_history.append(record)
    
    return payment_history

def load_credit_history(credit_history_path):
    """
    Carga el historial crediticio y lo organiza por client_id.
    """
    if credit_history_path is None:
        return None
    path = Path(credit_history_path)
    if not path.exists():
        return None
    
    df = pd.read_csv(path)
    
    # Agrupar por client_id (tomar el peor caso si hay múltiples registros)
    credit_dict = {}
    for client_id in df["id_cliente"].unique():
        client_rows = df[df["id_cliente"] == client_id]
        # Tomar el registro con mayor número de atrasos o default
        if "pagos_atrasados" in client_rows.columns:
            worst_row = client_rows.loc[client_rows["pagos_atrasados"].idxmax()]
        else:
            worst_row = client_rows.iloc[0]
        credit_dict[client_id] = {
            "incumplimiento_previo": int(worst_row.get("incumplimiento_previo", 0)),
            "pagos_atrasados": int(worst_row.get("pagos_atrasados", 0)),
            "tasa_morosidad": float(worst_row.get("tasa_morosidad", 0)),
        }
    
    return credit_dict

def generate_payments(
    apps_df,
    credit_history_dict=None,
    max_loans=None,
    grace_days_mean=2,
    prepayment_rate=0.05,
    writeoff_rate_adj=1.0,
    seed=42
):
    """
    Genera pagos mensuales para todos los préstamos en apps_df.
    """
    np.random.seed(seed)
    
    # Limitar número de préstamos si se especifica
    if max_loans:
        apps_df = apps_df.head(max_loans).copy()
    
    all_payments = []
    
    for _, loan_row in apps_df.iterrows():
        payment_history = generate_payments_for_loan(
            loan_row,
            credit_history_dict,
            grace_days_mean,
            prepayment_rate,
            writeoff_rate_adj
        )
        all_payments.extend(payment_history)
    
    # Crear DataFrame
    df = pd.DataFrame(all_payments)
    
    # Validaciones
    assert df["dias_atraso"].min() >= 0, "dias_atraso no puede ser negativo"
    assert df["monto_pagado"].min() >= 0, "monto_pagado no puede ser negativo"
    assert df["saldo_restante"].min() >= 0, "saldo_restante no puede ser negativo"
    assert df["estado_pago"].isin(ESTADOS_PAGO).all(), "estado_pago debe ser uno de los valores válidos"
    assert not df[
        ["id_prestamo", "indice_periodo", "monto_facturado", "monto_pagado", "estado_pago"]
    ].isnull().any().any(), "Valores nulos en columnas clave"
    
    return df

# -------------------------
# CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Genera CSV sintético de pagos mensuales por préstamo.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python generate_payments.py --seed 7
  python generate_payments.py --apps ../Synthetic_data/current_applications.csv --max_loans 200
  python generate_payments.py --credit_history ../Synthetic_data/credit_history.csv --writeoff_rate_adj 1.2
        """
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria para reproducibilidad (default: 42)"
    )
    parser.add_argument(
        "--apps",
        type=str,
        default="../Synthetic_data/current_applications.csv",
        help="Ruta al archivo current_applications.csv (default: ../Synthetic_data/current_applications.csv)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="../Synthetic_data/payments.csv",
        help="Ruta de salida del CSV (default: ../Synthetic_data/payments.csv)",
    )
    parser.add_argument(
        "--credit_history",
        type=str,
        default=None,
        help="Ruta opcional al archivo credit_history.csv (ej: ../Synthetic_data/credit_history.csv)",
    )
    parser.add_argument(
        "--max_loans",
        type=int,
        default=None,
        help="Número máximo de préstamos a procesar (opcional, para pruebas)"
    )
    parser.add_argument(
        "--grace_days_mean",
        type=float,
        default=2.0,
        help="Media de días de tolerancia para pagos on_time (default: 2.0)"
    )
    parser.add_argument(
        "--prepayment_rate",
        type=float,
        default=0.05,
        help="Probabilidad global de prepagos (default: 0.05)"
    )
    parser.add_argument(
        "--writeoff_rate_adj",
        type=float,
        default=1.0,
        help="Factor multiplicador sobre probabilidad de castigo en PD alta (default: 1.0)"
    )
    
    args = parser.parse_args()
    
    apps_path = Path(args.apps).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    credit_history_path = Path(args.credit_history).expanduser().resolve() if args.credit_history else None
    
    # Verificar existencia de archivo de aplicaciones
    if not apps_path.exists():
        print(f"[ERROR] No se encuentra el archivo: {apps_path}")
        print("[INFO] Asegúrate de que el archivo current_applications.csv existe o especifica la ruta correcta con --apps")
        return
    
    # Crear directorio de salida si no existe
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Leer aplicaciones
    print(f"[INFO] Leyendo aplicaciones desde: {apps_path}")
    apps_df = pd.read_csv(apps_path)
    print(f"[INFO] Aplicaciones cargadas: {len(apps_df)}")
    
    # Cargar historial crediticio si se especifica
    credit_history_dict = None
    if credit_history_path and credit_history_path.exists():
        print(f"[INFO] Leyendo historial crediticio desde: {credit_history_path}")
        credit_history_dict = load_credit_history(credit_history_path)
        if credit_history_dict:
            print(f"[INFO] Historial crediticio cargado: {len(credit_history_dict)} clientes")
    elif credit_history_path:
        print(f"[WARNING] No se encontró el archivo de historial crediticio en: {credit_history_path}")
    
    # Generar pagos
    if args.max_loans:
        print(f"[INFO] Generando pagos para {args.max_loans} préstamos con semilla {args.seed}...")
    else:
        print(f"[INFO] Generando pagos para {len(apps_df)} préstamos con semilla {args.seed}...")
    
    df = generate_payments(
        apps_df=apps_df,
        credit_history_dict=credit_history_dict,
        max_loans=args.max_loans,
        grace_days_mean=args.grace_days_mean,
        prepayment_rate=args.prepayment_rate,
        writeoff_rate_adj=args.writeoff_rate_adj,
        seed=args.seed
    )
    
    # Guardar CSV
    df.to_csv(out_path, index=False, encoding="utf-8")
    
    total_loans = df["id_prestamo"].nunique()
    total_rows = len(df)
    print(f"[OK] payments.csv generado (filas={total_rows}, préstamos={total_loans})")
    
    # Resumen de KPIs
    status_counts = df["estado_pago"].value_counts()
    total_periods = len(df)
    
    print("\n[RESUMEN] Distribución de estados de pago:")
    for status in ESTADOS_PAGO:
        count = status_counts.get(status, 0)
        pct = (count / total_periods * 100) if total_periods > 0 else 0
        print(f"  {status:15s}: {count:6d} ({pct:5.2f}%)")
    
    # Tasa de ever_30dpd y ever_60dpd
    loans_30dpd = df.groupby("id_prestamo")["flag_30_dias"].max().sum()
    loans_60dpd = df.groupby("id_prestamo")["flag_60_dias"].max().sum()
    total_loans = df["id_prestamo"].nunique()
    
    print(f"\n[RESUMEN] Préstamos con atrasos:")
    print(f"  flag_30_dias: {loans_30dpd}/{total_loans} ({loans_30dpd/total_loans*100:.2f}%)")
    print(f"  flag_60_dias: {loans_60dpd}/{total_loans} ({loans_60dpd/total_loans*100:.2f}%)")
    
    # Pago/Facturación promedio
    total_paid = df["monto_pagado"].sum()
    total_billed = df["monto_facturado"].sum()
    paid_ratio = (total_paid / total_billed * 100) if total_billed > 0 else 0
    
    print(f"\n[RESUMEN] Pago/Facturación:")
    print(f"  Total pagado: ${total_paid:,.2f}")
    print(f"  Total facturado: ${total_billed:,.2f}")
    print(f"  Ratio promedio: {paid_ratio:.2f}%")
    
    # Saldo final medio (solo préstamos sin write-off)
    loans_without_writeoff = df[df["flag_castigo"] == 0].groupby("id_prestamo").last()
    if len(loans_without_writeoff) > 0:
        avg_final_balance = loans_without_writeoff["saldo_restante"].mean()
        print(f"\n[RESUMEN] Saldo final medio (sin write-off): ${avg_final_balance:,.2f}")
    
    print(f"\n[INFO] Columnas: {', '.join(df.columns.tolist())}")

if __name__ == "__main__":
    main()

