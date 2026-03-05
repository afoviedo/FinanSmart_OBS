#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinanSmart S.A. – Generador de Targets v1.1
Deriva etiquetas de riesgo crediticio por préstamo a partir de current_applications.csv
y payments.csv, manteniendo consistencia con las columnas en español y evitando data leakage.

Uso:
    python generate_targets.py --apps ../Synthetic_data/current_applications.csv --payments ../Synthetic_data/payments.csv
    python generate_targets.py --obs_window_months 3 --perf_window_months 12 --default_rule 90dias_o_castigo
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from sklearn.model_selection import train_test_split

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

# -------------------------
# Funciones de ventanas y fechas
# -------------------------

def calculate_windows(base_date, obs_window_months, perf_window_months):
    """
    Calcula las ventanas de observación y performance.
    
    Args:
        base_date: datetime, fecha base (application_date)
        obs_window_months: int, meses de ventana de observación
        perf_window_months: int, meses de ventana de performance
    
    Returns:
        tuple: (obs_start, obs_end, perf_start, perf_end)
    """
    obs_start = base_date
    obs_end = base_date + relativedelta(months=obs_window_months)
    perf_start = obs_end
    perf_end = perf_start + relativedelta(months=perf_window_months)
    
    return obs_start, obs_end, perf_start, perf_end


def derive_snapshot_date(payments_df, snapshot_date_str=None):
    """
    Deriva la fecha de snapshot (corte del dataset).
    
    Args:
        payments_df: DataFrame con columna fecha_periodo
        snapshot_date_str: str opcional en formato YYYY-MM-DD
    
    Returns:
        datetime: fecha de snapshot
    """
    if snapshot_date_str:
        return pd.to_datetime(snapshot_date_str)
    else:
        # Usar máxima fecha_periodo de payments
        max_date = pd.to_datetime(payments_df['fecha_periodo']).max()
        return max_date


# -------------------------
# Funciones de cálculo de default
# -------------------------

def check_default_90dpd_or_castigo(loan_payments, perf_start, perf_end):
    """
    Verifica si un préstamo cumple la regla de default "90dpd_or_chargedoff".
    
    Args:
        loan_payments: DataFrame con pagos del préstamo
        perf_start: datetime, inicio de ventana de performance
        perf_end: datetime, fin de ventana de performance
    
    Returns:
        tuple: (default_flag, default_date)
            default_flag: int (0 o 1)
            default_date: datetime o None
    """
    # Filtrar pagos dentro de la ventana de performance
    loan_payments['fecha_periodo_dt'] = pd.to_datetime(loan_payments['fecha_periodo'])
    perf_payments = loan_payments[
        (loan_payments['fecha_periodo_dt'] >= perf_start) &
        (loan_payments['fecha_periodo_dt'] < perf_end)
    ].copy()
    
    if len(perf_payments) == 0:
        return 0, None
    
    # Verificar condición a) dias_atraso >= 90
    delay_90 = perf_payments[perf_payments['dias_atraso'] >= 90]
    if len(delay_90) > 0:
        default_date = delay_90['fecha_periodo_dt'].min()
        return 1, default_date
    
    # Verificar condición b) estado_pago == "castigado"
    castigado = perf_payments[perf_payments['estado_pago'] == 'castigado']
    if len(castigado) > 0:
        default_date = castigado['fecha_periodo_dt'].min()
        return 1, default_date
    
    return 0, None


def calculate_default_metrics(loan_payments, perf_start, perf_end, default_rule):
    """
    Calcula métricas de default para un préstamo.
    
    Args:
        loan_payments: DataFrame con pagos del préstamo
        perf_start: datetime, inicio de ventana de performance
        perf_end: datetime, fin de ventana de performance
        default_rule: str, regla de default a aplicar
    
    Returns:
        dict: métricas de default
    """
    loan_payments['fecha_periodo_dt'] = pd.to_datetime(loan_payments['fecha_periodo'])
    perf_payments = loan_payments[
        (loan_payments['fecha_periodo_dt'] >= perf_start) &
        (loan_payments['fecha_periodo_dt'] < perf_end)
    ].copy()
    
    if len(perf_payments) == 0:
        return {
            'default_flag': 0,
            'default_date': None,
            'dpd_max': 0,
            'ever_30dpd': 0,
            'ever_60dpd': 0,
            'ever_90dpd': 0,
            'time_to_default_months': None
        }
    
    # Calcular default según regla
    if default_rule == '90dias_o_castigo':
        default_flag, default_date = check_default_90dpd_or_castigo(loan_payments, perf_start, perf_end)
    else:
        raise ValueError(f"Regla de default no soportada: {default_rule}")
    
    # Métricas de DPD
    dpd_max = int(perf_payments['dias_atraso'].max()) if 'dias_atraso' in perf_payments.columns else 0
    dpd_max = max(0, dpd_max)  # Asegurar >= 0
    
    ever_30dpd = 1 if (perf_payments['dias_atraso'] >= 30).any() else 0
    ever_60dpd = 1 if (perf_payments['dias_atraso'] >= 60).any() else 0
    ever_90dpd = 1 if (perf_payments['dias_atraso'] >= 90).any() else 0
    
    # Time to default
    time_to_default_months = None
    if default_flag == 1 and default_date is not None:
        # Se calculará después con application_date
        pass
    
    return {
        'default_flag': default_flag,
        'default_date': default_date,
        'dpd_max': dpd_max,
        'ever_30dpd': ever_30dpd,
        'ever_60dpd': ever_60dpd,
        'ever_90dpd': ever_90dpd,
        'time_to_default_months': time_to_default_months
    }


# -------------------------
# Funciones de agregados 6 meses
# -------------------------

def calculate_6m_metrics(loan_payments, base_date, _perf_start, perf_end):
    """
    Calcula métricas de facturación y pago en los primeros 6 meses.
    
    Args:
        loan_payments: DataFrame con pagos del préstamo
        base_date: datetime, fecha base (application_date)
        perf_start: datetime, inicio de ventana de performance
        perf_end: datetime, fin de ventana de performance
    
    Returns:
        dict: métricas de 6 meses
    """
    loan_payments['fecha_periodo_dt'] = pd.to_datetime(loan_payments['fecha_periodo'])
    
    # Ventana de 6 meses desde base_date
    six_month_end = base_date + relativedelta(months=6)
    
    # Recortar a performance window si es necesario
    window_end = min(six_month_end, perf_end)
    
    # Filtrar pagos en la ventana de 6 meses (hasta window_end)
    six_month_payments = loan_payments[
        (loan_payments['fecha_periodo_dt'] >= base_date) &
        (loan_payments['fecha_periodo_dt'] < window_end)
    ].copy()
    
    if len(six_month_payments) == 0:
        return {
            'monto_facturado_6m': 0.0,
            'monto_pagado_6m': 0.0,
            'ratio_pago_6m': 0.0
        }
    
    billed_6m = float(six_month_payments['monto_facturado'].sum())
    paid_6m = float(six_month_payments['monto_pagado'].sum())
    
    # Calcular ratio
    if billed_6m > 0:
        paid_ratio_6m = paid_6m / billed_6m
        # Clip a [0, 2] como validación
        paid_ratio_6m = max(0.0, min(2.0, paid_ratio_6m))
    else:
        paid_ratio_6m = 0.0
    
    return {
        'monto_facturado_6m': round(billed_6m, 2),
        'monto_pagado_6m': round(paid_6m, 2),
        'ratio_pago_6m': round(paid_ratio_6m, 4)
    }


# -------------------------
# Funciones de EAD y LGD
# -------------------------

def calculate_ead_at_default(loan_payments, default_date):
    """
    Calcula EAD (Exposure at Default) en la fecha de default.
    
    Args:
        loan_payments: DataFrame con pagos del préstamo
        default_date: datetime, fecha de default
    
    Returns:
        float: EAD en default_date o NaN
    """
    if default_date is None:
        return float('nan')
    
    loan_payments['fecha_periodo_dt'] = pd.to_datetime(loan_payments['fecha_periodo'])
    
    # Buscar el periodo correspondiente a default_date
    default_period = loan_payments[
        loan_payments['fecha_periodo_dt'] == default_date
    ]
    
    if len(default_period) == 0:
        # Buscar el periodo más cercano anterior
        before_default = loan_payments[
            loan_payments['fecha_periodo_dt'] <= default_date
        ]
        if len(before_default) > 0:
            default_period = before_default.nlargest(1, 'fecha_periodo_dt')
        else:
            return float('nan')
    
    ead = default_period['saldo_restante'].iloc[0]
    return round(float(ead), 2) if not pd.isna(ead) else float('nan')


def simulate_recovery_and_lgd(ead_at_default):
    """
    Simula recovery_amount y calcula LGD.
    
    Args:
        ead_at_default: float, exposición en default
    
    Returns:
        dict: recovery_amount y LGD
    """
    if pd.isna(ead_at_default) or ead_at_default <= 0:
        return {
            'monto_recuperado': 0.0,
            'lgd': float('nan')
        }
    
    # Recovery entre 10% y 60% de EAD
    recovery_rate = np.random.uniform(0.10, 0.60)
    recovery_amount = round(ead_at_default * recovery_rate, 2)
    
    # LGD = 1 - recovery/EAD
    lgd = 1.0 - (recovery_amount / ead_at_default)
    lgd = max(0.0, min(1.0, lgd))  # Clip a [0, 1]
    
    return {
        'monto_recuperado': recovery_amount,
        'lgd': round(lgd, 4)
    }


# -------------------------
# Funciones de split
# -------------------------

def create_stratified_split(targets_df, train_ratio=0.7, valid_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Crea split estratificado por default_flag.
    
    Args:
        targets_df: DataFrame con default_flag
        train_ratio: float, proporción de entrenamiento
        valid_ratio: float, proporción de validación
        test_ratio: float, proporción de test
        seed: int, semilla aleatoria
    
    Returns:
        Series: columna 'split' con valores {train, valid, test}
    """
    assert abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6, "Ratios deben sumar 1.0"
    
    # Verificar si es posible estratificar
    class_counts = targets_df['flag_default'].value_counts()
    can_stratify = (class_counts >= 2).all()
    
    if len(targets_df) < 3:
        splits = pd.Series(index=targets_df.index, dtype=str)
        if len(targets_df) == 0:
            return splits
        # Asignar al menos un registro a test si hay 2 muestras
        splits[:] = 'train'
        if len(targets_df) == 2:
            splits.iloc[-1] = 'test'
        return splits

    # Primero separar train del resto
    split_kwargs = {
        "test_size": (1 - train_ratio),
        "random_state": seed,
    }
    if can_stratify:
        split_kwargs["stratify"] = targets_df['flag_default']
    train_df, temp_df = train_test_split(
        targets_df,
        **split_kwargs,
    )
    
    # Luego separar valid y test del resto
    valid_size = valid_ratio / (valid_ratio + test_ratio)
    
    # Verificar si se puede estratificar en temp_df
    temp_class_counts = temp_df['flag_default'].value_counts()
    can_stratify_temp = (temp_class_counts >= 2).all()
    
    if len(temp_df) < 2:
        valid_df = temp_df.iloc[0:0]
        test_df = temp_df
    else:
        split_kwargs = {
            "test_size": (1 - valid_size),
            "random_state": seed,
        }
        if can_stratify_temp:
            split_kwargs["stratify"] = temp_df['flag_default']
        valid_df, test_df = train_test_split(
            temp_df,
            **split_kwargs,
        )
    
    # Crear serie de splits
    splits = pd.Series(index=targets_df.index, dtype=str)
    splits[train_df.index] = 'train'
    splits[valid_df.index] = 'valid'
    splits[test_df.index] = 'test'
    
    return splits


def create_oot_split(targets_df, apps_df, oot_months=3, seed=42):
    """
    Crea split Out-of-Time (OOT) basado en application_date.
    
    Args:
        targets_df: DataFrame con id_prestamo
        apps_df: DataFrame con fecha_solicitud
        oot_months: int, meses finales para test
        seed: int, semilla aleatoria (para train/valid)
    
    Returns:
        Series: columna 'split' con valores {train, valid, test}
    """
    # Merge para obtener application_date
    merged = targets_df.merge(
        apps_df[['id_credito', 'fecha_solicitud']],
        left_on='id_prestamo',
        right_on='id_credito',
        how='left'
    )
    
    merged['fecha_solicitud_dt'] = pd.to_datetime(merged['fecha_solicitud'])
    max_date = merged['fecha_solicitud_dt'].max()
    cutoff_date = max_date - relativedelta(months=oot_months)
    
    # Identificar test (últimos oot_months)
    test_mask = merged['fecha_solicitud_dt'] >= cutoff_date
    
    # Separar train y valid del resto
    train_valid_df = merged[~test_mask]
    
    if len(train_valid_df) > 0:
        train_df, valid_df = train_test_split(
            train_valid_df,
            test_size=0.2,  # 20% valid del train+valid
            random_state=seed
        )
    else:
        train_df = pd.DataFrame()
        valid_df = pd.DataFrame()
    
    # Crear serie de splits
    splits = pd.Series(index=targets_df.index, dtype=str)
    splits[merged[test_mask].index] = 'test'
    if len(train_df) > 0:
        splits[train_df.index] = 'train'
    if len(valid_df) > 0:
        splits[valid_df.index] = 'valid'
    
    # Rellenar con 'train' si queda algún NaN
    splits = splits.fillna('train')
    
    return splits


# -------------------------
# Función principal de generación
# -------------------------

def generate_targets(
    apps_df,
    payments_df,
    obs_window_months=3,
    perf_window_months=12,
    snapshot_date_str=None,
    default_rule='90dias_o_castigo',
    split_strategy='stratified',
    train_valid_test='70,15,15',
    oot_months=3,
    simulate_recovery=False,
    show_progress=True,
    seed=42
):
    """
    Genera targets.csv a partir de applications y payments.
    
    Args:
        apps_df: DataFrame de current_applications
        payments_df: DataFrame de payments
        obs_window_months: int, meses de ventana de observación
        perf_window_months: int, meses de ventana de performance
        snapshot_date_str: str opcional, fecha de snapshot
        default_rule: str, regla de default
        split_strategy: str, 'stratified' o 'oot'
        train_valid_test: str, ratios separados por comas
        oot_months: int, meses para OOT
        simulate_recovery: bool, simular recovery y LGD
        seed: int, semilla aleatoria
    
    Returns:
        DataFrame: targets generados
    """
    np.random.seed(seed)
    
    # Validaciones iniciales
    required_apps_cols = ['id_credito', 'id_cliente', 'id_solicitud', 'fecha_solicitud']
    missing_apps = [col for col in required_apps_cols if col not in apps_df.columns]
    if missing_apps:
        raise ValueError(f"Faltan columnas en applications: {missing_apps}")
    
    required_payments_cols = ['id_prestamo', 'fecha_periodo', 'dias_atraso', 'estado_pago', 'monto_facturado', 'monto_pagado', 'saldo_restante']
    missing_payments = [col for col in required_payments_cols if col not in payments_df.columns]
    if missing_payments:
        raise ValueError(f"Faltan columnas en payments: {missing_payments}")
    
    # Verificar NaNs en claves
    for col in ['id_credito', 'id_cliente', 'id_solicitud']:
        if apps_df[col].isna().any():
            raise ValueError(f"NaNs encontrados en {col} de applications")
    
    # Convertir fechas
    apps_df['fecha_solicitud_dt'] = pd.to_datetime(apps_df['fecha_solicitud'])
    
    # Derivar snapshot_date
    snapshot_date = derive_snapshot_date(payments_df, snapshot_date_str)
    
    # Inicializar lista de registros
    targets_records = []
    
    iterator = apps_df.iterrows()
    progress_enabled = show_progress and len(apps_df) > 0
    if progress_enabled:
        if tqdm is None:
            print("[INFO] tqdm no está instalado; la barra de progreso se deshabilita.")
            progress_enabled = False
        else:
            iterator = tqdm(
                iterator,
                total=len(apps_df),
                desc="Procesando préstamos",
                unit="préstamo",
            )

    # Procesar cada préstamo
    for _, app_row in iterator:
        loan_id = app_row['id_credito']
        client_id = app_row['id_cliente']
        application_id = app_row['id_solicitud']
        application_date = app_row['fecha_solicitud_dt']
        
        # Filtrar pagos del préstamo
        loan_payments = payments_df[payments_df['id_prestamo'] == loan_id].copy()
        
        if len(loan_payments) == 0:
            # Si no hay pagos, crear registro con valores por defecto
            targets_records.append({
                'id_prestamo': loan_id,
                'id_cliente': client_id,
                'id_solicitud': application_id,
                'fecha_corte': snapshot_date.strftime('%Y-%m-%d'),
                'ventana_observacion_meses': obs_window_months,
                'ventana_performance_meses': perf_window_months,
                'regla_default': default_rule,
                'flag_default': 0,
                'fecha_default': None,
                'dpd_maximo': 0,
                'flag_30_dias': 0,
                'flag_60_dias': 0,
                'flag_90_dias': 0,
                'meses_hasta_default': None,
                'monto_facturado_6m': 0.0,
                'monto_pagado_6m': 0.0,
                'ratio_pago_6m': 0.0,
                'ead_en_default': float('nan'),
                'monto_recuperado': 0.0,
                'lgd': float('nan'),
                'split': None,  # Se asignará después
                'version_target': 'v1.0'
            })
            continue
        
        # Calcular ventanas
        _, _, perf_start, perf_end = calculate_windows(
            application_date, obs_window_months, perf_window_months
        )
        
        # Calcular métricas de default
        default_metrics = calculate_default_metrics(
            loan_payments, perf_start, perf_end, default_rule
        )
        
        # Calcular time_to_default_months
        time_to_default_months = None
        if default_metrics['default_flag'] == 1 and default_metrics['default_date'] is not None:
            delta = default_metrics['default_date'] - application_date
            time_to_default_months = round(delta.days / 30.0, 2)
        
        # Calcular métricas de 6 meses
        six_month_metrics = calculate_6m_metrics(
            loan_payments, application_date, perf_start, perf_end
        )
        
        # Calcular EAD
        ead_at_default = calculate_ead_at_default(
            loan_payments, default_metrics['default_date']
        )
        
        # Simular recovery y LGD si se solicita
        recovery_amount = 0.0
        lgd = float('nan')
        if simulate_recovery:
            recovery_lgd = simulate_recovery_and_lgd(ead_at_default)
            recovery_amount = recovery_lgd['monto_recuperado']
            lgd = recovery_lgd['lgd']
        
        # Crear registro
        record = {
            'id_prestamo': loan_id,
            'id_cliente': client_id,
            'id_solicitud': application_id,
            'fecha_corte': snapshot_date.strftime('%Y-%m-%d'),
            'ventana_observacion_meses': obs_window_months,
            'ventana_performance_meses': perf_window_months,
            'regla_default': default_rule,
            'flag_default': default_metrics['default_flag'],
            'fecha_default': default_metrics['default_date'].strftime('%Y-%m-%d') if default_metrics['default_date'] is not None else None,
            'dpd_maximo': default_metrics['dpd_max'],
            'flag_30_dias': default_metrics['ever_30dpd'],
            'flag_60_dias': default_metrics['ever_60dpd'],
            'flag_90_dias': default_metrics['ever_90dpd'],
            'meses_hasta_default': time_to_default_months,
            'monto_facturado_6m': six_month_metrics['monto_facturado_6m'],
            'monto_pagado_6m': six_month_metrics['monto_pagado_6m'],
            'ratio_pago_6m': six_month_metrics['ratio_pago_6m'],
            'ead_en_default': ead_at_default,
            'monto_recuperado': recovery_amount,
            'lgd': lgd,
            'split': None,  # Se asignará después
            'version_target': 'v1.0'
        }
        
        targets_records.append(record)
    
    # Crear DataFrame
    targets_df = pd.DataFrame(targets_records)
    
    # Crear split
    if split_strategy == 'stratified':
        ratios = [float(x) / 100.0 for x in train_valid_test.split(',')]
        targets_df['split'] = create_stratified_split(
            targets_df, ratios[0], ratios[1], ratios[2], seed=seed
        )
    elif split_strategy == 'oot':
        targets_df['split'] = create_oot_split(
            targets_df, apps_df, oot_months, seed=seed
        )
    else:
        raise ValueError(f"Estrategia de split no soportada: {split_strategy}")
    
    # Validaciones finales
    # Validar que default_date está en performance_window si default_flag=1
    defaults = targets_df[targets_df['flag_default'] == 1]
    if len(defaults) > 0:
        for _, row in defaults.iterrows():
            if pd.notna(row['fecha_default']):
                app_date = apps_df[apps_df['id_credito'] == row['id_prestamo']]['fecha_solicitud_dt'].iloc[0]
                _, _, perf_start, perf_end = calculate_windows(
                    app_date, obs_window_months, perf_window_months
                )
                default_date_dt = pd.to_datetime(row['fecha_default'])
                if not (perf_start <= default_date_dt < perf_end):
                    print(f"[WARNING] fecha_default fuera de performance_window para id_prestamo={row['id_prestamo']}")
    
    # Validar rangos
    assert (targets_df['dpd_maximo'] >= 0).all(), "dpd_maximo debe ser >= 0"
    assert (targets_df['ratio_pago_6m'].between(0, 2, inclusive='both')).all(), "ratio_pago_6m debe estar en [0, 2]"
    if simulate_recovery:
        lgd_valid = targets_df['lgd'].dropna()
        if len(lgd_valid) > 0:
            assert (lgd_valid.between(0, 1, inclusive='both')).all(), "LGD debe estar en [0, 1]"
    
    return targets_df


# -------------------------
# CLI y main
# -------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Genera targets.csv a partir de current_applications.csv y payments.csv'
    )
    
    parser.add_argument(
        '--apps',
        type=str,
        default='../Synthetic_data/current_applications.csv',
        help='Ruta a current_applications.csv (default: ../Synthetic_data/current_applications.csv)'
    )
    
    parser.add_argument(
        '--payments',
        type=str,
        default='../Synthetic_data/payments.csv',
        help='Ruta a payments.csv (default: ../Synthetic_data/payments.csv)'
    )
    
    parser.add_argument(
        '--out',
        type=str,
        default='../Synthetic_data/targets.csv',
        help='Ruta de salida para targets.csv (default: ../Synthetic_data/targets.csv)'
    )
    
    parser.add_argument(
        '--obs_window_months',
        type=int,
        default=3,
        help='Meses de ventana de observación (default: 3)'
    )
    
    parser.add_argument(
        '--perf_window_months',
        type=int,
        default=12,
        help='Meses de ventana de performance (default: 12)'
    )
    
    parser.add_argument(
        '--snapshot_date',
        type=str,
        default=None,
        help='Fecha de snapshot en formato YYYY-MM-DD (opcional)'
    )
    
    parser.add_argument(
        '--default_rule',
        type=str,
        default='90dias_o_castigo',
        help='Regla de default (default: 90dias_o_castigo)'
    )
    
    parser.add_argument(
        '--split_strategy',
        type=str,
        default='stratified',
        choices=['stratified', 'oot'],
        help='Estrategia de split (default: stratified)'
    )
    
    parser.add_argument(
        '--train_valid_test',
        type=str,
        default='70,15,15',
        help='Ratios de split separados por comas (default: 70,15,15)'
    )
    
    parser.add_argument(
        '--oot_months',
        type=int,
        default=3,
        help='Meses para split OOT (default: 3)'
    )
    
    parser.add_argument(
        '--simulate_recovery',
        action='store_true',
        help='Simular monto_recuperado y LGD'
    )

    parser.add_argument(
        '--no_progress',
        action='store_true',
        help='Desactiva la barra de progreso'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Semilla aleatoria (default: 42)'
    )
    
    args = parser.parse_args()
    
    apps_path = Path(args.apps).expanduser().resolve()
    payments_path = Path(args.payments).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    
    # Verificar existencia de archivos
    if not apps_path.exists():
        raise FileNotFoundError(f"No se encontró: {apps_path}")
    if not payments_path.exists():
        raise FileNotFoundError(f"No se encontró: {payments_path}")
    
    # Crear directorio de salida si no existe
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Cargar datos
    print(f"[INFO] Cargando {apps_path}...")
    apps_df = pd.read_csv(apps_path)
    
    print(f"[INFO] Cargando {payments_path}...")
    payments_df = pd.read_csv(payments_path)
    
    # Generar targets
    print("[INFO] Generando targets...")
    targets_df = generate_targets(
        apps_df=apps_df,
        payments_df=payments_df,
        obs_window_months=args.obs_window_months,
        perf_window_months=args.perf_window_months,
        snapshot_date_str=args.snapshot_date,
        default_rule=args.default_rule,
        split_strategy=args.split_strategy,
        train_valid_test=args.train_valid_test,
        oot_months=args.oot_months,
        simulate_recovery=args.simulate_recovery,
        show_progress=not args.no_progress,
        seed=args.seed
    )
    
    # Guardar
    targets_df.to_csv(out_path, index=False)
    print(f"[OK] targets.csv generado (préstamos={len(targets_df)})")
    
    # Estadísticas
    default_rate = targets_df['flag_default'].mean() * 100
    dpd_max_p95 = targets_df['dpd_maximo'].quantile(0.95)
    
    print(f"Default rate: {default_rate:.1f}% | dpd_max p95: {dpd_max_p95:.0f}", end='')
    
    if args.simulate_recovery:
        lgd_mean = targets_df['lgd'].dropna().mean()
        if not pd.isna(lgd_mean):
            print(f" | LGD medio: {lgd_mean:.2f}", end='')
    
    print()
    
    # Split counts
    split_counts = targets_df['split'].value_counts()
    print("Split: ", end='')
    print(', '.join([f"{k}={v}" for k, v in split_counts.items()]))


if __name__ == '__main__':
    main()

