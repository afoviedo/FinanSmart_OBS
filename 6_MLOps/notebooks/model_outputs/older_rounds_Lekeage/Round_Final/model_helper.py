"""
Helper Module para Bots/Agentes - Modelos de Producción Round Final
====================================================================

Este módulo proporciona funciones helper para usar los modelos de producción
desde bots, agentes o APIs externas.

Uso:
    from model_helper import predecir_riesgo_credito, aplicar_feature_engineering_no_history
    
    # Predecir riesgo
    resultado = predecir_riesgo_credito(X_cliente, tiene_historial=True)
    print(resultado)
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Union, Tuple


# Rutas de los modelos (ajustar según tu estructura de directorios)
MODEL_FULL_PATH = Path(__file__).parent / "full" / "ensemble_full_pipeline.joblib"
MODEL_NO_HISTORY_PATH = Path(__file__).parent / "no_history" / "lightgbm_no_history_pipeline.joblib"


def aplicar_feature_engineering_no_history(X: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica feature engineering avanzado para modelo NO_HISTORY.
    
    IMPORTANTE: Esta función DEBE aplicarse antes de usar el modelo NO_HISTORY.
    El modelo espera estas features derivadas, sin ellas dará resultados incorrectos.
    
    Args:
        X: DataFrame con features base del cliente (sin histórico)
        
    Returns:
        DataFrame con feature engineering aplicado
        
    Features generadas:
        - ratio_cuota_ingreso: app_cuota_mensual / ingreso_verificado
        - ratio_monto_ingreso: app_monto_solicitado / ingreso_verificado
        - ratio_dependientes_carga: dependientes / ingreso_anual
        - doc_risk_score: Score de riesgo documental
        - doc_consistency_score: Score de consistencia documental
        - solicitud_mes: Mes de la solicitud (1-12)
        - solicitud_dia_semana: Día de la semana (0=Lunes, 6=Domingo)
        - solicitud_hora: Hora de la solicitud (0-23)
    """
    X = X.copy()
    
    # Ratios financieros
    if {"app_cuota_mensual", "ingreso_verificado"}.issubset(X.columns):
        X["ratio_cuota_ingreso"] = (
            X["app_cuota_mensual"] / 
            (X["ingreso_verificado"].replace(0, np.nan).fillna(0) + 1)
        )
    
    if {"app_monto_solicitado", "ingreso_verificado"}.issubset(X.columns):
        X["ratio_monto_ingreso"] = (
            X["app_monto_solicitado"] / 
            (X["ingreso_verificado"].replace(0, np.nan).fillna(0) + 1)
        )
    
    if {"dependientes", "ingreso_anual"}.issubset(X.columns):
        X["ratio_dependientes_carga"] = (
            X["dependientes"] / 
            (X["ingreso_anual"].replace(0, np.nan).fillna(0) + 1)
        )
    
    # Scores de riesgo y consistencia de documentos
    if all(col in X.columns for col in ["doc_avg_alteracion", "doc_total", "doc_flag_inconsistencias"]):
        X["doc_risk_score"] = (
            X["doc_avg_alteracion"] * 
            X["doc_total"] * 
            (1 + X["doc_flag_inconsistencias"])
        )
    
    if {"doc_avg_confianza", "doc_max_alteracion"}.issubset(X.columns):
        X["doc_consistency_score"] = (
            X["doc_avg_confianza"] / 
            (1 + X["doc_max_alteracion"])
        )
    
    # Timestamp engineering (app_fecha_solicitud)
    if "app_fecha_solicitud" in X.columns:
        dt = pd.to_datetime(X["app_fecha_solicitud"], errors="coerce")
        X["solicitud_mes"] = dt.dt.month.fillna(0).astype(int)
        X["solicitud_dia_semana"] = dt.dt.weekday.fillna(0).astype(int)
        X["solicitud_hora"] = dt.dt.hour.fillna(0).astype(int)
    
    return X


def cargar_modelo(tiene_historial: bool):
    """
    Carga el modelo apropiado según el tipo de cliente.
    
    Args:
        tiene_historial: True si cliente tiene historial, False si es nuevo
        
    Returns:
        Modelo cargado (sklearn Pipeline)
    """
    if tiene_historial:
        model_path = MODEL_FULL_PATH
    else:
        model_path = MODEL_NO_HISTORY_PATH
    
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo no encontrado en: {model_path}")
    
    return joblib.load(model_path)


def predecir_riesgo_credito(
    X_cliente: pd.DataFrame,
    tiene_historial: bool,
    umbral_aprobacion_full: float = 0.5,
    umbral_verde_no_history: float = 0.7,
    umbral_amarillo_no_history: float = 0.4,
) -> Dict[str, Union[float, int, str, bool]]:
    """
    Predice el riesgo crediticio de un cliente.
    
    Esta es la función principal que deben usar bots/agentes para obtener
    predicciones del modelo.
    
    Args:
        X_cliente: DataFrame con features del cliente (una sola fila)
        tiene_historial: True si cliente tiene historial crediticio, False si es nuevo
        umbral_aprobacion_full: Umbral para aprobar/rechazar en FULL (default: 0.5)
        umbral_verde_no_history: Umbral para zona verde en NO_HISTORY (default: 0.7)
        umbral_amarillo_no_history: Umbral para zona amarilla en NO_HISTORY (default: 0.4)
        
    Returns:
        dict con resultados de la predicción:
        {
            "proba_default": float,  # Probabilidad de default (0-1)
            "score_riesgo": float,   # Score de riesgo (1 - proba_default)
            "prediccion": int,       # 0=bueno, 1=default
            "decision": str,         # "APROBAR", "RECHAZAR", "REVISAR_MANUALMENTE"
            "razon": str,            # Razón de la decisión
            "requiere_revision": bool,  # Si requiere revisión manual
            "modelo_usado": str,     # "FULL" o "NO_HISTORY"
            "zona": str,             # "Verde", "Amarilla", "Roja" (solo NO_HISTORY)
        }
    """
    # Cargar modelo apropiado
    model = cargar_modelo(tiene_historial)
    
    # Aplicar feature engineering para NO_HISTORY
    if not tiene_historial:
        X_cliente = aplicar_feature_engineering_no_history(X_cliente)
    
    # Predecir
    proba_default = model.predict_proba(X_cliente)[:, 1][0]
    prediccion = model.predict(X_cliente)[0]
    score_riesgo = 1 - proba_default
    
    # Determinar decisión según estrategia
    if tiene_historial:
        # FULL: Decisión automatizada con alta confianza
        if proba_default < umbral_aprobacion_full:
            decision = "APROBAR"
            razon = f"Riesgo bajo (score de riesgo: {score_riesgo:.2f})"
            requiere_revision = False
        else:
            decision = "RECHAZAR"
            razon = f"Riesgo alto (probabilidad de default: {proba_default:.2f})"
            requiere_revision = False
        zona = None
    else:
        # NO_HISTORY: Aproximación con proceso de negocio
        if proba_default > umbral_verde_no_history:
            decision = "APROBAR"
            razon = f"Riesgo bajo - Zona Verde (score de riesgo: {score_riesgo:.2f})"
            requiere_revision = False
            zona = "Verde"
        elif proba_default > umbral_amarillo_no_history:
            decision = "REVISAR_MANUALMENTE"
            razon = (
                f"Riesgo moderado - Zona Amarilla "
                f"(probabilidad de default: {proba_default:.2f}, score de riesgo: {score_riesgo:.2f})"
            )
            requiere_revision = True
            zona = "Amarilla"
        else:
            decision = "RECHAZAR"
            razon = f"Riesgo alto - Zona Roja (probabilidad de default: {proba_default:.2f})"
            requiere_revision = False
            zona = "Roja"
    
    return {
        "proba_default": float(proba_default),
        "score_riesgo": float(score_riesgo),
        "prediccion": int(prediccion),
        "decision": decision,
        "razon": razon,
        "requiere_revision": requiere_revision,
        "modelo_usado": "FULL" if tiene_historial else "NO_HISTORY",
        "zona": zona,
    }


def predecir_batch(
    X_clientes: pd.DataFrame,
    tiene_historial: bool,
    umbral_aprobacion_full: float = 0.5,
    umbral_verde_no_history: float = 0.7,
    umbral_amarillo_no_history: float = 0.4,
) -> pd.DataFrame:
    """
    Predice el riesgo crediticio para múltiples clientes a la vez.
    
    Args:
        X_clientes: DataFrame con features de múltiples clientes (múltiples filas)
        tiene_historial: True si clientes tienen historial, False si son nuevos
        umbral_aprobacion_full: Umbral para aprobar/rechazar en FULL
        umbral_verde_no_history: Umbral para zona verde en NO_HISTORY
        umbral_amarillo_no_history: Umbral para zona amarilla en NO_HISTORY
        
    Returns:
        DataFrame con resultados de la predicción para cada cliente
    """
    # Cargar modelo
    model = cargar_modelo(tiene_historial)
    
    # Aplicar feature engineering para NO_HISTORY
    if not tiene_historial:
        X_clientes = aplicar_feature_engineering_no_history(X_clientes)
    
    # Predecir
    proba_default = model.predict_proba(X_clientes)[:, 1]
    prediccion = model.predict(X_clientes)
    score_riesgo = 1 - proba_default
    
    # Determinar decisiones
    resultados = []
    for i in range(len(X_clientes)):
        proba = proba_default[i]
        pred = prediccion[i]
        score = score_riesgo[i]
        
        if tiene_historial:
            if proba < umbral_aprobacion_full:
                decision = "APROBAR"
                requiere_revision = False
                zona = None
            else:
                decision = "RECHAZAR"
                requiere_revision = False
                zona = None
        else:
            if proba > umbral_verde_no_history:
                decision = "APROBAR"
                requiere_revision = False
                zona = "Verde"
            elif proba > umbral_amarillo_no_history:
                decision = "REVISAR_MANUALMENTE"
                requiere_revision = True
                zona = "Amarilla"
            else:
                decision = "RECHAZAR"
                requiere_revision = False
                zona = "Roja"
        
        resultados.append({
            "proba_default": proba,
            "score_riesgo": score,
            "prediccion": pred,
            "decision": decision,
            "requiere_revision": requiere_revision,
            "zona": zona,
        })
    
    return pd.DataFrame(resultados)


# Ejemplo de uso
if __name__ == "__main__":
    # Ejemplo 1: Cliente con historial
    X_full = pd.DataFrame({
        "edad": [35],
        "genero": ["M"],
        "estado_civil": ["CASADO"],
        # ... más features incluyendo histórico ...
    })
    
    resultado_full = predecir_riesgo_credito(X_full, tiene_historial=True)
    print("Cliente con historial:")
    print(resultado_full)
    
    # Ejemplo 2: Cliente nuevo
    X_new = pd.DataFrame({
        "edad": [28],
        "genero": ["F"],
        "estado_civil": ["SOLTERO"],
        "nivel_educativo": ["UNIVERSITARIO"],
        "tipo_empleo": ["FIJO"],
        "app_cuota_mensual": [500],
        "ingreso_verificado": [5000],
        "app_monto_solicitado": [50000],
        "dependientes": [0],
        "ingreso_anual": [60000],
        # ... más features sin histórico ...
    })
    
    resultado_new = predecir_riesgo_credito(X_new, tiene_historial=False)
    print("\nCliente nuevo:")
    print(resultado_new)

