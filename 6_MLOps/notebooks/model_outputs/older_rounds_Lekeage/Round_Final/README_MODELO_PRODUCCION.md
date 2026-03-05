# Modelos de Producción - Round Final

**Guía de Uso para Bots, Agentes y APIs Externas**

---

## 📋 Resumen

Este directorio contiene los **modelos finales de producción** entrenados basados en **Round 7**:

1. **Modelo FULL** (`full/ensemble_full_pipeline.joblib`): Para clientes con historial crediticio
2. **Modelo NO_HISTORY** (`no_history/lightgbm_no_history_pipeline.joblib`): Para clientes nuevos

Ambos modelos son **pipelines completos** (preprocesamiento + modelo) listos para consumo.

---

## 📁 Estructura de Archivos

```
Round_Final/
├── full/
│   ├── ensemble_full_pipeline.joblib      ← Modelo FULL (para bots/agentes)
│   ├── metrics_full.csv                   ← Métricas del modelo
│   ├── model_report_full.md               ← Reporte detallado
│   ├── roc_curve_full.jpg                 ← Gráfica ROC
│   └── pr_curve_full.jpg                  ← Gráfica Precision-Recall
├── no_history/
│   ├── lightgbm_no_history_pipeline.joblib ← Modelo NO_HISTORY (para bots/agentes)
│   ├── metrics_no_history.csv             ← Métricas del modelo
│   ├── model_report_no_history.md         ← Reporte detallado
│   ├── roc_curve_no_history.jpg           ← Gráfica ROC
│   └── pr_curve_no_history.jpg            ← Gráfica Precision-Recall
├── model_report_full_vs_no_history.md     ← Comparativa global
├── roc_curve_full_vs_no_history.jpg       ← Gráfica comparativa ROC
└── pr_curve_full_vs_no_history.jpg        ← Gráfica comparativa PR
```

---

## 🚀 Uso Básico para Bots/Agentes

### 1. Cargar el Modelo

```python
import joblib
import pandas as pd
from pathlib import Path

# Determinar qué modelo usar según tipo de cliente
tiene_historial = True  # True si cliente tiene historial, False si es nuevo

# Cargar modelo apropiado
if tiene_historial:
    model_path = Path("model_outputs/Round_Final/full/ensemble_full_pipeline.joblib")
else:
    model_path = Path("model_outputs/Round_Final/no_history/lightgbm_no_history_pipeline.joblib")

model = joblib.load(model_path)
```

### 2. Preparar los Datos

#### Para Clientes con Historial (FULL)

```python
# DataFrame con todas las features (incluye histórico)
X_cliente = pd.DataFrame({
    # Features demográficas
    "edad": [35],
    "genero": ["M"],
    "estado_civil": ["CASADO"],
    # ... más features ...
    
    # Features históricas (IMPORTANTE: solo para FULL)
    "pay_0": [0],
    "pay_1": [0],
    "credit_num_creditos": [3],
    "credit_score_promedio": [750],
    # ... más features históricas ...
})
```

#### Para Clientes Nuevos (NO_HISTORY)

**⚠️ IMPORTANTE**: Para NO_HISTORY, debes aplicar **feature engineering avanzado** antes de predecir:

```python
import numpy as np

# DataFrame base (SIN histórico)
X_cliente = pd.DataFrame({
    # Features demográficas
    "edad": [35],
    "genero": ["M"],
    "estado_civil": ["CASADO"],
    "nivel_educativo": ["UNIVERSITARIO"],
    "tipo_empleo": ["FIJO"],
    "situacion_vivienda": ["PROPIA"],
    # ... más features ...
})

# Aplicar feature engineering avanzado (IMPORTANTE)
# Ratios financieros
if "app_cuota_mensual" in X_cliente.columns and "ingreso_verificado" in X_cliente.columns:
    X_cliente["ratio_cuota_ingreso"] = (
        X_cliente["app_cuota_mensual"] / 
        (X_cliente["ingreso_verificado"].replace(0, np.nan).fillna(0) + 1)
    )

if "app_monto_solicitado" in X_cliente.columns and "ingreso_verificado" in X_cliente.columns:
    X_cliente["ratio_monto_ingreso"] = (
        X_cliente["app_monto_solicitado"] / 
        (X_cliente["ingreso_verificado"].replace(0, np.nan).fillna(0) + 1)
    )

if "dependientes" in X_cliente.columns and "ingreso_anual" in X_cliente.columns:
    X_cliente["ratio_dependientes_carga"] = (
        X_cliente["dependientes"] / 
        (X_cliente["ingreso_anual"].replace(0, np.nan).fillna(0) + 1)
    )

# Scores de riesgo documental
if all(col in X_cliente.columns for col in ["doc_avg_alteracion", "doc_total", "doc_flag_inconsistencias"]):
    X_cliente["doc_risk_score"] = (
        X_cliente["doc_avg_alteracion"] * 
        X_cliente["doc_total"] * 
        (1 + X_cliente["doc_flag_inconsistencias"])
    )

if "doc_avg_confianza" in X_cliente.columns and "doc_max_alteracion" in X_cliente.columns:
    X_cliente["doc_consistency_score"] = (
        X_cliente["doc_avg_confianza"] / 
        (1 + X_cliente["doc_max_alteracion"])
    )

# Features temporales
if "app_fecha_solicitud" in X_cliente.columns:
    dt = pd.to_datetime(X_cliente["app_fecha_solicitud"], errors="coerce")
    X_cliente["solicitud_mes"] = dt.dt.month.fillna(0).astype(int)
    X_cliente["solicitud_dia_semana"] = dt.dt.weekday.fillna(0).astype(int)
    X_cliente["solicitud_hora"] = dt.dt.hour.fillna(0).astype(int)
```

### 3. Hacer Predicciones

```python
# Predecir probabilidad de default
proba_default = model.predict_proba(X_cliente)[:, 1]  # Probabilidad entre 0 y 1
prediccion = model.predict(X_cliente)  # 0 = bueno, 1 = default

# Resultados
print(f"Probabilidad de default: {proba_default[0]:.4f} ({proba_default[0]*100:.2f}%)")
print(f"Predicción: {'Default' if prediccion[0] == 1 else 'Bueno'}")
```

### 4. Tomar Decisión según Estrategia

#### Para Clientes con Historial (FULL)

```python
# Estrategia: Decisión automatizada con alta confianza
umbral_aprobacion = 0.5  # Ajustar según análisis de negocio

if proba_default[0] < umbral_aprobacion:
    decision = "APROBAR"
    razon = f"Riesgo bajo (score: {1 - proba_default[0]:.2f})"
else:
    decision = "RECHAZAR"
    razon = f"Riesgo alto (score: {proba_default[0]:.2f})"
```

#### Para Clientes Nuevos (NO_HISTORY)

```python
# Estrategia: Aproximación de riesgo con proceso de negocio
proba_default_val = proba_default[0]

if proba_default_val > 0.7:
    # Zona Verde: Aprobar automáticamente
    decision = "APROBAR"
    razon = f"Riesgo bajo - Zona Verde (score: {1 - proba_default_val:.2f})"
    requiere_revision = False
elif proba_default_val > 0.4:
    # Zona Amarilla: Revisión manual obligatoria
    decision = "REVISAR_MANUALMENTE"
    razon = f"Riesgo moderado - Zona Amarilla (score: {1 - proba_default_val:.2f})"
    requiere_revision = True
else:
    # Zona Roja: Rechazar automáticamente
    decision = "RECHAZAR"
    razon = f"Riesgo alto - Zona Roja (score: {proba_default_val:.2f})"
    requiere_revision = False

print(f"Decisión: {decision}")
print(f"Razón: {razon}")
print(f"Requiere revisión manual: {requiere_revision}")
```

---

## 📊 Métricas de los Modelos

### Modelo FULL (Ensemble XGB+LGBM)

| Métrica | Valor | Interpretación |
|---------|-------|----------------|
| **ROC AUC** | ~0.9998 | Excelente separación |
| **PR AUC** | ~0.9929 | Excelente captura de defaults |
| **F1 Test** | ~0.9553 | Excelente balance precisión/recall |
| **Confianza** | **MUY ALTA** | Decisión automatizada segura |

### Modelo NO_HISTORY (LightGBM)

| Métrica | Valor | Interpretación |
|---------|-------|----------------|
| **ROC AUC** | ~0.8099 | Bueno para cold start |
| **PR AUC** | ~0.3736 | Aceptable para cold start |
| **F1 Test** | ~0.4820 | Aceptable para cold start |
| **Confianza** | **MODERADA** | Requiere proceso de negocio |

---

## ⚠️ Consideraciones Importantes

### 1. Feature Engineering para NO_HISTORY

**CRÍTICO**: Si usas el modelo NO_HISTORY, debes aplicar el feature engineering avanzado antes de predecir:

- ✅ Ratios financieros: `ratio_cuota_ingreso`, `ratio_monto_ingreso`, `ratio_dependientes_carga`
- ✅ Scores documentales: `doc_risk_score`, `doc_consistency_score`
- ✅ Features temporales: `solicitud_mes`, `solicitud_dia_semana`, `solicitud_hora`

**Si no aplicas el feature engineering, el modelo dará resultados incorrectos.**

### 2. Columnas Requeridas

Asegúrate de que tu DataFrame tenga **todas las columnas** que el modelo espera:

- Para FULL: Todas las features (incluye histórico)
- Para NO_HISTORY: Solo features sin histórico (más feature engineering aplicado)

### 3. Columnas Excluidas

**NO incluir** estas columnas en el DataFrame de predicción:

- `flag_default` (target)
- `id_cliente`, `id_prestamo`, `id_solicitud`, `nombre_completo` (identificadores)
- `flag_30_dias`, `flag_60_dias`, `flag_90_dias` (targets auxiliares)
- `app_pd_estimada`, `app_indicador_incumplimiento`, `app_categoria_riesgo` (leakage)
- `es_cliente_nuevo` (no se usa en el modelo)

### 4. Manejo de Valores Faltantes

El pipeline maneja automáticamente:
- Variables categóricas: `OneHotEncoder` con `handle_unknown="ignore"`
- Variables numéricas: Se pasan tal cual (ajustar según tu caso)

**Recomendación**: Imputar valores faltantes antes de pasar al modelo si es posible.

### 5. Umbrales de Decisión

Los umbrales recomendados son **guías iniciales**. Debes ajustarlos según:

- Análisis de ganancias/pérdidas
- Feedback de producción
- Estrategia de negocio (conservadora vs agresiva)

---

## 🔧 Función Helper para Bots/Agentes

```python
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

def predecir_riesgo_credito(X_cliente: pd.DataFrame, tiene_historial: bool) -> dict:
    """
    Función helper para predecir riesgo crediticio.
    
    Args:
        X_cliente: DataFrame con features del cliente
        tiene_historial: True si cliente tiene historial, False si es nuevo
        
    Returns:
        dict: Resultados de la predicción
    """
    # Cargar modelo apropiado
    if tiene_historial:
        model_path = Path("model_outputs/Round_Final/full/ensemble_full_pipeline.joblib")
    else:
        model_path = Path("model_outputs/Round_Final/no_history/lightgbm_no_history_pipeline.joblib")
        # Aplicar feature engineering avanzado
        X_cliente = aplicar_feature_engineering_no_history(X_cliente)
    
    model = joblib.load(model_path)
    
    # Predecir
    proba_default = model.predict_proba(X_cliente)[:, 1][0]
    prediccion = model.predict(X_cliente)[0]
    
    # Determinar decisión
    if tiene_historial:
        # FULL: Decisión automatizada
        umbral = 0.5
        if proba_default < umbral:
            decision = "APROBAR"
            razon = f"Riesgo bajo (score: {1 - proba_default:.2f})"
        else:
            decision = "RECHAZAR"
            razon = f"Riesgo alto (score: {proba_default:.2f})"
        requiere_revision = False
    else:
        # NO_HISTORY: Aproximación con proceso de negocio
        if proba_default > 0.7:
            decision = "APROBAR"
            razon = f"Riesgo bajo - Zona Verde (score: {1 - proba_default:.2f})"
            requiere_revision = False
        elif proba_default > 0.4:
            decision = "REVISAR_MANUALMENTE"
            razon = f"Riesgo moderado - Zona Amarilla (score: {1 - proba_default:.2f})"
            requiere_revision = True
        else:
            decision = "RECHAZAR"
            razon = f"Riesgo alto - Zona Roja (score: {proba_default:.2f})"
            requiere_revision = False
    
    return {
        "proba_default": float(proba_default),
        "prediccion": int(prediccion),
        "decision": decision,
        "razon": razon,
        "requiere_revision": requiere_revision,
        "modelo_usado": "FULL" if tiene_historial else "NO_HISTORY",
    }


def aplicar_feature_engineering_no_history(X: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica feature engineering avanzado para NO_HISTORY.
    
    IMPORTANTE: Debe aplicarse antes de usar el modelo NO_HISTORY.
    """
    X = X.copy()
    
    # Ratios financieros
    if {"app_cuota_mensual", "ingreso_verificado"}.issubset(X.columns):
        X["ratio_cuota_ingreso"] = (
            X["app_cuota_mensual"] / (X["ingreso_verificado"].replace(0, np.nan).fillna(0) + 1)
        )
    
    if {"app_monto_solicitado", "ingreso_verificado"}.issubset(X.columns):
        X["ratio_monto_ingreso"] = (
            X["app_monto_solicitado"] / (X["ingreso_verificado"].replace(0, np.nan).fillna(0) + 1)
        )
    
    if {"dependientes", "ingreso_anual"}.issubset(X.columns):
        X["ratio_dependientes_carga"] = (
            X["dependientes"] / (X["ingreso_anual"].replace(0, np.nan).fillna(0) + 1)
        )
    
    # Scores de riesgo documental
    if all(col in X.columns for col in ["doc_avg_alteracion", "doc_total", "doc_flag_inconsistencias"]):
        X["doc_risk_score"] = (
            X["doc_avg_alteracion"] * X["doc_total"] * (1 + X["doc_flag_inconsistencias"])
        )
    
    if {"doc_avg_confianza", "doc_max_alteracion"}.issubset(X.columns):
        X["doc_consistency_score"] = (
            X["doc_avg_confianza"] / (1 + X["doc_max_alteracion"])
        )
    
    # Features temporales
    if "app_fecha_solicitud" in X.columns:
        dt = pd.to_datetime(X["app_fecha_solicitud"], errors="coerce")
        X["solicitud_mes"] = dt.dt.month.fillna(0).astype(int)
        X["solicitud_dia_semana"] = dt.dt.weekday.fillna(0).astype(int)
        X["solicitud_hora"] = dt.dt.hour.fillna(0).astype(int)
    
    return X


# Ejemplo de uso
if __name__ == "__main__":
    # Cliente con historial
    X_full = pd.DataFrame({...})  # Features incluyendo histórico
    resultado_full = predecir_riesgo_credito(X_full, tiene_historial=True)
    print(resultado_full)
    
    # Cliente nuevo
    X_new = pd.DataFrame({...})  # Features sin histórico
    resultado_new = predecir_riesgo_credito(X_new, tiene_historial=False)
    print(resultado_new)
```

---

## 📝 Ejemplo Completo para API

```python
from flask import Flask, request, jsonify
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)

# Cargar modelos al inicio (una sola vez)
MODEL_FULL = joblib.load(Path("model_outputs/Round_Final/full/ensemble_full_pipeline.joblib"))
MODEL_NO_HISTORY = joblib.load(Path("model_outputs/Round_Final/no_history/lightgbm_no_history_pipeline.joblib"))

@app.route("/predict", methods=["POST"])
def predict():
    """
    Endpoint para predecir riesgo crediticio.
    
    Request body:
    {
        "tiene_historial": true/false,
        "features": {
            "edad": 35,
            "genero": "M",
            ...
        }
    }
    """
    data = request.json
    tiene_historial = data.get("tiene_historial", False)
    features = data.get("features", {})
    
    # Convertir a DataFrame
    X = pd.DataFrame([features])
    
    # Seleccionar modelo
    if tiene_historial:
        model = MODEL_FULL
    else:
        model = MODEL_NO_HISTORY
        # Aplicar feature engineering para NO_HISTORY
        X = aplicar_feature_engineering_no_history(X)
    
    # Predecir
    proba_default = model.predict_proba(X)[:, 1][0]
    prediccion = model.predict(X)[0]
    
    # Determinar decisión
    if tiene_historial:
        decision = "APROBAR" if proba_default < 0.5 else "RECHAZAR"
    else:
        if proba_default > 0.7:
            decision = "APROBAR"
        elif proba_default > 0.4:
            decision = "REVISAR_MANUALMENTE"
        else:
            decision = "RECHAZAR"
    
    return jsonify({
        "proba_default": float(proba_default),
        "prediccion": int(prediccion),
        "decision": decision,
        "modelo_usado": "FULL" if tiene_historial else "NO_HISTORY",
    })
```

---

## 📞 Soporte

Para consultas o problemas:
- Revisar reportes en `model_report_*.md`
- Consultar logs en `training_log_round_final.log`
- Verificar que el feature engineering esté aplicado correctamente para NO_HISTORY

---

**Versión**: Round Final (Basado en Round 7)  
**Última Actualización**: Post-análisis Round 8  
**Estado**: ✅ **LISTO PARA PRODUCCIÓN**

