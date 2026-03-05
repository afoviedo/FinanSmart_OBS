# Modelo Final de Producción - NO_HISTORY (Clientes Nuevos)

## Resumen de Métricas

- **Modelo**: LightGBM Individual
- **F1 Train**: **0.5652**
- **F1 Test**: **0.4675**
- **ROC AUC**: **0.8131**
- **PR AUC**: **0.3843**

## Uso del Modelo

### Cargar modelo:

```python
import joblib
model = joblib.load('lightgbm_no_history_pipeline.joblib')
```

### Predecir:

```python
# Input: DataFrame con features del cliente (SIN histórico)
# IMPORTANTE: Asegurar que el DataFrame tenga el feature engineering aplicado:
# - ratio_cuota_ingreso, ratio_monto_ingreso, ratio_dependientes_carga
# - doc_risk_score, doc_consistency_score
# - solicitud_mes, solicitud_dia_semana, solicitud_hora
proba_default = model.predict_proba(X)[:, 1]  # Probabilidad de default
prediccion = model.predict(X)  # 0=bueno, 1=default
```

## Estrategia de Uso

- ⚠️ **Aproximación de riesgo** con incertidumbre aceptada
- ⚠️ Requiere **proceso de negocio robusto** alrededor
- ⚠️ Revisión manual obligatoria en zona amarilla (score 0.4-0.7)
- ⚠️ Combinar con reglas de negocio y verificación de documentos

## Umbrales Recomendados

- **Zona Verde** (Score > 0.7): Aprobar automáticamente
- **Zona Amarilla** (0.4 < Score ≤ 0.7): Revisión manual obligatoria
- **Zona Roja** (Score ≤ 0.4): Rechazar automáticamente

**Nota**: Ajustar umbrales según análisis de ganancias/pérdidas.

## Reporte de Clasificación (Test)

```
              precision    recall  f1-score   support

           0       0.99      0.97      0.98     29133
           1       0.37      0.63      0.47       900

    accuracy                           0.96     30033
   macro avg       0.68      0.80      0.72     30033
weighted avg       0.97      0.96      0.96     30033

```
