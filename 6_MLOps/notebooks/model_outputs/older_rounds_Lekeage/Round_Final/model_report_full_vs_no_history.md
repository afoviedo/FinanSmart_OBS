# Round Final – Comparativa FULL vs NO_HISTORY

## Resumen de Métricas Finales

### FULL (Clientes con Historial)

- **Modelo**: Ensemble (XGBoost + LightGBM)
- **F1 Test**: **0.9553**
- **ROC AUC**: **0.9998**
- **PR AUC**: **0.9929**
- **Estrategia**: ✅ Decisión automatizada con alta confianza

### NO_HISTORY (Clientes Nuevos)

- **Modelo**: LightGBM Individual
- **F1 Test**: **0.4675**
- **ROC AUC**: **0.8131**
- **PR AUC**: **0.3843**
- **Estrategia**: ⚠️ Aproximación de riesgo con proceso de negocio

## Gráficas Comparativas

### Curvas ROC FULL vs NO_HISTORY

![ROC FULL vs NO_HISTORY](roc_curve_full_vs_no_history.jpg)

### Curvas Precision-Recall FULL vs NO_HISTORY

![PR FULL vs NO_HISTORY](pr_curve_full_vs_no_history.jpg)

## Checkpoints para Bots/Agentes

### Modelo FULL

- **Archivo**: `full/ensemble_full_pipeline.joblib`
- **Ruta completa**: `/home/william/Documents/TFM OBS SCHOOL/FinanSmart-AI/6_MLOps/notebooks/model_outputs/Round_Final/full/ensemble_full_pipeline.joblib`
- **Uso**: Clientes con historial crediticio
- **Estrategia**: Decisión automatizada

### Modelo NO_HISTORY

- **Archivo**: `no_history/lightgbm_no_history_pipeline.joblib`
- **Ruta completa**: `/home/william/Documents/TFM OBS SCHOOL/FinanSmart-AI/6_MLOps/notebooks/model_outputs/Round_Final/no_history/lightgbm_no_history_pipeline.joblib`
- **Uso**: Clientes nuevos (sin historial)
- **Estrategia**: Aproximación de riesgo + proceso de negocio

## Ejemplo de Uso para Bots/Agentes

```python
import joblib
import pandas as pd

# Cargar modelo según tipo de cliente
tiene_historial = True  # o False
if tiene_historial:
    model = joblib.load('full/ensemble_full_pipeline.joblib')
else:
    model = joblib.load('no_history/lightgbm_no_history_pipeline.joblib')
    # Asegurar que X tiene feature engineering aplicado

# Predecir
X_cliente = pd.DataFrame({...})  # Features del cliente
proba_default = model.predict_proba(X_cliente)[:, 1]
prediccion = model.predict(X_cliente)
```

## Notas Importantes

1. Los modelos están listos para producción
2. Los pipelines incluyen preprocesamiento completo
3. Para NO_HISTORY, asegurar que el feature engineering esté aplicado
4. Ajustar umbrales según análisis de ganancias/pérdidas
5. Monitorear continuamente en producción
