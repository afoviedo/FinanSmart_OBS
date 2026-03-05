# Modelo Final de Producción - FULL (Clientes con Historial)

## Resumen de Métricas

- **Modelo**: Ensemble (XGBoost + LightGBM)
- **F1 Train**: **0.9994**
- **F1 Test**: **0.9553**
- **ROC AUC**: **0.9998**
- **PR AUC**: **0.9929**

## Uso del Modelo

### Cargar modelo:

```python
import joblib
model = joblib.load('ensemble_full_pipeline.joblib')
```

### Predecir:

```python
# Input: DataFrame con features del cliente (incluye histórico)
proba_default = model.predict_proba(X)[:, 1]  # Probabilidad de default
prediccion = model.predict(X)  # 0=bueno, 1=default
```

## Estrategia de Uso

- ✅ **Decisión automatizada** con alta confianza
- ✅ Revisión manual solo en casos especiales (<5%)
- ✅ Proceso eficiente y rápido

## Reporte de Clasificación (Test)

```
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     29133
           1       0.93      0.98      0.96       900

    accuracy                           1.00     30033
   macro avg       0.96      0.99      0.98     30033
weighted avg       1.00      1.00      1.00     30033

```
