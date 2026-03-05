# Comparación APPLICATION vs BEHAVIOR - Round 3

## Resumen

### APPLICATION

- **Mejor modelo**: XGBoost
- **ROC AUC**: 0.7152

### BEHAVIOR

- **Mejor modelo**: XGBoost
- **ROC AUC**: 0.7442

### Diferencia

- **Ventaja de APPLICATION**: -0.0290 puntos de AUC

## Notas sobre Round 3

En esta ronda se aplicó una separación estricta de variables:

- **APPLICATION**: Solo usa variables de solicitud (`app_*`), socioeconómicas y de buró disponibles en originación.
- **BEHAVIOR**: Usa todas las variables, incluyendo historial de pagos y morosidad.

Esto elimina el leakage que existía en rondas anteriores donde Application usaba variables de comportamiento histórico.
