# Comparación de Modelos - Round 6

## Arquitectura de 3 Scorecards

| Vista | Descripción |
|-------|-------------|
| BEHAVIOR | Historial de pagos + ventanas temporales (mora_max, tendencias, etc.) |
| APPLICATION_HIT | Solicitud + Buró real (flag_tiene_buro=1) |
| APPLICATION_NOHIT | Solo solicitud (flag_tiene_buro=0, buró=0) |

## Resultados

| view              | best_model         |   roc_auc |     gini |       ks |   pr_auc |   n_test |   default_rate |
|:------------------|:-------------------|----------:|---------:|---------:|---------:|---------:|---------------:|
| behavior          | XGBoost            |  0.837011 | 0.674023 | 0.535227 | 0.345829 |    22525 |       0.102819 |
| application_hit   | XGBoost            |  0.771571 | 0.543142 | 0.410376 | 0.270916 |    16981 |       0.102526 |
| application_nohit | LogisticRegression |  0.700045 | 0.400091 | 0.299281 | 0.242645 |     5544 |       0.103716 |

## Notas Round 6

- **Nuevas variables de ventanas temporales** en Behavior (~26 nuevas):
  - mora_max/min/prom en 3M, 6M, 12M, 24M
  - meses_atraso_may_0/30/60 en últimos 3M, 6M, 12M
  - reduccion_saldo, tendencia_mora, volatilidad_mora
- **NO-HIT**: Buró = 0 (valor real, no -9999)
- Los modelos fueron seleccionados por ROC AUC en test
