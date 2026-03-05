# Comparación de Modelos - Round 4

## Arquitectura de 3 Scorecards

| Vista | Descripción |
|-------|-------------|
| BEHAVIOR | Historial de pagos completo |
| APPLICATION_HIT | Solicitud + Buró (flag_tiene_buro=1) |
| APPLICATION_NOHIT | Solo solicitud (flag_tiene_buro=0, sin buró) |

## Resultados

| view              | best_model         |   roc_auc |     gini |       ks |   pr_auc |   n_test |   default_rate |
|:------------------|:-------------------|----------:|---------:|---------:|---------:|---------:|---------------:|
| behavior          | XGBoost            |  0.805419 | 0.610839 | 0.463983 | 0.323483 |    22525 |      0.0994451 |
| application_hit   | XGBoost            |  0.741472 | 0.482945 | 0.362712 | 0.266886 |    16981 |      0.0996997 |
| application_nohit | LogisticRegression |  0.685761 | 0.371522 | 0.276177 | 0.228476 |     5544 |      0.0986652 |

## Notas

- Los modelos fueron seleccionados por ROC AUC en test
- MLP fue eliminado en Round 4
- APPLICATION_NOHIT no usa variables de buró (tienen valor centinela -9999)
