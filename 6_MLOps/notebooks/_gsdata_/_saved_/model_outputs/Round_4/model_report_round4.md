# Comparación de Modelos - Round 4

## Arquitectura de 3 Scorecards

| Vista | Descripción |
|-------|-------------|
| BEHAVIOR | Historial de pagos completo |
| APPLICATION_HIT | Solicitud + Buró (flag_tiene_buro=1) |
| APPLICATION_NOHIT | Solo solicitud (flag_tiene_buro=0, sin buró) |

## Resultados

| view              | best_model   |   roc_auc |     gini |       ks |   pr_auc |   n_test |   default_rate |
|:------------------|:-------------|----------:|---------:|---------:|---------:|---------:|---------------:|
| behavior          | XGBoost      |  0.597148 | 0.194297 | 0.141249 | 0.142341 |    22525 |       0.100777 |
| application_hit   | XGBoost      |  0.623491 | 0.246983 | 0.17775  | 0.147312 |    16908 |       0.100662 |
| application_nohit | XGBoost      |  0.622414 | 0.244827 | 0.195761 | 0.137605 |     5617 |       0.101122 |

## Notas

- Los modelos fueron seleccionados por ROC AUC en test
- MLP fue eliminado en Round 4
- APPLICATION_NOHIT no usa variables de buró (tienen valor centinela -9999)
