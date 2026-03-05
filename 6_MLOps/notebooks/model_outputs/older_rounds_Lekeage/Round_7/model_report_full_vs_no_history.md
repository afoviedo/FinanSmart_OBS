# Round 7 – Comparativa FULL vs NO_HISTORY (Ensemble XGB+LGBM, sin LR)

## Resumen de métricas

- **FULL** (clientes con historial):
  - Mejor modelo: **Ensemble** | F1 Test: **0.9553**, ROC AUC: **0.9998**, PR AUC: **0.9929**
- **NO_HISTORY** (clientes nuevos):
  - Mejor modelo: **LightGBM** | F1 Test: **0.4820**, ROC AUC: **0.8099**, PR AUC: **0.3736**

## Benchmark por vista

### FULL

                    F1_Train   F1_Test                                                                                                                                 Best_Params
Model                                                                                                                                                                             
LogisticRegression  0.074353  0.067764                                                                         {'model__C': 0.1, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
XGBoost             0.974198  0.953813   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 200, 'model__subsample': 0.8}
LightGBM            0.976815  0.952903  {'model__learning_rate': 0.1, 'model__max_depth': -1, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}
Ensemble            0.999445  0.955256                                                                                                      Voting(soft): XGB+LGBM (pesos 0.5/0.5)

### NO_HISTORY

                    F1_Train   F1_Test                                                                                                                                                                                                 Best_Params
Model                                                                                                                                                                                                                                             
LogisticRegression  0.133616  0.134855                                                                                                                                         {'model__C': 1.0, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
XGBoost             0.524741  0.438624                                                                   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 500, 'model__subsample': 0.8}
LightGBM            0.573630  0.482024  {'model__bagging_fraction': 0.9, 'model__feature_fraction': 0.7, 'model__learning_rate': 0.03, 'model__max_depth': 10, 'model__min_child_samples': 5, 'model__n_estimators': 400, 'model__num_leaves': 95}
Ensemble            0.540227  0.458939                                                                                                                                                                      Voting(soft): XGB+LGBM (pesos 0.5/0.5)

## Gráficas comparativas

### ROC FULL vs NO_HISTORY

![ROC FULL vs NO_HISTORY](roc_curve_full_vs_no_history.jpg)

### Precision-Recall FULL vs NO_HISTORY

![PR FULL vs NO_HISTORY](pr_curve_full_vs_no_history.jpg)

## Mejoras vs Round 6

Round 7 implementa **Ensemble (Voting soft)** solo con XGBoost + LightGBM, **excluyendo LogisticRegression**.
- **Motivación**: En Round 6, el Ensemble con LR+XGB+LGBM no mejoró porque LR tiene performance muy baja (F1=0.1349) y arrastraba el ensemble hacia abajo.
- **Estrategia**: Ensemble solo con XGB+LGBM (pesos iguales 0.5/0.5), ambos modelos tienen performance similar (F1 ~0.44-0.48).
- **Impacto esperado**: Mejora de +2-3% en F1 Test sobre LightGBM individual (~0.46-0.49).
