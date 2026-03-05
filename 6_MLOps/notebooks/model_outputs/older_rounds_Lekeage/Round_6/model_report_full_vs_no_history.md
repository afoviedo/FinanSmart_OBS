# Round 6 – Comparativa FULL vs NO_HISTORY (con Ensemble)

## Resumen de métricas

- **FULL** (clientes con historial):
  - Mejor modelo: **Ensemble** | F1 Test: **0.9558**, ROC AUC: **0.9984**, PR AUC: **0.9734**
- **NO_HISTORY** (clientes nuevos):
  - Mejor modelo: **LightGBM** | F1 Test: **0.4832**, ROC AUC: **0.8053**, PR AUC: **0.3750**

## Benchmark por vista

### FULL

                    F1_Train   F1_Test                                                                                                                                 Best_Params
Model                                                                                                                                                                             
LogisticRegression  0.074353  0.067764                                                                         {'model__C': 0.1, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
XGBoost             0.974198  0.953813   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 200, 'model__subsample': 0.8}
LightGBM            0.976398  0.954719  {'model__learning_rate': 0.1, 'model__max_depth': -1, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}
Ensemble            0.999722  0.955771                                                                                                                   Voting(soft): LR+XGB+LGBM

### NO_HISTORY

                    F1_Train   F1_Test                                                                                                                                                                                                  Best_Params
Model                                                                                                                                                                                                                                              
LogisticRegression  0.133616  0.134855                                                                                                                                          {'model__C': 1.0, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
XGBoost             0.524741  0.438624                                                                    {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 500, 'model__subsample': 0.8}
LightGBM            0.574975  0.483216  {'model__bagging_fraction': 0.9, 'model__feature_fraction': 0.7, 'model__learning_rate': 0.03, 'model__max_depth': 10, 'model__min_child_samples': 10, 'model__n_estimators': 400, 'model__num_leaves': 95}
Ensemble            0.481575  0.437989                                                                                                                                                                                    Voting(soft): LR+XGB+LGBM

## Gráficas comparativas

### ROC FULL vs NO_HISTORY

![ROC FULL vs NO_HISTORY](roc_curve_full_vs_no_history.jpg)

### Precision-Recall FULL vs NO_HISTORY

![PR FULL vs NO_HISTORY](pr_curve_full_vs_no_history.jpg)

## Mejoras vs Round 5

Round 6 incluye **Ensemble (Voting soft)** con LogisticRegression + XGBoost + LightGBM.
El ensemble combina las predicciones de los 3 modelos base para mejorar generalización y reducir varianza.
