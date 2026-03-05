# Informe de modelos (historicos)

## Resumen

- Mejor modelo: **LogisticRegression**
- F1 en test: **0.0678**
- ROC AUC: **0.7149**
- PR AUC: **0.0598**

## Benchmark de modelos

                    F1_Train   F1_Test                                                                                                                                  Best_Params
Model                                                                                                                                                                              
LogisticRegression  0.074353  0.067764                                                                          {'model__C': 0.1, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
XGBoost             0.587843  0.000000   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.05, 'model__max_depth': 3, 'model__n_estimators': 200, 'model__subsample': 0.8}
LightGBM            0.095736  0.058190  {'model__learning_rate': 0.05, 'model__max_depth': -1, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}

## Gráficas generadas

### F1 Train vs Test

![Benchmark F1](benchmark_f1_train_test_historicos.jpg)

### ROC del mejor modelo

![ROC best](roc_curve_best_model_historicos.jpg)

### Precision-Recall del mejor modelo

![PR best](pr_curve_best_model_historicos.jpg)

### ROC comparativo

![ROC all](roc_curve_all_models_historicos.jpg)

### Precision-Recall comparativo

![PR all](pr_curve_all_models_historicos.jpg)

### Importancia de variables (permutation importance)

![Feature importance](feature_importance_permutation_historicos.jpg)

Ver también los CSV `models_benchmark_historicos.csv` y `feature_importance_permutation_historicos.csv`.
