# Informe de entrenamiento de modelos de riesgo de crédito

## Resumen

- Mejor modelo: **LogisticRegression**
- F1 en test: **0.0678**
- ROC AUC: **0.7149**
- PR AUC: **0.0598**

## Benchmark de modelos

Resultados de F1 en train y test para cada modelo (ver también `models_benchmark.csv`):

                    F1_Train   F1_Test                                                                                                                                  Best_Params
Model                                                                                                                                                                              
LogisticRegression  0.074353  0.067764                                                                          {'model__C': 0.1, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
RandomForest        0.587843  0.000000                          {'model__max_depth': None, 'model__min_samples_leaf': 1, 'model__min_samples_split': 2, 'model__n_estimators': 100}
XGBoost             0.587843  0.000000   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.05, 'model__max_depth': 3, 'model__n_estimators': 200, 'model__subsample': 0.8}
LightGBM            0.095736  0.058190  {'model__learning_rate': 0.05, 'model__max_depth': -1, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}

## Gráficas generadas

### F1 Train vs Test por modelo

![Benchmark F1](benchmark_f1_train_test.jpg)

### Curva ROC del mejor modelo

![ROC curve](roc_curve_best_model.jpg)

### Curva Precision-Recall del mejor modelo

![PR curve](pr_curve_best_model.jpg)

## Importancia de variables (Permutation Importance)

Top 20 variables más influyentes según permutation importance sobre un subconjunto de test.

![Feature importance](feature_importance_permutation.jpg)

Ver también el detalle completo en `feature_importance_permutation.csv`.
