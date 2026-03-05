# Informe de entrenamiento de modelos de riesgo de crédito

## Resumen

- Mejor modelo: **LightGBM**
- F1 en test: **0.9568**
- ROC AUC: **0.9997**
- PR AUC: **0.9913**

## Benchmark de modelos

Resultados de F1 en train y test para cada modelo (ver también `models_benchmark.csv`):

                    F1_Train   F1_Test                                                                                                                                 Best_Params
Model                                                                                                                                                                             
LogisticRegression  0.074353  0.067764                                                                         {'model__C': 0.1, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
RandomForest        0.817654  0.705426                         {'model__max_depth': None, 'model__min_samples_leaf': 1, 'model__min_samples_split': 5, 'model__n_estimators': 300}
XGBoost             0.975965  0.954496   {'model__colsample_bytree': 1.0, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 400, 'model__subsample': 1.0}
LightGBM            0.976135  0.956760  {'model__learning_rate': 0.1, 'model__max_depth': 10, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}
MLP                 0.747742  0.609209                          {'model__mlp__alpha': 0.001, 'model__mlp__hidden_layer_sizes': (256, 128), 'model__mlp__learning_rate_init': 0.01}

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
