# Informe de modelos (full) – Round 5

## Resumen

- Mejor modelo: **LightGBM**
- F1 en test: **0.9568**
- ROC AUC: **0.9997**
- PR AUC: **0.9913**

## Benchmark de modelos

                    F1_Train   F1_Test                                                                                                                                 Best_Params
Model                                                                                                                                                                             
LogisticRegression  0.074353  0.067764                                                                         {'model__C': 0.1, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
XGBoost             0.974198  0.953813   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 200, 'model__subsample': 0.8}
LightGBM            0.976135  0.956760  {'model__learning_rate': 0.1, 'model__max_depth': 10, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}

## Gráficas generadas

- `benchmark_f1_train_test_full.jpg`
- `roc_curve_best_model_full.jpg`
- `pr_curve_best_model_full.jpg`
- `roc_curve_all_models_full.jpg`
- `pr_curve_all_models_full.jpg`
- `feature_importance_permutation_full.jpg`

## Reporte clasificación (test)

```
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     29133
           1       0.94      0.97      0.96       900

    accuracy                           1.00     30033
   macro avg       0.97      0.98      0.98     30033
weighted avg       1.00      1.00      1.00     30033

```
