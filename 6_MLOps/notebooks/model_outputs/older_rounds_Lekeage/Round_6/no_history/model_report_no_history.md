# Informe de modelos (no_history) – Round 6 (con Ensemble)

## Resumen

- Mejor modelo: **LightGBM**
- F1 en test: **0.4832**
- ROC AUC: **0.8053**
- PR AUC: **0.3750**

## Benchmark de modelos (incluyendo Ensemble)

                    F1_Train   F1_Test                                                                                                                                                                                                  Best_Params
Model                                                                                                                                                                                                                                              
LogisticRegression  0.133616  0.134855                                                                                                                                          {'model__C': 1.0, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
XGBoost             0.524741  0.438624                                                                    {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 500, 'model__subsample': 0.8}
LightGBM            0.574975  0.483216  {'model__bagging_fraction': 0.9, 'model__feature_fraction': 0.7, 'model__learning_rate': 0.03, 'model__max_depth': 10, 'model__min_child_samples': 10, 'model__n_estimators': 400, 'model__num_leaves': 95}
Ensemble            0.481575  0.437989                                                                                                                                                                                    Voting(soft): LR+XGB+LGBM

## Gráficas generadas

- `benchmark_f1_train_test_no_history.jpg`
- `roc_curve_best_model_no_history.jpg`
- `pr_curve_best_model_no_history.jpg`
- `roc_curve_all_models_no_history.jpg` (incluye Ensemble)
- `pr_curve_all_models_no_history.jpg` (incluye Ensemble)
- `feature_importance_permutation_no_history.jpg`

## Reporte clasificación (test)

```
              precision    recall  f1-score   support

           0       0.99      0.97      0.98     29133
           1       0.40      0.61      0.48       900

    accuracy                           0.96     30033
   macro avg       0.69      0.79      0.73     30033
weighted avg       0.97      0.96      0.96     30033

```
