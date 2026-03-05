# Informe de modelos (full) – Round 8 (Feature Enrichment)

## Resumen

- Mejor modelo: **Ensemble**
- F1 en test: **0.9537**
- ROC AUC: **0.9996**
- PR AUC: **0.9904**

## Feature Enrichment Aplicado

- **Target Encoding (K-fold)**: []
- **Binning Supervisado**: []

## Benchmark de modelos

          F1_Train   F1_Test                                                                                                                                 Best_Params
Model                                                                                                                                                                   
XGBoost   0.956887  0.945728   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 200, 'model__subsample': 0.8}
LightGBM  0.961893  0.949917  {'model__learning_rate': 0.1, 'model__max_depth': 10, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}
Ensemble  0.967990  0.953693                                                                                                 Voting(soft): XGB+LGBM + Feature Enrichment

## Gráficas generadas

- `benchmark_f1_train_test_full.jpg`
- `roc_curve_best_model_full.jpg`
- `pr_curve_best_model_full.jpg`
- `roc_curve_all_models_full.jpg` (incluye Ensemble XGB+LGBM)
- `pr_curve_all_models_full.jpg` (incluye Ensemble XGB+LGBM)
- `feature_importance_permutation_full.jpg`

## Reporte clasificación (test)

```
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     29133
           1       0.95      0.96      0.95       900

    accuracy                           1.00     30033
   macro avg       0.97      0.98      0.98     30033
weighted avg       1.00      1.00      1.00     30033

```
