# Informe de modelos (no_history) – Round 8 (Feature Enrichment)

## Resumen

- Mejor modelo: **LightGBM**
- F1 en test: **0.4759**
- ROC AUC: **0.8033**
- PR AUC: **0.3390**

## Feature Enrichment Aplicado

- **Target Encoding (K-fold)**: ['nivel_educativo', 'tipo_empleo', 'situacion_vivienda']
- **Binning Supervisado**: ['ingreso_anual', 'ratio_cuota_ingreso', 'antiguedad_laboral', 'dependientes']

## Benchmark de modelos

          F1_Train   F1_Test                                                                                                                                                                                                Best_Params
Model                                                                                                                                                                                                                                  
XGBoost   0.474990  0.449898                                                                 {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.05, 'model__max_depth': 5, 'model__n_estimators': 300, 'model__subsample': 0.8}
LightGBM  0.523690  0.475875  {'model__bagging_fraction': 0.8, 'model__feature_fraction': 0.8, 'model__learning_rate': 0.03, 'model__max_depth': 8, 'model__min_child_samples': 5, 'model__n_estimators': 400, 'model__num_leaves': 63}
Ensemble  0.510041  0.462500                                                                                                                                                                Voting(soft): XGB+LGBM + Feature Enrichment

## Gráficas generadas

- `benchmark_f1_train_test_no_history.jpg`
- `roc_curve_best_model_no_history.jpg`
- `pr_curve_best_model_no_history.jpg`
- `roc_curve_all_models_no_history.jpg` (incluye Ensemble XGB+LGBM)
- `pr_curve_all_models_no_history.jpg` (incluye Ensemble XGB+LGBM)
- `feature_importance_permutation_no_history.jpg`

## Reporte clasificación (test)

```
              precision    recall  f1-score   support

           0       0.99      0.98      0.98     29133
           1       0.41      0.56      0.48       900

    accuracy                           0.96     30033
   macro avg       0.70      0.77      0.73     30033
weighted avg       0.97      0.96      0.97     30033

```
