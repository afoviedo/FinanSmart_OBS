# Round 8 – Comparativa FULL vs NO_HISTORY (Feature Enrichment)

## Resumen de métricas

- **FULL** (clientes con historial):
  - Mejor modelo: **Ensemble** | F1 Test: **0.9537**, ROC AUC: **0.9996**, PR AUC: **0.9904**
- **NO_HISTORY** (clientes nuevos):
  - Mejor modelo: **LightGBM** | F1 Test: **0.4759**, ROC AUC: **0.8033**, PR AUC: **0.3390**

## Benchmark por vista

### FULL

          F1_Train   F1_Test                                                                                                                                 Best_Params
Model                                                                                                                                                                   
XGBoost   0.956887  0.945728   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 200, 'model__subsample': 0.8}
LightGBM  0.961893  0.949917  {'model__learning_rate': 0.1, 'model__max_depth': 10, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}
Ensemble  0.967990  0.953693                                                                                                 Voting(soft): XGB+LGBM + Feature Enrichment

### NO_HISTORY

          F1_Train   F1_Test                                                                                                                                                                                                Best_Params
Model                                                                                                                                                                                                                                  
XGBoost   0.474990  0.449898                                                                 {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.05, 'model__max_depth': 5, 'model__n_estimators': 300, 'model__subsample': 0.8}
LightGBM  0.523690  0.475875  {'model__bagging_fraction': 0.8, 'model__feature_fraction': 0.8, 'model__learning_rate': 0.03, 'model__max_depth': 8, 'model__min_child_samples': 5, 'model__n_estimators': 400, 'model__num_leaves': 63}
Ensemble  0.510041  0.462500                                                                                                                                                                Voting(soft): XGB+LGBM + Feature Enrichment

## Gráficas comparativas

### ROC FULL vs NO_HISTORY

![ROC FULL vs NO_HISTORY](roc_curve_full_vs_no_history.jpg)

### Precision-Recall FULL vs NO_HISTORY

![PR FULL vs NO_HISTORY](pr_curve_full_vs_no_history.jpg)

## Feature Enrichment aplicado en Round 8

Round 8 implementa **Feature Enrichment** con:
- **Target Encoding con K-fold** (5 folds) para variables categóricas clave: `nivel_educativo`, `tipo_empleo`, `situacion_vivienda`, `calificacion_region`
- **Binning Supervisado** (5 bins, strategy='quantile') para variables numéricas clave: `ingreso_anual`, `ratio_cuota_ingreso`, `antiguedad_laboral`, `dependientes`
- **Solo modelos XGBoost y LightGBM** (sin LogisticRegression)
- **Ensemble XGB+LGBM** (Voting soft, pesos 0.5/0.5)

## Mejoras esperadas vs Round 7

- **Target Encoding**: Incremento esperado de +0.01 a +0.02 en ROC AUC
- **Binning Supervisado**: Incremento esperado de +0.01 a +0.02 en AP
- **Impacto acumulado esperado**: AP ~0.40-0.42 (+7-12% vs Round 7), ROC AUC ~0.83-0.84 (+2.5-3.7% vs Round 7)
