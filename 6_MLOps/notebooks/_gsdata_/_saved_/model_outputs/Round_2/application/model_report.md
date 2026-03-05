# Modelo APPLICATION - Round 2

## Mejor Modelo: MLP

### Métricas (Test)

- **F1 Test**   : 0.0009
- **ROC AUC**   : 0.7253
- **Gini**      : 0.4507
- **KS**        : 0.3525
- **PR AUC**    : 0.2132

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.90      1.00      0.95     20255
           1       0.33      0.00      0.00      2270

    accuracy                           0.90     22525
   macro avg       0.62      0.50      0.47     22525
weighted avg       0.84      0.90      0.85     22525

```

### Comparación de Modelos

| model              |     f1_test |   roc_auc |     gini |       ks |   pr_auc | best_params                                                                                                                                                          |
|:-------------------|------------:|----------:|---------:|---------:|---------:|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LogisticRegression | 0.31143     |  0.72972  | 0.459439 | 0.35631  | 0.217304 | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                  |
| RandomForest       | 0.318414    |  0.733277 | 0.466554 | 0.363855 | 0.214492 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                                |
| XGBoost            | 0.311309    |  0.737998 | 0.475996 | 0.374678 | 0.220215 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8}  |
| LightGBM           | 0.311863    |  0.734179 | 0.468359 | 0.372062 | 0.218716 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 10, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |
| MLP                | 0.000879894 |  0.725332 | 0.450664 | 0.352486 | 0.213248 | {'classifier__alpha': 0.01, 'classifier__hidden_layer_sizes': (100,), 'classifier__learning_rate_init': 0.001}                                                       |