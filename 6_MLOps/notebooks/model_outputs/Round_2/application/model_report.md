# Modelo APPLICATION - Round 2

## Mejor Modelo: XGBoost

### Métricas (Test)

- **F1 Test**   : 0.3113
- **ROC AUC**   : 0.7380
- **Gini**      : 0.4760
- **KS**        : 0.3747
- **PR AUC**    : 0.2202

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.95      0.72      0.82     20255
           1       0.20      0.65      0.31      2270

    accuracy                           0.71     22525
   macro avg       0.58      0.68      0.56     22525
weighted avg       0.87      0.71      0.77     22525

```

### Comparación de Modelos

| model              |   f1_train |     f1_test |   roc_auc |     gini |       ks |   pr_auc | best_params                                                                                                                                                          |
|:-------------------|-----------:|------------:|----------:|---------:|---------:|---------:|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LogisticRegression | 0.314924   | 0.31143     |  0.72972  | 0.459439 | 0.35631  | 0.217304 | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                  |
| RandomForest       | 0.364376   | 0.318414    |  0.733277 | 0.466554 | 0.363855 | 0.214492 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                                |
| XGBoost            | 0.319492   | 0.311309    |  0.737998 | 0.475996 | 0.374678 | 0.220215 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8}  |
| LightGBM           | 0.34462    | 0.311863    |  0.734189 | 0.468379 | 0.372062 | 0.218719 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 10, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |
| MLP                | 0.00139147 | 0.000879894 |  0.725332 | 0.450664 | 0.352486 | 0.213248 | {'classifier__alpha': 0.01, 'classifier__hidden_layer_sizes': (100,), 'classifier__learning_rate_init': 0.001}                                                       |