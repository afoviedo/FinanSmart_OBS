# Modelo APPLICATION - Round 3

## Mejor Modelo: XGBoost

### Métricas (Test)

- **F1 Test**   : 0.3062
- **ROC AUC**   : 0.7152
- **Gini**      : 0.4304
- **KS**        : 0.3478
- **PR AUC**    : 0.2119

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.94      0.73      0.83     20255
           1       0.20      0.61      0.31      2270

    accuracy                           0.72     22525
   macro avg       0.57      0.67      0.57     22525
weighted avg       0.87      0.72      0.77     22525

```

### Comparación de Modelos

| model              |   f1_train |   f1_test |   roc_auc |     gini |       ks |   pr_auc | best_params                                                                                                                                                         |
|:-------------------|-----------:|----------:|----------:|---------:|---------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LogisticRegression |   0.302477 |  0.299364 |  0.70734  | 0.41468  | 0.332677 | 0.204111 | {'classifier__C': 10.0, 'classifier__penalty': 'l2'}                                                                                                                |
| RandomForest       |   0.790624 |  0.231123 |  0.690258 | 0.380516 | 0.316933 | 0.196947 | {'classifier__max_depth': 20, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 2, 'classifier__n_estimators': 200}                               |
| XGBoost            |   0.313599 |  0.306213 |  0.715196 | 0.430392 | 0.347815 | 0.211932 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |
| LightGBM           |   0.32913  |  0.305874 |  0.713807 | 0.427614 | 0.343752 | 0.210127 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |
| MLP                |   0        |  0        |  0.700876 | 0.401751 | 0.320403 | 0.197483 | {'classifier__alpha': 0.001, 'classifier__hidden_layer_sizes': (100, 50), 'classifier__learning_rate_init': 0.001}                                                  |