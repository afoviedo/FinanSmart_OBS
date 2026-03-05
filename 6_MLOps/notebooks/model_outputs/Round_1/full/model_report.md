# Modelo FULL - Round 1

## Mejor Modelo: LightGBM

### Métricas

- **F1 Test**: 0.9537
- **ROC AUC**: 0.9997
- **PR AUC**: 0.9899

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       1.00      1.00      1.00     29133
           1       0.95      0.96      0.95       900

    accuracy                           1.00     30033
   macro avg       0.97      0.98      0.98     30033
weighted avg       1.00      1.00      1.00     30033

```

### Comparación de Modelos

| model              |   f1_train |   f1_test |   roc_auc |   pr_auc | best_params                                                                                                                                                         |
|:-------------------|-----------:|----------:|----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LogisticRegression |   0.788462 |  0.774901 |  0.99812  | 0.939239 | {'classifier__C': 10.0, 'classifier__penalty': 'l2'}                                                                                                                |
| RandomForest       |   0.989422 |  0.92713  |  0.998483 | 0.973342 | {'classifier__max_depth': 20, 'classifier__min_samples_leaf': 1, 'classifier__min_samples_split': 2, 'classifier__n_estimators': 200}                               |
| XGBoost            |   0.98644  |  0.951657 |  0.999702 | 0.990293 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.1, 'classifier__max_depth': 5, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8}  |
| LightGBM           |   1        |  0.953693 |  0.999736 | 0.989884 | {'classifier__learning_rate': 0.1, 'classifier__max_depth': 10, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 300, 'classifier__num_leaves': 31} |
| MLP                |   0.972164 |  0.913991 |  0.999144 | 0.975255 | {'classifier__alpha': 0.01, 'classifier__hidden_layer_sizes': (100,), 'classifier__learning_rate_init': 0.001}                                                      |