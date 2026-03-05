# Modelo NO_HISTORY - Round 1

## Mejor Modelo: MLP

### Métricas

- **F1 Test**: 0.2465
- **ROC AUC**: 0.8104
- **PR AUC**: 0.3399

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.97      1.00      0.99     29133
           1       0.58      0.16      0.25       900

    accuracy                           0.97     30033
   macro avg       0.78      0.58      0.62     30033
weighted avg       0.96      0.97      0.96     30033

```

### Comparación de Modelos

| model              |   f1_train |   f1_test |   roc_auc |   pr_auc | best_params                                                                                                                                                          |
|:-------------------|-----------:|----------:|----------:|---------:|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LogisticRegression |   0.256654 |  0.251769 |  0.805809 | 0.247844 | {'classifier__C': 10.0, 'classifier__penalty': 'l2'}                                                                                                                 |
| RandomForest       |   0.529717 |  0.464664 |  0.808812 | 0.340618 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 1, 'classifier__min_samples_split': 2, 'classifier__n_estimators': 200}                                |
| XGBoost            |   0.330752 |  0.311075 |  0.797652 | 0.309138 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8}  |
| LightGBM           |   0.459141 |  0.37751  |  0.788863 | 0.323295 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 10, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |
| MLP                |   0.386925 |  0.246503 |  0.810406 | 0.339935 | {'classifier__alpha': 0.01, 'classifier__hidden_layer_sizes': (100, 50), 'classifier__learning_rate_init': 0.001}                                                    |