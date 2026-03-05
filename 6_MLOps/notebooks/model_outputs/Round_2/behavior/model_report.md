# Modelo BEHAVIOR - Round 2

## Mejor Modelo: XGBoost

### Métricas (Test)

- **F1 Test**   : 0.3107
- **ROC AUC**   : 0.7442
- **Gini**      : 0.4884
- **KS**        : 0.3847
- **PR AUC**    : 0.2221

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.95      0.69      0.80     20255
           1       0.20      0.69      0.31      2270

    accuracy                           0.69     22525
   macro avg       0.58      0.69      0.56     22525
weighted avg       0.88      0.69      0.75     22525

```

### Comparación de Modelos

| model              |   f1_train |    f1_test |   roc_auc |     gini |       ks |   pr_auc | best_params                                                                                                                                                         |
|:-------------------|-----------:|-----------:|----------:|---------:|---------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LogisticRegression | 0.314822   | 0.315685   |  0.737572 | 0.475144 | 0.370954 | 0.221693 | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                 |
| RandomForest       | 0.371527   | 0.320029   |  0.738112 | 0.476224 | 0.374853 | 0.213214 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                               |
| XGBoost            | 0.314914   | 0.310722   |  0.74421  | 0.48842  | 0.384655 | 0.222143 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |
| LightGBM           | 0.336988   | 0.314091   |  0.741006 | 0.482011 | 0.379472 | 0.219537 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |
| MLP                | 0.00524449 | 0.00175285 |  0.736284 | 0.472568 | 0.370311 | 0.21148  | {'classifier__alpha': 0.001, 'classifier__hidden_layer_sizes': (100,), 'classifier__learning_rate_init': 0.001}                                                     |