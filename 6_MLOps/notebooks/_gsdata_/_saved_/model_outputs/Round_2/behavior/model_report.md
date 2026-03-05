# Modelo BEHAVIOR - Round 2

## Mejor Modelo: MLP

### Métricas (Test)

- **F1 Test**   : 0.0018
- **ROC AUC**   : 0.7363
- **Gini**      : 0.4726
- **KS**        : 0.3703
- **PR AUC**    : 0.2115

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.90      1.00      0.95     20255
           1       0.17      0.00      0.00      2270

    accuracy                           0.90     22525
   macro avg       0.53      0.50      0.47     22525
weighted avg       0.83      0.90      0.85     22525

```

### Comparación de Modelos

| model              |    f1_test |   roc_auc |     gini |       ks |   pr_auc | best_params                                                                                                                                                         |
|:-------------------|-----------:|----------:|---------:|---------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LogisticRegression | 0.315685   |  0.737572 | 0.475144 | 0.370954 | 0.221693 | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                 |
| RandomForest       | 0.320029   |  0.738112 | 0.476224 | 0.374853 | 0.213214 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                               |
| XGBoost            | 0.310722   |  0.74421  | 0.48842  | 0.384655 | 0.222143 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |
| LightGBM           | 0.314091   |  0.741006 | 0.482012 | 0.379472 | 0.219538 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |
| MLP                | 0.00175285 |  0.736284 | 0.472568 | 0.370311 | 0.21148  | {'classifier__alpha': 0.001, 'classifier__hidden_layer_sizes': (100,), 'classifier__learning_rate_init': 0.001}                                                     |