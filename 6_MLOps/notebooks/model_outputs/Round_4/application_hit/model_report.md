# Modelo APPLICATION_HIT - Round 4

## Mejor Modelo: XGBoost

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.7415 |
| Gini | 0.4829 |
| KS | 0.3627 |
| PR AUC | 0.2669 |
| F1 | 0.2874 |
| Accuracy | 0.6374 |
| Recall | 0.7336 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.96      0.63      0.76     15288
           1       0.18      0.73      0.29      1693

    accuracy                           0.64     16981
   macro avg       0.57      0.68      0.52     16981
weighted avg       0.88      0.64      0.71     16981

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |   recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.736311 | 0.472621 | 0.357727 | 0.255745 |   0.29301  |  0.292283 |   0.664625 | 0.694625 | {'classifier__C': 1.0, 'classifier__penalty': 'l2'}                                                                                                                 |          4.81087 |
| RandomForest       |  0.737674 | 0.475348 | 0.353845 | 0.261207 |   0.335406 |  0.291093 |   0.678464 | 0.662138 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 1, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                               |        115.001   |
| XGBoost            |  0.741472 | 0.482945 | 0.362712 | 0.266886 |   0.293422 |  0.287433 |   0.637359 | 0.733609 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |          5.1111  |
| LightGBM           |  0.738062 | 0.476124 | 0.359024 | 0.266276 |   0.316144 |  0.2905   |   0.658265 | 0.701713 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         64.2654  |