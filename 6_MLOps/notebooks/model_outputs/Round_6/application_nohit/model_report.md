# Modelo APPLICATION_NOHIT - Round 6

## Mejor Modelo: LogisticRegression

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.7000 |
| Gini | 0.4001 |
| KS | 0.2993 |
| PR AUC | 0.2426 |
| F1 | 0.2738 |
| Accuracy | 0.6690 |
| Recall | 0.6017 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.94      0.68      0.79      4969
           1       0.18      0.60      0.27       575

    accuracy                           0.67      5544
   macro avg       0.56      0.64      0.53      5544
weighted avg       0.86      0.67      0.73      5544

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |   recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.700045 | 0.400091 | 0.299281 | 0.242645 |   0.26941  |  0.273843 |   0.669012 | 0.601739 | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                 |          4.57219 |
| RandomForest       |  0.688757 | 0.377513 | 0.287306 | 0.238202 |   0.407052 |  0.281333 |   0.75487  | 0.462609 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                               |         77.3624  |
| XGBoost            |  0.692917 | 0.385833 | 0.278832 | 0.23402  |   0.29072  |  0.269334 |   0.657468 | 0.608696 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |          4.75767 |
| LightGBM           |  0.681427 | 0.362854 | 0.260432 | 0.229484 |   0.358773 |  0.267789 |   0.686328 | 0.553043 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         62.5999  |