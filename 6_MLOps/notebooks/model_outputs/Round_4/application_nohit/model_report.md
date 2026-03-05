# Modelo APPLICATION_NOHIT - Round 4

## Mejor Modelo: LogisticRegression

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.6858 |
| Gini | 0.3715 |
| KS | 0.2762 |
| PR AUC | 0.2285 |
| F1 | 0.2638 |
| Accuracy | 0.7000 |
| Recall | 0.5448 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.94      0.72      0.81      4997
           1       0.17      0.54      0.26       547

    accuracy                           0.70      5544
   macro avg       0.55      0.63      0.54      5544
weighted avg       0.86      0.70      0.76      5544

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |   recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.685761 | 0.371522 | 0.276177 | 0.228476 |   0.273691 |  0.263834 |   0.700036 | 0.54479  | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                 |          3.84401 |
| RandomForest       |  0.667695 | 0.335389 | 0.237844 | 0.217991 |   0.429051 |  0.271077 |   0.797258 | 0.382084 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 1, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                               |         78.1846  |
| XGBoost            |  0.675114 | 0.350228 | 0.249634 | 0.228956 |   0.302011 |  0.254928 |   0.693182 | 0.531993 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |          4.79764 |
| LightGBM           |  0.659437 | 0.318875 | 0.2268   | 0.212959 |   0.378641 |  0.240347 |   0.716089 | 0.45521  | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         62.9202  |