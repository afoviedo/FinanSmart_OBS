# Modelo BEHAVIOR - Round 4

## Mejor Modelo: XGBoost

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.5971 |
| Gini | 0.1943 |
| KS | 0.1412 |
| PR AUC | 0.1423 |
| F1 | 0.2094 |
| Accuracy | 0.5727 |
| Recall | 0.5617 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.92      0.57      0.71     20255
           1       0.13      0.56      0.21      2270

    accuracy                           0.57     22525
   macro avg       0.52      0.57      0.46     22525
weighted avg       0.84      0.57      0.66     22525

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |   recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.5906   | 0.181201 | 0.133775 | 0.141224 |   0.20322  |  0.206813 |   0.59374  | 0.525551 | {'classifier__C': 10.0, 'classifier__penalty': 'l2'}                                                                                                                |          3.94682 |
| RandomForest       |  0.589436 | 0.178872 | 0.130851 | 0.138908 |   0.316529 |  0.20382  |   0.696515 | 0.385463 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 1, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                               |        128.805   |
| XGBoost            |  0.597148 | 0.194297 | 0.141249 | 0.142341 |   0.218841 |  0.209446 |   0.572697 | 0.561674 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |         62.3232  |
| LightGBM           |  0.586058 | 0.172117 | 0.129116 | 0.135816 |   0.259763 |  0.204523 |   0.608036 | 0.5      | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         62.1182  |