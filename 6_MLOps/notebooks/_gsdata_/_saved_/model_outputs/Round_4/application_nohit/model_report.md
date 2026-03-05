# Modelo APPLICATION_NOHIT - Round 4

## Mejor Modelo: XGBoost

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.6224 |
| Gini | 0.2448 |
| KS | 0.1958 |
| PR AUC | 0.1376 |
| F1 | 0.2247 |
| Accuracy | 0.5455 |
| Recall | 0.6514 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.93      0.53      0.68      5049
           1       0.14      0.65      0.22       568

    accuracy                           0.55      5617
   macro avg       0.53      0.59      0.45      5617
weighted avg       0.85      0.55      0.63      5617

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |   recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.615534 | 0.231069 | 0.194619 | 0.138955 |   0.227979 |  0.225837 |   0.567919 | 0.623239 | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                 |          5.0811  |
| RandomForest       |  0.614604 | 0.229208 | 0.175983 | 0.13352  |   0.394295 |  0.204251 |   0.693431 | 0.389085 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 100}                               |         76.0986  |
| XGBoost            |  0.622414 | 0.244827 | 0.195761 | 0.137605 |   0.249645 |  0.224719 |   0.545487 | 0.651408 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |          4.79929 |
| LightGBM           |  0.610415 | 0.220831 | 0.17631  | 0.135799 |   0.330986 |  0.21831  |   0.604771 | 0.545775 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         62.4941  |