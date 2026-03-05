# Modelo APPLICATION_HIT - Round 6

## Mejor Modelo: XGBoost

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.7716 |
| Gini | 0.5431 |
| KS | 0.4104 |
| PR AUC | 0.2709 |
| F1 | 0.3089 |
| Accuracy | 0.6425 |
| Recall | 0.7794 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.96      0.63      0.76     15240
           1       0.19      0.78      0.31      1741

    accuracy                           0.64     16981
   macro avg       0.58      0.70      0.53     16981
weighted avg       0.88      0.64      0.71     16981

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |    recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|----------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.764053 | 0.528107 | 0.408911 | 0.264658 |   0.305546 | 0.317151  |   0.673635 | 0.73923   | {'classifier__C': 1.0, 'classifier__penalty': 'l2'}                                                                                                                 |          4.45446 |
| RandomForest       |  0.760315 | 0.52063  | 0.403515 | 0.256922 |   1        | 0.0931174 |   0.89447  | 0.0528432 | {'classifier__max_depth': None, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                             |        127.419   |
| XGBoost            |  0.771571 | 0.543142 | 0.410376 | 0.270916 |   0.305195 | 0.308936  |   0.642483 | 0.779437  | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |          5.11149 |
| LightGBM           |  0.768266 | 0.536533 | 0.406392 | 0.271273 |   0.325306 | 0.310691  |   0.656381 | 0.755313  | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         63.802   |