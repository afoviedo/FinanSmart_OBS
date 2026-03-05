# Modelo BEHAVIOR - Round 4

## Mejor Modelo: XGBoost

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.8054 |
| Gini | 0.6108 |
| KS | 0.4640 |
| PR AUC | 0.3235 |
| F1 | 0.3471 |
| Accuracy | 0.7243 |
| Recall | 0.7371 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.96      0.72      0.83     20285
           1       0.23      0.74      0.35      2240

    accuracy                           0.72     22525
   macro avg       0.59      0.73      0.59     22525
weighted avg       0.89      0.72      0.78     22525

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |   recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.795043 | 0.590087 | 0.449704 | 0.316252 |   0.343276 |  0.345709 |   0.733984 | 0.706696 | {'classifier__C': 10.0, 'classifier__penalty': 'l2'}                                                                                                                |          3.94779 |
| RandomForest       |  0.79956  | 0.599121 | 0.453385 | 0.318648 |   0.40394  |  0.358377 |   0.762664 | 0.666518 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 2, 'classifier__n_estimators': 200}                               |        117.163   |
| XGBoost            |  0.805419 | 0.610839 | 0.463983 | 0.323483 |   0.352793 |  0.347104 |   0.724262 | 0.737054 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |         39.0805  |
| LightGBM           |  0.80521  | 0.610419 | 0.461781 | 0.324658 |   0.369242 |  0.349363 |   0.7303   | 0.728125 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         62.7488  |