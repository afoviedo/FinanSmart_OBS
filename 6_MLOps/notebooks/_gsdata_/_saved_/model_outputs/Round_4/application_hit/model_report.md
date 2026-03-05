# Modelo APPLICATION_HIT - Round 4

## Mejor Modelo: XGBoost

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.6235 |
| Gini | 0.2470 |
| KS | 0.1778 |
| PR AUC | 0.1473 |
| F1 | 0.2158 |
| Accuracy | 0.5271 |
| Recall | 0.6463 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.93      0.51      0.66     15206
           1       0.13      0.65      0.22      1702

    accuracy                           0.53     16908
   macro avg       0.53      0.58      0.44     16908
weighted avg       0.85      0.53      0.62     16908

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |   recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.61913  | 0.23826  | 0.175996 | 0.149111 |   0.224606 |  0.21868  |   0.565117 | 0.604583 | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                 |          3.87333 |
| RandomForest       |  0.616793 | 0.233586 | 0.172649 | 0.139154 |   0.315966 |  0.219291 |   0.628992 | 0.517626 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 1, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                               |        118.24    |
| XGBoost            |  0.623491 | 0.246983 | 0.17775  | 0.147312 |   0.234759 |  0.215771 |   0.527088 | 0.646298 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |          5.14518 |
| LightGBM           |  0.617386 | 0.234772 | 0.173649 | 0.144859 |   0.269592 |  0.219315 |   0.565886 | 0.605758 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         63.8534  |