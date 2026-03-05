# Modelo BEHAVIOR - Round 6

## Mejor Modelo: XGBoost

### Métricas (Test)

| Métrica | Valor |
|---------|-------|
| ROC AUC | 0.8370 |
| Gini | 0.6740 |
| KS | 0.5352 |
| PR AUC | 0.3458 |
| F1 | 0.3813 |
| Accuracy | 0.7281 |
| Recall | 0.8148 |

### Reporte de Clasificación

```
              precision    recall  f1-score   support

           0       0.97      0.72      0.83     20209
           1       0.25      0.81      0.38      2316

    accuracy                           0.73     22525
   macro avg       0.61      0.77      0.60     22525
weighted avg       0.90      0.73      0.78     22525

```

### Comparación de Modelos

| model              |   roc_auc |     gini |       ks |   pr_auc |   f1_train |   f1_test |   accuracy |   recall | best_params                                                                                                                                                         |   train_time_sec |
|:-------------------|----------:|---------:|---------:|---------:|-----------:|----------:|-----------:|---------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------:|
| LogisticRegression |  0.835685 | 0.67137  | 0.53151  | 0.342738 |   0.37505  |  0.385329 |   0.741088 | 0.789292 | {'classifier__C': 0.1, 'classifier__penalty': 'l2'}                                                                                                                 |          7.84223 |
| RandomForest       |  0.828947 | 0.657895 | 0.515003 | 0.334578 |   0.416698 |  0.385035 |   0.754806 | 0.746546 | {'classifier__max_depth': 10, 'classifier__min_samples_leaf': 2, 'classifier__min_samples_split': 5, 'classifier__n_estimators': 200}                               |        154.852   |
| XGBoost            |  0.837011 | 0.674023 | 0.535227 | 0.345829 |   0.370497 |  0.381289 |   0.728124 | 0.814767 | {'classifier__colsample_bytree': 0.8, 'classifier__learning_rate': 0.05, 'classifier__max_depth': 3, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8} |         38.3288  |
| LightGBM           |  0.836427 | 0.672855 | 0.534433 | 0.343672 |   0.39142  |  0.384519 |   0.737358 | 0.797927 | {'classifier__learning_rate': 0.05, 'classifier__max_depth': 5, 'classifier__min_child_samples': 20, 'classifier__n_estimators': 200, 'classifier__num_leaves': 31} |         64.6252  |