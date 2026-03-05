# Informe de modelos (no_history)

## Resumen

- Mejor modelo: **LightGBM**
- F1 en test: **0.4327**
- ROC AUC: **0.8163**
- PR AUC: **0.3578**

## Benchmark de modelos

                    F1_Train   F1_Test                                                                                                                                 Best_Params
Model                                                                                                                                                                             
LogisticRegression  0.132747  0.133881                                                                         {'model__C': 0.1, 'model__penalty': 'l2', 'model__solver': 'lbfgs'}
XGBoost             0.450714  0.412710   {'model__colsample_bytree': 0.8, 'model__learning_rate': 0.1, 'model__max_depth': 5, 'model__n_estimators': 200, 'model__subsample': 0.8}
LightGBM            0.509176  0.432718  {'model__learning_rate': 0.1, 'model__max_depth': -1, 'model__min_child_samples': 20, 'model__n_estimators': 200, 'model__num_leaves': 31}

## Gráficas generadas

### F1 Train vs Test

![Benchmark F1](benchmark_f1_train_test_no_history.jpg)

### ROC del mejor modelo

![ROC best](roc_curve_best_model_no_history.jpg)

### Precision-Recall del mejor modelo

![PR best](pr_curve_best_model_no_history.jpg)

### ROC comparativo

![ROC all](roc_curve_all_models_no_history.jpg)

### Precision-Recall comparativo

![PR all](pr_curve_all_models_no_history.jpg)

### Importancia de variables (permutation importance)

![Feature importance](feature_importance_permutation_no_history.jpg)

Ver también los CSV `models_benchmark_no_history.csv` y `feature_importance_permutation_no_history.csv`.

## Análisis de resultados y variables relevantes

- **Rendimiento del modelo NO_HISTORY**  
  - Mejor modelo: **LightGBM** con F1 Test ≈ **0.43**, XGBoost muy cercano (F1 ≈ 0.41).  
  - Para un problema de default con ~3% de positivos y sin histórico, este F1 refleja que el modelo captura una cantidad razonable de señal a partir solo de variables de perfil y solicitud.

- **Variables más influyentes según permutation importance**  
  - `app_ratio_dti`: es la variable más importante con diferencia. Representa la carga de deuda relativa al ingreso (debt-to-income); valores altos se asocian a mayor riesgo en clientes nuevos.  
  - `ingreso_verificado` y `ingreso_anual`: la calidad (verificación) y el nivel de ingreso son el segundo bloque más influyente; clientes con ingresos sólidos y verificados presentan menor probabilidad de default.  
  - `app_ratio_monto_ingreso`: refuerza la idea de carga financiera relativa del nuevo crédito frente al ingreso disponible.

- **Resto de variables**  
  - Variables de perfil (`edad`, `genero`, `estado_civil`, `nivel_educativo`, `situacion_vivienda`, `tipo_empleo`, `calificacion_region`, etc.) y detalles de la solicitud (`app_monto_solicitado`, `app_duracion_meses`, `app_tasa_interes_ofrecida`, `app_cuota_mensual`, `app_proposito_prestamo`, `app_fecha_solicitud`) muestran importancia mucho menor o cercana a cero: aportan señal marginal como refinamiento.  
  - Variables de calidad de documentos (`doc_*`) tienen importancia muy baja o negativa en este modelo, indicando que en la configuración actual no están siendo claves para diferenciar default en clientes sin histórico.

En conjunto, el modelo NO_HISTORY basa su capacidad predictiva principalmente en **la carga financiera de la solicitud** (DTI, ratio monto/ingreso) y **la solidez de los ingresos**, lo que es coherente con la lógica de negocio para clientes nuevos sin trayectoria previa.
