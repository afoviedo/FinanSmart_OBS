# FinanSmart-AI – Round 3: Modelos separados para clientes con historial vs. nuevos

Este documento describe los cambios introducidos en  
`6_MLOps/notebooks/train_credit_risk_models_Round_3.py` en comparación con Round 2.

En Round 3 se adopta un enfoque de **dos modelos**, uno para clientes con historial y otro para clientes nuevos, manteniendo un entrenamiento reproducible y generando métricas y reportes separados para cada segmento.

---

## 1. Segmentación del dataset: históricos vs. nuevos

A partir del dataset unificado `training_dataset_unificado.csv`, se aplica la misma lógica de Cold Start que en Round 2 (`apply_cold_start_features`), que:

- Rellena con `-1` las variables históricas numéricas (`pay_*`, `credit_*`, y algunas agregadas como `monto_facturado_6m`, `monto_pagado_6m`, `ratio_pago_6m` si existen).
- Crea la columna binaria `es_cliente_nuevo`:
  - `es_cliente_nuevo = 1` si `credit_num_creditos == 0` (o, en su defecto, `antiguedad_laboral == 0`).
  - `es_cliente_nuevo = 0` en el resto de casos.

Luego, en `load_data_segments()` se separa el dataset en:

- **Segmento históricos**: `df_hist = df_model[es_cliente_nuevo == 0]`
- **Segmento nuevos**: `df_new  = df_model[es_cliente_nuevo == 1]`

Para cada segmento se definen:

- `X_hist`, `y_hist` para clientes con historial.
- `X_new`, `y_new` para clientes nuevos.

> En el dataset actual, el log indica que todos los registros caen en el segmento `historicos` (nuevos=0), por lo que el entrenamiento de `nuevos` se omite hasta que existan registros con `es_cliente_nuevo = 1`.

---

## 2. Subdataset para clientes nuevos (sin histórico)

En la función `build_preprocessor(X_train, drop_historical)` se controla qué columnas entran en el pipeline:

- Si `drop_historical=False` (segmento históricos):
  - Se usan todas las columnas de `X_train`, incluidas las históricas `pay_*` y `credit_*`.

- Si `drop_historical=True` (segmento nuevos):
  - Se crea una lista `kept_cols` que excluye cualquier columna cuyo nombre comience con `pay_` o `credit_`.
  - El preprocesador se construye sobre `X_train[kept_cols]`, por lo que el modelo de clientes nuevos **no ve variables históricas**; se entrena solo con:
    - Variables de perfil (`edad`, `genero`, `estado_civil`, `nivel_educativo`, `tipo_empleo`, `situacion_vivienda`, `ingreso_anual`, `ingreso_verificado`, `indice_estabilidad_ingreso`, etc.).
    - Variables de la solicitud actual (`app_*`).
    - Variables derivadas no históricas y la bandera `es_cliente_nuevo`.

De este modo, el subdataset de clientes nuevos está explícitamente limpio de componentes históricas y se basa en la información que estará disponible en onboarding.

---

## 3. Codificación categórica: regreso a One-Hot Encoding

En Round 2 se experimentó con `TargetMeanEncoder` (target encoding) para columnas de alta cardinalidad, pero se observó una degradación importante del rendimiento (en especial en LightGBM/XGBoost).

En Round 3 se **elimina el target encoding** y se vuelve a:

- `OneHotEncoder(handle_unknown="ignore", sparse_output=True)` para **todas** las columnas categóricas.
- `passthrough` para las columnas numéricas.

Implementación en `build_preprocessor`:

```python
categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X_train.columns.difference(categorical_cols).tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat_oh",
            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            categorical_cols,
        ),
        ("num", "passthrough", numeric_cols),
    ]
)
```

Esto se aplica por separado en cada segmento:

- Segmento históricos: one-hot sobre todas las categóricas (incluyendo información de historial).
- Segmento nuevos: one-hot sobre categóricas del subdataset sin `pay_*` ni `credit_*`.

> La vuelta a One-Hot busca recuperar el buen comportamiento observado en Round 1 para árboles de decisión y boosting, evitando efectos colaterales del target encoding.

---

## 4. Modelos evaluados por segmento

Para cada segmento se definen espacios de modelos específicos:

### 4.1. Clientes con historial (`build_model_space_hist`)

Modelos:

- **LogisticRegression**
  - `class_weight="balanced"`, `max_iter=500`, `n_jobs=-1`.
  - Grid reducido:
    - `C`: `[0.1, 1.0]`
    - `penalty`: `["l2"]`
    - `solver`: `["lbfgs"]`

- **XGBoost (XGBClassifier)**
  - `scale_pos_weight` ajustado por el desbalance (ratio negativos/positivos).
  - `eval_metric="logloss"`, `tree_method="hist"` (modo CPU estable).
  - Grid compacto:
    - `n_estimators`: `[200]`
    - `learning_rate`: `[0.05, 0.1]`
    - `max_depth`: `[3, 5]`
    - `subsample`: `[0.8]`
    - `colsample_bytree`: `[0.8]`

- **LightGBM (LGBMClassifier)**
  - `class_weight="balanced"`, `objective="binary"`.
  - `device="gpu"` si hay GPU, `device="cpu"` en caso contrario.
  - Grid:
    - `n_estimators`: `[200]`
    - `learning_rate`: `[0.05, 0.1]`
    - `num_leaves`: `[31]`
    - `max_depth`: `[-1, 10]`
    - `min_child_samples`: `[20]`

### 4.2. Clientes nuevos (`build_model_space_new`)

Modelos:

- **LogisticRegression**
- **LightGBM**
- **XGBoost**

con grids equivalentes o aún más restringidos (para reducir tiempo de cómputo) y trabajando sobre el subdataset sin variables `pay_*`/`credit_*`.

> En el dataset actual, el segmento `nuevos` tiene 0 registros, por lo que su entrenamiento se omite hasta que haya datos reales para ese grupo.

---

## 5. Proceso de entrenamiento y control de memoria

El flujo por segmento (`train_and_evaluate_segment`) sigue estas etapas:

1. **Split train/test** con `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.
2. **Submuestreo para GridSearch**: se entrena el grid sobre un máximo de 50.000 registros (`X_train_gs`, `y_train_gs`), estratificado, para controlar memoria y tiempo.
3. **GridSearchCV**:
   - `cv=3`, `scoring="f1"`, `n_jobs=1`, `refit=True`.
   - `tqdm_joblib` se usa para mostrar progreso por modelo (`Grid segmento-modelo`).
4. Para cada modelo:
   - Se guarda el mejor estimador (`best_estimator_`) en `trained_models`.
   - Se evalúan F1 en train y test, y se almacenan en `results_df`.
   - Se guardan las probabilidades (`predict_proba`) para generar curvas ROC y PR comparativas.

Los resultados se guardan en carpetas específicas:
- `6_MLOps/notebooks/model_outputs/Round_3/historicos/`
- `6_MLOps/notebooks/model_outputs/Round_3/nuevos/` (cuando haya datos).

Incluyen:
- `models_benchmark_{segmento}.csv`
- Gráficas:
  - `benchmark_f1_train_test_{segmento}.jpg`
  - `roc_curve_best_model_{segmento}.jpg`
  - `pr_curve_best_model_{segmento}.jpg`
  - `roc_curve_all_models_{segmento}.jpg`
  - `pr_curve_all_models_{segmento}.jpg`
- Importancia de variables:
  - `feature_importance_permutation_{segmento}.csv`
  - `feature_importance_permutation_{segmento}.jpg`
- Informe:
  - `model_report_{segmento}.md` con resumen, tabla de benchmark y enlaces a las gráficas.

---

## 6. Consideraciones y próximos pasos

- En los logs actuales, los modelos de árboles (XGBoost/LightGBM) aún muestran F1-test bajos con la configuración de Round 3, mientras que LogisticRegression es el que ofrece un rendimiento más estable en la clase minoritaria, aunque modesto.
- Una vez se disponga de datos reales de clientes nuevos (`es_cliente_nuevo = 1`), se podrá:
  - Ejecutar el entrenamiento del segmento `nuevos`.
  - Comparar el rendimiento por segmento y seleccionar un modelo definitivo para cada caso (posiblemente LightGBM o XGBoost para históricos, y un modelo más simple para nuevos).
- En Round 4 se sugiere:
  - Fijar **un modelo final por segmento** (y su configuración) basado en los resultados de Round 3.
  - Generar artefactos listos para despliegue (guardado de modelos con `joblib`, esquema de features, etc.).


