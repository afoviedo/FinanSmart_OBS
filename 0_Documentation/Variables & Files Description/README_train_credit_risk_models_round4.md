# FinanSmart-AI – Round 4: Dos vistas del dataset (FULL vs NO_HISTORY) y modelos finales

Este documento describe la configuración del script  
`6_MLOps/notebooks/train_credit_risk_models_Round_4.py`, cuyo objetivo es entrenar y comparar dos modelos finales de riesgo de crédito:

- **Modelo FULL**: entrenado con todas las variables disponibles (incluyendo histórico).
- **Modelo NO_HISTORY**: entrenado sobre el mismo conjunto de clientes, pero usando solo variables que estarán presentes para clientes totalmente nuevos.

---

## 1. Dataset de entrada y preparación base

- Dataset de entrada: `1_Data/Processed/training_dataset_unificado.csv`.
- Target: `flag_default` (1 = default, 0 = no default).
- Columnas identificadoras y auxiliares que se eliminan:
  - Identificadores: `id_cliente`, `id_prestamo`, `id_solicitud`, `nombre_completo`
  - Etiquetas auxiliares: `flag_30_dias`, `flag_60_dias`, `flag_90_dias`, `lgd`, `ead_en_default`, `split`

Después de eliminar estas columnas se obtiene `df_model`, que sirve como base para construir las dos vistas:

```python
y_full = df_model[TARGET_COL].astype(int)
X_full = df_model.drop(columns=[TARGET_COL])
```

> Nota: En Round 4 no se vuelven a aplicar transformaciones de Cold Start dentro del script; se asume que las variables históricas ya están correctamente imputadas/preparadas en el dataset unificado.

---

## 2. Vista FULL (modelo para clientes con historial)

- **Definición**:
  - `X_full`: contiene **todas** las columnas de `df_model` excepto la target, incluyendo:
    - Variables históricas de pagos y crédito (`pay_*`, `credit_*`, agregados).
    - Variables de perfil sociodemográfico (edad, género, país, estado civil, educación, etc.).
    - Variables de la aplicación actual (`app_*`).
    - Bandera `es_cliente_nuevo` si está presente.
  - `y_full`: `flag_default`.

- **Uso previsto**:
  - Este modelo está pensado para clientes con historial de comportamiento (los que tienen información significativa en `pay_*` y `credit_*`).  
  - Captura tanto el perfil como el comportamiento pasado.

---

## 3. Vista NO_HISTORY (modelo para clientes nuevos)

- **Definición**:

```python
history_prefixes = ("pay_", "credit_")
history_cols = [c for c in X_full.columns if c.startswith(history_prefixes)]
drop_no_hist = history_cols + [c for c in ["es_cliente_nuevo"] if c in X_full.columns]

X_no_hist = X_full.drop(columns=drop_no_hist, errors="ignore").copy()
y_no_hist = y_full.copy()
```

En esta vista se eliminan explícitamente:

- **Todas las columnas de comportamiento histórico**:
  - Cualquier columna cuyo nombre comience con `pay_` o `credit_` (histórico de pagos/crédito).
- **Variables derivadas de motores previos de riesgo o identificadores** que no estarán disponibles (o constituirían fuga de información) para un cliente nuevo:
  - `app_pd_estimada` (PD calculada por un modelo/regla previa).
  - `app_indicador_incumplimiento` (flag de incumplimiento según reglas internas).
  - `app_categoria_riesgo` (categoría de riesgo derivada).
  - `id_nacional` (identificador de documento).
  - `es_cliente_nuevo` (proxy de historial, no de perfil).

Se mantienen únicamente variables que razonablemente estarán disponibles en el onboarding:

- **Perfil sociodemográfico**:
  - `edad`, `genero`, `codigo_pais`, `estado_civil`, `nivel_educativo`, `dependientes`,
    `situacion_vivienda`, `ocupacion`, `duracion_residencia`, `antiguedad_laboral`,
    `indice_estabilidad_ingreso`, `ingreso_anual`, `ingreso_verificado`, `calificacion_region`, etc.

- **Características de la solicitud actual (`app_*`)**:
  - `app_monto_solicitado`, `app_duracion_meses`, `app_tasa_interes_ofrecida`,
    `app_cuota_mensual`, `app_proposito_prestamo`, `app_ratio_dti`,
    `app_ratio_monto_ingreso`, `app_fecha_solicitud`, etc.

- **Calidad y consistencia de documentos**:
  - `doc_total`, `doc_valid_address`, `doc_flag_inconsistencias`, `doc_flag_duplicado`,
    `doc_avg_confianza`, `doc_max_alteracion`, `doc_avg_alteracion`,
    `doc_count_IDENTIFICACION`, `doc_count_COMPROBANTE_INGRESOS`,
    `doc_count_COMPROBANTE_DOMICILIO`, `doc_count_ESTADO_CUENTA`.

- **Uso previsto**:
  - Modelo dedicado a **clientes nuevos** sin historial de pagos, utilizando únicamente
    la información disponible en el onboarding y la solicitud actual, sin usar
    salidas de otros motores de riesgo como features.

---

## 4. Preprocesamiento (común para FULL y NO_HISTORY)

Para cada vista (`full` y `no_history`) se aplica el mismo esquema de preprocesamiento:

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

- Todas las columnas categóricas se codifican con **OneHotEncoder** (sparse).
- Las columnas numéricas se dejan en passthrough.

Esto garantiza que los modelos basados en árboles (XGBoost, LightGBM) y Logistic Regression trabajen con una representación homogénea en ambas vistas.

---

## 5. Modelos y grids utilizados en Round 4

En `build_model_space(scale_pos_weight)` se definen los mismos modelos para ambas vistas:

### 5.1. LogisticRegression

- `class_weight="balanced"`, `max_iter=500`, `n_jobs=-1`  
- Grid:

```python
"LogisticRegression": {
    "estimator": LogisticRegression(...),
    "param_grid": {
        "C": [0.1, 1.0],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
    },
}
```

### 5.2. XGBoost (XGBClassifier)

- `scale_pos_weight` calculado como ratio negativos/positivos en el train de la vista correspondiente.
- `eval_metric="logloss"`, `tree_method="hist"` (modo CPU, estable en tu instalación).
- Grid:

```python
"XGBoost": {
    "estimator": XGBClassifier(...),
    "param_grid": {
        "n_estimators": [200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    },
}
```

### 5.3. LightGBM (LGBMClassifier)

- `class_weight="balanced"`, `objective="binary"`.
- `device="gpu"` si hay GPU disponible, `device="cpu"` en caso contrario.
- Grid:

```python
"LightGBM": {
    "estimator": LGBMClassifier(...),
    "param_grid": {
        "n_estimators": [200],
        "learning_rate": [0.05, 0.1],
        "num_leaves": [31],
        "max_depth": [-1, 10],
        "min_child_samples": [20],
    },
}
```

---

## 6. Procedimiento de entrenamiento y evaluación

Función central: `train_and_evaluate_dataset(dataset_name, X, y)`:

1. **Split train/test**:
   - `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.

2. **Submuestra para GridSearch**:
   - Se entrena el grid sobre una submuestra de hasta 50.000 registros (`X_train_gs`, `y_train_gs`) para reducir consumo de memoria/tiempo.

3. **GridSearchCV**:
   - `cv=3`, `scoring="f1"`, `n_jobs=1`, `refit=True`.
   - Se itera sobre los modelos de `model_space`.

4. **Para cada modelo**:
   - Se entrena `clf.fit(X_train_gs, y_train_gs)` envuelto con `tqdm_joblib` para mostrar progreso.
   - Se evalúa el mejor estimador (`best_estimator_`) en `X_train`, `X_test` para obtener F1-train y F1-test.
   - Si el modelo tiene `predict_proba`, se almacenan las probabilidades para generar curvas ROC/PR comparativas.

5. **Resultados**:
   - Se guarda `models_benchmark_{dataset}.csv` con `F1_Train`, `F1_Test` y los mejores hiperparámetros.
   - Se selecciona el mejor modelo por F1-test.

6. **Gráficas generadas por vista**:
   - `benchmark_f1_train_test_{dataset}.jpg`
   - `roc_curve_best_model_{dataset}.jpg`
   - `pr_curve_best_model_{dataset}.jpg`
   - `roc_curve_all_models_{dataset}.jpg`
   - `pr_curve_all_models_{dataset}.jpg`

7. **Permutation importance**:

   - Se toma un subconjunto de test (`min(5000, 30% de X_test)`).
   - Se calcula `permutation_importance` sobre el mejor modelo.
   - Se guarda:
     - `feature_importance_permutation_{dataset}.csv`
     - `feature_importance_permutation_{dataset}.jpg` (Top 20 variables).

8. **Reporte en Markdown**:

   - `model_report_{dataset}.md` con:
     - Resumen (mejor modelo, F1, ROC AUC, PR AUC).
     - Tabla de benchmark.
     - Referencias a las imágenes generadas.

Los resultados se guardan en:

- `6_MLOps/notebooks/model_outputs/Round_4/full/`
- `6_MLOps/notebooks/model_outputs/Round_4/no_history/`

---

## 7. Uso práctico de los modelos de Round 4

- **Modelo FULL** (carpeta `full`):
  - Pensado para scoring de clientes con historial de pagos y crédito.
  - Aprovecha toda la información disponible (perfil + histórico).

- **Modelo NO_HISTORY** (carpeta `no_history`):
  - Pensado para scoring de **clientes nuevos** donde solo se dispone de perfil y datos de la solicitud actual.
  - Permite evaluar el riesgo antes de que exista comportamiento histórico.

En despliegue, el flujo esperado sería:
- Si el cliente tiene historial (tiene registros en pagos/crédito en los sistemas transaccionales), se usa el modelo FULL.
- Si el cliente es totalmente nuevo, se aplica el modelo NO_HISTORY con las variables de perfil y solicitud.


