# FinanSmart-AI – Round Final: Modelos LightGBM finales para clientes con historial y clientes nuevos

Este documento describe la configuración y el uso del script  
`6_MLOps/notebooks/train_credit_risk_models_Round_Final.py`, que entrena y guarda los **modelos finales de scoring de riesgo de crédito** para:

- **Clientes con historial (FULL)** – usan todas las variables disponibles, incluyendo histórico.
- **Clientes nuevos (NO_HISTORY)** – usan solo variables de perfil y de la solicitud actual, sin histórico ni salidas de motores previos.

Los modelos se guardan como **pipelines completos** (preprocesamiento + modelo) listos para ser consumidos por agentes (bots, APIs, portal web) para producir un score de riesgo (`flag_default`).

---

## 1. Dataset de entrada y preparación base

- Dataset de entrada: `1_Data/Processed/training_dataset_unificado.csv`.
- Target (variable objetivo): **`flag_default`**.
- Columnas eliminadas antes de construir las vistas:
  - Identificadores:
    - `id_cliente`, `id_prestamo`, `id_solicitud`, `nombre_completo`
  - Etiquetas auxiliares / meta:
    - `flag_30_dias`, `flag_60_dias`, `flag_90_dias`, `lgd`, `ead_en_default`, `split`

Se obtiene un `df_model` con todas las features de interés y la columna `flag_default`.

---

## 2. Vista FULL – Modelo para clientes con historial

### 2.1. Definición

```python
y_full = df_model[TARGET_COL].astype(int)
X_full = df_model.drop(columns=[TARGET_COL])
```

- `X_full` conserva **todas las columnas** restantes:
  - Variables de perfil (edad, género, país, educación, empleo, vivienda, ingresos, etc.).
  - Variables de la solicitud actual (`app_*`).
  - Variables históricas de comportamiento (`pay_*`, `credit_*`, agregados de pagos/crédito).
  - Bandera `es_cliente_nuevo` si está presente.

### 2.2. Uso previsto

- Este modelo está pensado para clientes que **ya tienen historial de comportamiento** en la institución.
- Aprovecha al máximo la información de pagos y crédito, además del perfil y la solicitud.

---

## 3. Vista NO_HISTORY – Modelo para clientes nuevos

### 3.1. Definición

```python
history_prefixes = ("pay_", "credit_")
history_cols = [c for c in X_full.columns if c.startswith(history_prefixes)]

leak_like_cols = [
    "app_pd_estimada",
    "app_indicador_incumplimiento",
    "app_categoria_riesgo",
    "id_nacional",
    "es_cliente_nuevo",
]

drop_no_hist = history_cols + [c for c in leak_like_cols if c in X_full.columns]
X_no_hist = X_full.drop(columns=drop_no_hist, errors="ignore").copy()
y_no_hist = y_full.copy()
```

En esta vista se **eliminan**:

- Todas las columnas `pay_*` y `credit_*`, que representan histórico de pagos/crédito.
- Variables derivadas de motores/ reglas previas o identificadores:
  - `app_pd_estimada`
  - `app_indicador_incumplimiento`
  - `app_categoria_riesgo`
  - `id_nacional`
  - `es_cliente_nuevo`

Se mantienen:

- Variables de perfil sociodemográfico:
  - `edad`, `genero`, `codigo_pais`, `estado_civil`, `nivel_educativo`, `dependientes`,
    `situacion_vivienda`, `ocupacion`, `duracion_residencia`, `antiguedad_laboral`,
    `indice_estabilidad_ingreso`, `ingreso_anual`, `ingreso_verificado`,
    `calificacion_region`, etc.

- Variables de la solicitud actual (`app_*`):
  - `app_monto_solicitado`, `app_duracion_meses`, `app_tasa_interes_ofrecida`,
    `app_cuota_mensual`, `app_proposito_prestamo`, `app_ratio_dti`,
    `app_ratio_monto_ingreso`, `app_fecha_solicitud`, etc.

- Variables de calidad y consistencia de documentos:
  - `doc_total`, `doc_valid_address`, `doc_flag_inconsistencias`, `doc_flag_duplicado`,
    `doc_avg_confianza`, `doc_max_alteracion`, `doc_avg_alteracion`,
    `doc_count_IDENTIFICACION`, `doc_count_COMPROBANTE_INGRESOS`,
    `doc_count_COMPROBANTE_DOMICILIO`, `doc_count_ESTADO_CUENTA`.

### 3.2. Uso previsto

- Modelo específico para **clientes nuevos**, donde no se dispone de comportamiento pasado.
- Se apoya en:
  - Perfil y estabilidad de ingresos.
  - Carga financiera relativa de la nueva operación (DTI, ratio monto/ingreso).
  - Calidad y consistencia de la documentación aportada.

---

## 4. Preprocesamiento y modelo final (LightGBM)

### 4.1. Preprocesador

Para cada vista (`full`, `no_history`), se construye un `ColumnTransformer`:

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

- One-hot encoding para todas las categóricas.
- Passthrough para todas las numéricas.

### 4.2. Modelo LightGBM

Se usa un único modelo final por vista: **LightGBM**, con configuración fija (afinada en rondas previas):

```python
LGBMClassifier(
    random_state=42,
    class_weight="balanced",
    objective="binary",
    device="gpu" if USE_GPU else "cpu",
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
)
```

Se ajusta `scale_pos_weight` implícitamente a través de `class_weight="balanced"` y mediante el equilibrio de clases en el entrenamiento; el entrenamiento en GPU se usa cuando está disponible.

---

## 5. Entrenamiento y métricas

### 5.1. Procedimiento (función `train_and_save(dataset_name, X, y)`)

1. **Split train/test**:
   - `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.

2. **Cálculo de `scale_pos_weight` informativo** (log):
   - `n_neg / n_pos`, solo para logging y monitorización del desbalance.

3. **Creación del pipeline**:

```python
pipe = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("model", clf_lightgbm),
    ]
)
```

4. **Entrenamiento del pipeline completo**:
   - `pipe.fit(X_train, y_train)` sin grid search (los hiperparámetros vienen fijados).

5. **Evaluación en train y test**:
   - F1 en train y test.
   - ROC AUC y PR AUC en test (`predict_proba` → probabilidad de default).
   - `classification_report` en test para ver precision/recall por clase.

6. **Almacenamiento de métricas**:
   - `metrics_full.csv` y `metrics_no_history.csv` con:
     - `F1_Train`, `F1_Test`, `ROC_AUC`, `PR_AUC`.
   - `model_report_full.md` y `model_report_no_history.md` con:
     - Resumen de métricas.
     - Comentario de uso.
     - Reporte de clasificación en formato texto.

### 5.2. Rutas de salida

Los artefactos de Round Final se guardan en:

- `6_MLOps/notebooks/model_outputs/Round_Final/full/`
- `6_MLOps/notebooks/model_outputs/Round_Final/no_history/`

En cada carpeta encontrarás:
- `lightgbm_{dataset}_pipeline.joblib`
- `metrics_{dataset}.csv`
- `model_report_{dataset}.md`

---

## 6. Checkpoints y consumo por agentes (bots, APIs, portal web)

### 6.1. Checkpoints (modelos serializados)

Cada pipeline se guarda con **joblib**:

- **Modelo FULL (clientes con historial)**:

  - Ruta:  
    `6_MLOps/notebooks/model_outputs/Round_Final/full/lightgbm_full_pipeline.joblib`
  - Contiene:
    - Preprocesamiento (OneHotEncoder + numéricas).
    - Modelo LightGBM entrenado.

- **Modelo NO_HISTORY (clientes nuevos)**:

  - Ruta:  
    `6_MLOps/notebooks/model_outputs/Round_Final/no_history/lightgbm_no_history_pipeline.joblib`
  - Contiene:
    - Preprocesamiento (OneHotEncoder + numéricas) sobre el subdataset sin histórico.
    - Modelo LightGBM entrenado solo con perfil + solicitud + documentos.

### 6.2. Cómo cargar los modelos en un agente (ejemplo Python)

```python
import joblib
import pandas as pd

# Cargar pipeline para clientes con historial
full_pipeline = joblib.load(
    "6_MLOps/notebooks/model_outputs/Round_Final/full/lightgbm_full_pipeline.joblib"
)

# Cargar pipeline para clientes nuevos
no_hist_pipeline = joblib.load(
    "6_MLOps/notebooks/model_outputs/Round_Final/no_history/lightgbm_no_history_pipeline.joblib"
)

# Ejemplo de scoring para un cliente (DataFrame con mismas columnas que el entrenamiento)
df_request = pd.DataFrame([payload_features_dict])

if cliente_tiene_historial:
    proba_default = full_pipeline.predict_proba(df_request)[:, 1][0]
else:
    proba_default = no_hist_pipeline.predict_proba(df_request)[:, 1][0]

# Flag de riesgo (por ejemplo umbral 0.5 o ajustado)
flag_default_pred = int(proba_default >= 0.5)
```

### 6.3. Consideraciones para agentes (bot, API, portal web)

- **Inputs esperados**:
  - El DataFrame de entrada debe tener:
    - Las mismas columnas que se usaron en el entrenamiento para la vista FULL o NO_HISTORY.
    - Tipos coherentes (numéricos vs categóricos).
  - Para el modelo FULL:
    - Se espera que las columnas históricas `pay_*` y `credit_*` estén presentes (aunque algunas puedan ser NaN para clientes nuevos).
  - Para el modelo NO_HISTORY:
    - No hace falta proporcionar `pay_*`, `credit_*`, `app_pd_estimada`, etc., si el payload se ajusta a las columnas de la vista NO_HISTORY.

- **Selección de modelo**:
  - La lógica de negocio del agente debe decidir qué pipeline usar:
    - **FULL**: cuando se tenga historial suficiente (por ejemplo, cliente existente con pagos previos registrados).
    - **NO_HISTORY**: cuando el cliente sea completamente nuevo para la entidad.

- **Salida**:
  - `predict_proba` da un score continuo en \([0,1]\), interpretado como probabilidad de default.
  - `predict` da la clase binaria (`0` = no default, `1` = default), que puede mapearse directamente a un **flag de riesgo** para decisiones de negocio.

---

## 7. Ejecución del script Round Final

Para entrenar y generar los modelos finales:

```bash
cd "/home/william/Documents/TFM OBS SCHOOL/FinanSmart-AI/6_MLOps/notebooks"
.venv/bin/python train_credit_risk_models_Round_Final.py
```

Esto:
- Entrenará LightGBM en la vista FULL y en la vista NO_HISTORY.
- Guardará los dos pipelines `.joblib` y sus métricas asociadas en las rutas descritas.
- Dejará un log detallado en:  
  `6_MLOps/notebooks/model_outputs/Round_Final/training_log_round_final.log`

Estos dos modelos constituyen los **checkpoints finales recomendados** para ser consumidos por los agentes de FinanSmart-AI en producción. 

Además, el script de Round Final genera un **informe comparativo global** entre ambos modelos:

- Archivo: `6_MLOps/notebooks/model_outputs/Round_Final/model_report_full_vs_no_history.md`
- Gráficas asociadas:
  - `roc_curve_full_vs_no_history.jpg`
  - `pr_curve_full_vs_no_history.jpg`

Este informe resume, en un solo lugar, las métricas (F1 Test, ROC AUC, PR AUC) y las curvas ROC/PR de los modelos FULL y NO_HISTORY, facilitando la comparación y la definición de umbrales de decisión a nivel de negocio.



