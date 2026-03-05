# FinanSmart-AI – Entrenamiento de modelos de riesgo (Round 2) y manejo de Cold Start

Este documento resume los ajustes realizados en el script  
`6_MLOps/notebooks/train_credit_risk_models (Round 2).py` para mejorar la eficiencia, la categorización de variables y el manejo explícito del **Cold Start Problem** (clientes sin historial).

---

## 1. Dataset unificado y columna target

- Dataset de entrada: `1_Data/Processed/training_dataset_unificado.csv`.
- Observaciones: ~150K registros, ~60 variables.
- **Target principal**: `flag_default` (1 = préstamo en default según la regla de negocio, 0 = no default).
- Columnas identificadoras / auxiliares que se descartan antes del modelado:
  - Identificadores: `id_cliente`, `id_prestamo`, `id_solicitud`, `nombre_completo`.
  - Etiquetas auxiliares: `flag_30_dias`, `flag_60_dias`, `flag_90_dias`, `lgd`, `ead_en_default`, `split`.

Tras eliminar estas columnas, se aplica la lógica de Cold Start (ver punto 2) y se separan:
- `X`: todas las features numéricas y categóricas de entrenamiento.
- `y`: `flag_default` convertida a entero.

---

## 2. Manejo de clientes nuevos (Cold Start Problem)

El objetivo es que un **único conjunto de modelos** maneje de forma robusta tanto:
- Clientes con historial (con muchas variables históricas de pago/credito).
- Clientes nuevos sin historial (sin información en esas variables).

Para ello se introduce la función:

```python
def apply_cold_start_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica la lógica de manejo de clientes nuevos (Cold Start):
    - Imputación diferenciada (-1) para variables históricas sin información.
    - Creación de la columna binaria 'es_cliente_nuevo'.
    """
```

### 2.1. Imputación diferenciada para variables históricas

Se consideran históricas las columnas numéricas que comienzan por:
- `pay_...` → derivadas de `payments_clean.csv` (comportamiento de pagos).
- `credit_...` → derivadas de `credit_history_clean.csv` (historial crediticio).

Además, se añaden manualmente algunas columnas históricas agregadas si existen:
- `monto_facturado_6m`
- `monto_pagado_6m`
- `ratio_pago_6m`

Para todas estas columnas:

```python
vars_historicas_prefijos = ("pay_", "credit_")
vars_historicas = [
    c for c in df.columns
    if c.startswith(vars_historicas_prefijos) and pd.api.types.is_numeric_dtype(df[c])
]

extras_historicas = ["monto_facturado_6m", "monto_pagado_6m", "ratio_pago_6m"]

for col in extras_historicas:
    if col in df.columns and col not in vars_historicas:
        vars_historicas.append(col)

for col in vars_historicas:
    df[col] = df[col].fillna(-1)
```

> **Interpretación**: el valor `-1` no representa un dato válido sino un **código especial de “sin historial”**.  
> Los modelos basados en árboles (RandomForest, XGBoost, LightGBM) pueden aprender reglas distintas cuando encuentran este valor.

### 2.2. Feature binaria `es_cliente_nuevo`

Se crea una bandera que indica si el cliente es **nuevo** (sin historial) o no:

1. Se usa como proxy de antigüedad la columna `credit_num_creditos` si está disponible:

```python
if "credit_num_creditos" in df.columns:
    df["es_cliente_nuevo"] = df["credit_num_creditos"].fillna(0).eq(0).astype(int)
    # Usamos 'credit_num_creditos' como proxy de antigüedad del historial crediticio
```

2. Si no existe, se usa `antiguedad_laboral` como aproximación:

```python
elif "antiguedad_laboral" in df.columns:
    df["es_cliente_nuevo"] = df["antiguedad_laboral"].fillna(0).eq(0).astype(int)
    # Usamos 'antiguedad_laboral' como proxy de antigüedad del cliente
```

3. Si ninguna de las anteriores está disponible:

```python
else:
    df["es_cliente_nuevo"] = 0  # placeholder
    # TODO: ajustar la lógica de 'es_cliente_nuevo' cuando se disponga de una mejor columna de antigüedad
```

> Esta variable permite que los modelos aprendan comportamientos distintos para clientes nuevos vs. históricos sin separar el pipeline ni entrenar modelos distintos.

---

## 3. Nueva estrategia de codificación de variables categóricas

En Round 1, muchas variables categóricas se codificaban vía `OneHotEncoder`, generando **decenas de miles de columnas** (sparse) y elevando el consumo de memoria/tiempo (especialmente al usar GPU).

En Round 2 se introduce un preprocesador mixto:

1. **Target Mean Encoding** para columnas categóricas de **alta cardinalidad**.
2. **One-Hot Encoding** solo para categóricas de **baja cardinalidad**.
3. Las variables numéricas se dejan en **passthrough**.

### 3.1. TargetMeanEncoder (alta cardinalidad)

Se define un transformer `TargetMeanEncoder`:

```python
class TargetMeanEncoder(BaseEstimator, TransformerMixin):
    """
    Codificador simple de media de la target por categoría.
    Se aplica a columnas categóricas de alta cardinalidad.
    """

    def __init__(self):
        self.target_means_ = {}
        self.global_mean_ = None
        self.feature_names_out_ = None

    def fit(self, X, y):
        X_df = pd.DataFrame(X).copy()
        self.global_mean_ = float(np.mean(y))
        self.target_means_ = {}

        for col in X_df.columns:
            means = (
                pd.DataFrame({col: X_df[col], "y": y})
                .groupby(col)["y"]
                .mean()
                .to_dict()
            )
            self.target_means_[col] = means

        self.feature_names_out_ = [f"{col}_te" for col in X_df.columns]
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        encoded_cols = []

        for col in X_df.columns:
            mapping = self.target_means_.get(col, {})
            encoded = X_df[col].map(mapping).fillna(self.global_mean_).astype(float)
            encoded_cols.append(encoded.values.reshape(-1, 1))

        encoded_array = np.hstack(encoded_cols)
        return encoded_array
```

### 3.2. Separación de columnas y `ColumnTransformer`

En `train_and_evaluate()`:

```python
categorical_all = X_train.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X_train.columns.difference(categorical_all).tolist()

HIGH_CARD_THRESHOLD = 50
high_card_cats = [
    c for c in categorical_all if X_train[c].nunique(dropna=False) > HIGH_CARD_THRESHOLD
]
low_card_cats = [c for c in categorical_all if c not in high_card_cats]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat_high_te", TargetMeanEncoder(), high_card_cats),
        ("cat_low_oh", OneHotEncoder(handle_unknown="ignore", sparse_output=True), low_card_cats),
        ("num", "passthrough", numeric_cols),
    ]
)
```

Efectos:
- Las columnas categóricas con muchas categorías se reducen a **1 feature numérica** por columna (mean target), reduciendo drásticamente la dimensionalidad y el consumo de memoria.
- Las columnas categóricas con pocas categorías se siguen representando con dummies (OneHotEncoder), lo que sigue siendo manejable.
- Los modelos basados en árboles (RandomForest, XGBoost, LightGBM) trabajan ahora con un número mucho menor de columnas, aprovechando mejor la GPU sin agotar memoria.

---

## 4. Modelos entrenados en Round 2

El espacio de modelos en Round 2 incluye:

- **LogisticRegression**
  - `class_weight="balanced"`, `max_iter=500`, `n_jobs=-1`.
  - Grid reducido sobre `C` y `solver`.

- **RandomForestClassifier**
  - `class_weight="balanced"`, `n_jobs=-1`.
  - Grid sobre `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`.

- **XGBoost (XGBClassifier)**
  - `scale_pos_weight` ajustado para desbalanceo.
  - `tree_method="hist"` (modo CPU estable, sin dependencias GPU específicas).

- **LightGBM (LGBMClassifier)**
  - `device="gpu"` cuando hay GPU, `device="cpu"` en caso contrario.
  - `class_weight="balanced"`, `objective="binary"`.

> CatBoost se ha **desactivado** en Round 2 por problemas de memoria al intentar convertir matrices dispersas muy grandes a densas (`toarray()` con decenas de GB).

---

## 5. Control del uso de memoria y GPU

Para evitar problemas de memoria y procesos terminados por el sistema:

- **GridSearchCV** usa `n_jobs=1` (no lanza múltiples procesos en paralelo).
- Se entrena el grid sobre un **subconjunto de hasta 50K** registros (`X_train_gs`, `y_train_gs`), manteniendo un conjunto completo (`X_train`, `X_test`) para evaluar el mejor modelo.
- La combinación de:
  - encoding de alta cardinalidad vía `TargetMeanEncoder`,  
  - OneHot solo para baja cardinalidad,  
  - y grids reducidos en número de combinaciones,  

permite aprovechar GPU en LightGBM (cuando está disponible) sin comprometer la memoria global del sistema.

---

## 6. Salidas generadas

Al ejecutar `train_credit_risk_models (Round 2).py` se crean en `6_MLOps/notebooks/model_outputs/`:

- `models_benchmark.csv`: resumen de F1 Train/Test y mejores hiperparámetros por modelo.
- Gráficas:
  - `benchmark_f1_train_test.jpg`
  - `roc_curve_best_model.jpg` (mejor modelo)
  - `pr_curve_best_model.jpg` (mejor modelo)
  - `roc_curve_all_models.jpg` (comparativa ROC)
  - `pr_curve_all_models.jpg` (comparativa Precision-Recall)
  - `feature_importance_permutation.jpg` (Top 20 features por permutation importance).
- CSV de importancia:
  - `feature_importance_permutation.csv`
- Informe global:
  - `model_report.md` con resumen ejecutivo, tabla de benchmark y referencias a las imágenes.

---

## 7. Próximos pasos sugeridos

1. Revisar `feature_importance_permutation.csv` para validar que las variables históricas y de perfil tienen importancia coherente con el dominio.
2. Ajustar, si es necesario, la lista de `vars_historicas` en `apply_cold_start_features` para incluir/excluir columnas relevantes.
3. Si se desea reintroducir CatBoost en futuras rondas, hacerlo **sin OneHotEncoder** (trabajando directamente con categóricas crudas) para evitar conversiones a matrices densas de alta dimensión.



