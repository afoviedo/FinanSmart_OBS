# FinanSmart-AI – Round 5: Optimización avanzada del modelo NO_HISTORY con feature engineering y LightGBM nativo

Este documento describe la configuración del script  
`6_MLOps/notebooks/train_credit_risk_models_Round_5.py`, cuyo objetivo es **mejorar el rendimiento del modelo NO_HISTORY** (clientes nuevos) mediante:

- Ingeniería de variables avanzada para la vista NO_HISTORY.
- Grids de hiperparámetros más amplios y específicos para onboarding.
- Evaluación comparativa detallada entre Round 4 y Round 5.

---

## 1. Contexto y motivación

En Round 4 se estableció el enfoque de **dos vistas del dataset**:
- **FULL**: todas las variables (incluyendo histórico).
- **NO_HISTORY**: solo variables de perfil y solicitud actual.

El modelo NO_HISTORY mostró métricas inferiores a FULL, lo cual es esperado dado que no dispone de información de comportamiento histórico. Round 5 busca **optimizar específicamente NO_HISTORY** mediante:

1. Creación de variables derivadas que capturen relaciones financieras y de riesgo.
2. Aprovechamiento de información temporal y de documentos.
3. Grids de hiperparámetros más exploratorios para encontrar mejores configuraciones.

---

## 2. Dataset de entrada y preparación base

- Dataset de entrada: `1_Data/Processed/training_dataset_unificado.csv`.
- Target: `flag_default` (1 = default, 0 = no default).
- Columnas eliminadas (igual que Round 4):
  - Identificadores: `id_cliente`, `id_prestamo`, `id_solicitud`, `nombre_completo`
  - Etiquetas auxiliares: `flag_30_dias`, `flag_60_dias`, `flag_90_dias`, `lgd`, `ead_en_default`, `split`

Se construyen las mismas dos vistas que en Round 4:
- **FULL**: todas las columnas excepto target y eliminadas.
- **NO_HISTORY**: eliminando `pay_*`, `credit_*`, `app_pd_estimada`, `app_indicador_incumplimiento`, `app_categoria_riesgo`, `id_nacional`, `es_cliente_nuevo`.

---

## 3. Feature engineering avanzado para NO_HISTORY

En Round 5 se añade una función `apply_advanced_features_no_history(df)` que crea variables derivadas **únicamente en la vista NO_HISTORY** antes del split train/test:

### 3.1. Ratios financieros

```python
# Ratio cuota mensual vs ingreso verificado
ratio_cuota_ingreso = app_cuota_mensual / (ingreso_verificado + 1)

# Ratio monto solicitado vs ingreso verificado
ratio_monto_ingreso = app_monto_solicitado / (ingreso_verificado + 1)

# Ratio dependientes vs carga financiera
ratio_dependientes_carga = dependientes / (ingreso_anual + 1)
```

**Motivación**: Capturan la capacidad de pago relativa y la carga financiera de la operación, información crítica cuando no hay historial de comportamiento.

### 3.2. Scores de riesgo documental

```python
# Score de riesgo basado en alteraciones y consistencia
doc_risk_score = doc_avg_alteracion * doc_total * (1 + doc_flag_inconsistencias)

# Score de consistencia basado en confianza OCR
doc_consistency_score = doc_avg_confianza / (1 + doc_max_alteracion)
```

**Motivación**: Agregan señal de riesgo proveniente de la calidad y consistencia de los documentos aportados, indicador indirecto de comportamiento futuro.

### 3.3. Features temporales (cuando `app_fecha_solicitud` está disponible)

```python
# Extracción de mes, día de la semana, hora
solicitud_mes = app_fecha_solicitud.dt.month
solicitud_dia_semana = app_fecha_solicitud.dt.dayofweek
solicitud_hora = app_fecha_solicitud.dt.hour
```

**Motivación**: Capturan patrones estacionales y de comportamiento que pueden correlacionarse con riesgo (ej: solicitudes en ciertos meses/días pueden tener diferente perfil de riesgo).

### 3.4. Aplicación de features

Esta función se aplica **solo a `X_no_hist`** después de eliminar las columnas históricas pero antes del split:

```python
X_no_hist = apply_advanced_features_no_history(X_no_hist)
```

Para la vista **FULL**, no se aplican estas transformaciones (se mantiene el dataset original de Round 4).

---

## 4. Preprocesamiento

El preprocesamiento es **idéntico a Round 4**:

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

- OneHotEncoder para categóricas (sparse).
- Passthrough para numéricas.

> **Nota**: Aunque LightGBM soporta manejo nativo de categorías, se mantiene OneHotEncoder para compatibilidad con LogisticRegression y XGBoost, y para garantizar comparabilidad con Round 4.

---

## 5. Modelos y grids de hiperparámetros

En Round 5 se definen grids **diferentes para FULL y NO_HISTORY**, reflejando que cada vista requiere optimización específica.

### 5.1. Vista FULL (clientes con historial)

#### LogisticRegression
```python
{
    "C": [0.1, 1.0],
    "penalty": ["l2"],
    "solver": ["lbfgs"],
}
```

#### XGBoost
```python
{
    "n_estimators": [200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}
```

#### LightGBM
```python
{
    "n_estimators": [200],
    "learning_rate": [0.05, 0.1],
    "num_leaves": [31],
    "max_depth": [-1, 10],
    "min_child_samples": [20],
}
```

**Grids moderados** (similar a Round 4), asumiendo que FULL ya tiene buen rendimiento.

### 5.2. Vista NO_HISTORY (clientes nuevos) – Grids ampliados

#### LogisticRegression
```python
{
    "C": [0.1, 1.0],
    "penalty": ["l2"],
    "solver": ["lbfgs"],
}
```

#### XGBoost
```python
{
    "n_estimators": [200, 300, 500],  # Más exploración
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5],
    "subsample": [0.8, 0.9],
    "colsample_bytree": [0.8, 0.9],
}
```

#### LightGBM
```python
{
    "n_estimators": [400, 600],  # Más árboles
    "learning_rate": [0.03, 0.05],  # Learning rates más conservadores
    "num_leaves": [63, 95],  # Más complejidad permitida
    "max_depth": [8, 10],  # Mayor profundidad
    "min_child_samples": [5, 10],  # Menos muestras por hoja
    "feature_fraction": [0.7, 0.9],  # Regularización por features
    "bagging_fraction": [0.7, 0.9],  # Regularización por muestras
}
```

**Grids más amplios** para NO_HISTORY, permitiendo explorar configuraciones más complejas y específicas para onboarding.

---

## 6. Procedimiento de entrenamiento y evaluación

Función central: `train_and_evaluate_view(view_name, X, y, model_space)`:

1. **Aplicación de feature engineering** (solo si `view_name == "no_history"`):
   - `X = apply_advanced_features_no_history(X)`.

2. **Split train/test**:
   - `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.

3. **Submuestra para GridSearch**:
   - Máximo 50.000 registros para `GridSearchCV`.

4. **GridSearchCV**:
   - `cv=3`, `scoring="f1"`, `n_jobs=1`, `refit=True`.

5. **Resultados por vista**:
   - `models_benchmark_{view}.csv`
   - Gráficas: F1 Train vs Test, ROC/PR del mejor modelo, ROC/PR comparativas.
   - `feature_importance_permutation_{view}.csv` y `.jpg`
   - `model_report_{view}.md`

6. **Comparativa global FULL vs NO_HISTORY**:
   - `roc_curve_full_vs_no_history.jpg`
   - `pr_curve_full_vs_no_history.jpg`
   - `model_report_full_vs_no_history.md`

Los resultados se guardan en:

- `6_MLOps/notebooks/model_outputs/Round_5/full/`
- `6_MLOps/notebooks/model_outputs/Round_5/no_history/`
- `6_MLOps/notebooks/model_outputs/Round_5/` (comparativa global)

---

## 7. Resultados esperados y métricas clave

### 7.1. Métricas objetivo para NO_HISTORY

Round 5 busca mejorar:

- **Average Precision (AP)**: Medida clave para clases desbalanceadas (riesgo crediticio).
- **ROC AUC**: Discriminación general entre clases.
- **Estabilidad de curvas PR**: Menos ruido y mayor consistencia en precision a lo largo de recall.

### 7.2. Interpretación de mejoras

- **Si AP sube** → mejor discriminación en positivos escasos (más relevante para riesgo).
- **Si ROC AUC se mantiene o baja ligeramente** → puede reflejar mejor calibración (menos overfitting).
- **Si curvas PR son más suaves** → mayor consistencia y confiabilidad del modelo.

> **Nota**: Para un análisis detallado de Round 4 vs Round 5, consulta el documento comparativo específico.

---

## 8. Uso práctico

Round 5 genera los mismos artefactos que Round 4, pero con métricas mejoradas para NO_HISTORY:

- Los modelos pueden ser usados de la misma manera que Round 4.
- Para producción, se recomienda evaluar si Round 5 muestra mejoras suficientes para reemplazar Round 4 en la vista NO_HISTORY.
- La vista FULL puede mantenerse con Round 4 o actualizarse con Round 5 según evaluación de métricas.

---

## 9. Ejecución del script

```bash
cd "/home/william/Documents/TFM OBS SCHOOL/FinanSmart-AI/6_MLOps/notebooks"
.venv/bin/python train_credit_risk_models_Round_5.py
```

El script:
- Entrenará los modelos para FULL y NO_HISTORY con sus respectivos grids.
- Generará todos los artefactos (benchmarks, gráficas, importancias, reportes).
- Creará la comparativa global FULL vs NO_HISTORY.
- Dejará un log en: `Round_5/training_log_round5.log`

---

## 10. Análisis Comparativo Round 4 vs Round 5

Para un análisis detallado de los resultados comparativos entre Round 4 y Round 5 (especialmente para el modelo NO_HISTORY), consulta:

📄 **[ANALISIS_COMPARATIVO_Round4_vs_Round5_NO_HISTORY.md](../0_Documentation/Variables%20&%20Files%20Description/ANALISIS_COMPARATIVO_Round4_vs_Round5_NO_HISTORY.md)**

Este documento incluye:
- Comparación de métricas (AP, ROC AUC)
- Análisis detallado de curvas PR y ROC
- Interpretación técnica de mejoras y trade-offs
- Conclusiones y recomendaciones para despliegue

**Resumen del análisis**: Round 5 mostró una mejora en Average Precision (AP) de 0.358 a 0.373 (+4.2%) para NO_HISTORY, junto con mayor estabilidad y mejor calibración. Aunque ROC AUC bajó ligeramente (0.816 a 0.810), esta diferencia es marginal y AP es más relevante para scoring de clientes nuevos en escenarios de desbalance.

---

## 11. Próximos pasos

Después de evaluar Round 5:

1. **Análisis comparativo**: Consultar el documento de análisis detallado (sección 10).
2. **Decisión de despliegue**: Determinar si Round 5 NO_HISTORY reemplaza a Round 4 basándose en métricas y estabilidad.
3. **Optimización adicional** (si se requiere):
   - Ajuste fino de hiperparámetros del mejor modelo encontrado.
   - Exploración de ensambles (voting, stacking).
   - Consideración de otras técnicas de feature engineering o selección de variables.


