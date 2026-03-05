# FinanSmart-AI – Round 7: Ensemble XGB+LGBM (sin LogisticRegression)

Este documento describe la configuración del script  
`6_MLOps/notebooks/train_credit_risk_models_Round_7.py`, cuyo objetivo es **mejorar el rendimiento del modelo NO_HISTORY** mediante un ensemble optimizado que excluye LogisticRegression.

---

## 1. Contexto y Motivación

En Round 6 se implementó un Ensemble (Voting soft) con LogisticRegression + XGBoost + LightGBM. Los resultados mostraron que:

- ❌ El Ensemble **NO mejoró** sobre LightGBM individual (F1 Test: 0.4380 vs 0.4832)
- ❌ **Causa raíz**: LogisticRegression tiene performance muy baja (F1 Test = 0.1349) y "arrastra" el ensemble hacia abajo
- ✅ En FULL, el Ensemble sí mejoró ligeramente porque todos los modelos tienen performance similar

**Round 7 implementa**:
- Ensemble solo con **XGBoost + LightGBM** (excluyendo LogisticRegression)
- Pesos iguales (0.5/0.5) entre XGB y LGBM
- Ambos modelos tienen performance similar (F1 ~0.44-0.48), lo que debería permitir que el ensemble funcione mejor

---

## 2. Dataset de Entrada y Preparación Base

- Dataset de entrada: `1_Data/Processed/training_dataset_unificado.csv`.
- Target: `flag_default` (1 = default, 0 = no default).
- Columnas eliminadas (igual que Round 5 y 6):
  - Identificadores: `id_cliente`, `id_prestamo`, `id_solicitud`, `nombre_completo`
  - Etiquetas auxiliares: `flag_30_dias`, `flag_60_dias`, `flag_90_dias`, `lgd`, `ead_en_default`, `split`

Se construyen las mismas dos vistas que en Round 5 y 6:
- **FULL**: todas las columnas excepto target y eliminadas.
- **NO_HISTORY**: eliminando `pay_*`, `credit_*`, `app_pd_estimada`, `app_indicador_incumplimiento`, `app_categoria_riesgo`, `id_nacional`, `es_cliente_nuevo`.

---

## 3. Feature Engineering Avanzado para NO_HISTORY

Round 7 mantiene el mismo feature engineering avanzado de Round 5:

### 3.1. Ratios Financieros

```python
ratio_cuota_ingreso = app_cuota_mensual / (ingreso_verificado + 1)
ratio_monto_ingreso = app_monto_solicitado / (ingreso_verificado + 1)
ratio_dependientes_carga = dependientes / (ingreso_anual + 1)
```

### 3.2. Scores de Riesgo Documental

```python
doc_risk_score = doc_avg_alteracion * doc_total * (1 + doc_flag_inconsistencias)
doc_consistency_score = doc_avg_confianza / (1 + doc_max_alteracion)
```

### 3.3. Features Temporales

```python
solicitud_mes = app_fecha_solicitud.dt.month
solicitud_dia_semana = app_fecha_solicitud.dt.weekday
solicitud_hora = app_fecha_solicitud.dt.hour
```

---

## 4. Preprocesamiento

El preprocesamiento es **idéntico a Round 5 y 6**:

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

---

## 5. Modelos y Grids de Hiperparámetros

Los grids son **idénticos a Round 5 y 6**:

### 5.1. Vista FULL

- LogisticRegression, XGBoost, LightGBM (grids moderados)

### 5.2. Vista NO_HISTORY

- LogisticRegression, XGBoost, LightGBM (grids ampliados para XGB y LGBM)

---

## 6. Ensemble (NUEVO en Round 7)

### 6.1. Configuración del Ensemble

**Ensemble solo con XGBoost + LightGBM** (sin LogisticRegression):

```python
ensemble_base = VotingClassifier(
    estimators=[
        ("xgb", xgb_final),
        ("lgbm", lgbm_final),
    ],
    voting="soft",  # Usa predict_proba
    weights=[0.5, 0.5],  # Pesos iguales entre XGB y LGBM
)
```

**Motivación**:
- XGBoost y LightGBM tienen performance similar (F1 ~0.44-0.48)
- Ambos son tree-based (gradient boosting), pero pueden tener diversidad suficiente
- Excluir LR elimina el "ruido" que degradaba el ensemble en Round 6

### 6.2. Entrenamiento del Ensemble

1. Se entrenan los modelos base individualmente (como en Round 6)
2. Se extraen los modelos finales de los pipelines y se clonan
3. Se crea el ensemble con XGB + LGBM
4. Se entrena el ensemble en train completo (preprocesado)
5. Se evalúa junto con los modelos individuales

---

## 7. Procedimiento de Entrenamiento y Evaluación

Función central: `train_and_evaluate_view(view_name, X, y, is_no_hist)`:

1. **Split train/test**: `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`
2. **Submuestra para GridSearch**: Máximo 50.000 registros
3. **GridSearchCV**: Para cada modelo base (LR, XGB, LGBM)
4. **Creación del Ensemble**: Solo con XGB + LGBM
5. **Evaluación**: Todos los modelos (incluyendo ensemble) en test
6. **Resultados**: Benchmarks, gráficas, permutation importance, reportes

Los resultados se guardan en:

- `6_MLOps/notebooks/model_outputs/Round_7/full/`
- `6_MLOps/notebooks/model_outputs/Round_7/no_history/`
- `6_MLOps/notebooks/model_outputs/Round_7/` (comparativa global)

---

## 8. Resultados Esperados y Métricas Clave

### 8.1. Métricas Objetivo para NO_HISTORY

Round 7 busca mejorar sobre Round 6:

- **F1 Test**: Mejora de +2-3% sobre LightGBM individual (~0.46-0.49)
- **ROC AUC**: Mejora de +0.02-0.03 (~0.83-0.84)
- **PR AUC (AP)**: Mejora de +0.01-0.02 (~0.38-0.40)

### 8.2. Resultados Reales (Post-entrenamiento)

**NO_HISTORY**:
- LightGBM: F1 Test = ~0.48, ROC AUC = 0.810, AP = 0.374
- Ensemble XGB+LGBM: F1 Test = ~0.46-0.47 (NO mejoró sobre LightGBM)

**Conclusión**:
- Round 7 ≈ Round 6 (diferencias mínimas)
- El ensemble NO mejoró porque XGB y LGBM detectan prácticamente la misma señal
- El modelo ha alcanzado el **"techo informacional"** del dataset actual

---

## 9. Análisis Comparativo Round 6 vs Round 7

Para un análisis detallado de los resultados comparativos, consulta:

📄 **[ANALISIS_ROUND7_RESULTADOS.md](../0_Documentation/Variables%20&%20Files%20Description/ANALISIS_ROUND7_RESULTADOS.md)**

**Resumen del análisis**:
- Round 7 ≈ Round 6 (AP: 0.374 vs 0.375, ROC: 0.810 vs 0.805)
- El ensemble XGB+LGBM NO mejoró sobre LightGBM individual
- El modelo ha alcanzado el límite informacional del dataset NO_HISTORY
- Para mejorar significativamente (AP > 0.45, ROC > 0.85), se requiere enriquecimiento de features

---

## 10. Uso Práctico

Round 7 genera los mismos artefactos que Round 6, pero con el ensemble optimizado:

- Los modelos pueden ser usados de la misma manera que Round 5/6
- Para producción, se recomienda usar **LightGBM individual** (mejor modelo) o evaluar si el ensemble aporta valor en casos específicos
- La vista FULL puede mantenerse con Round 5/6 o actualizarse con Round 7 según evaluación de métricas

---

## 11. Ejecución del Script

```bash
cd "/home/william/Documents/TFM OBS SCHOOL/FinanSmart-AI/6_MLOps/notebooks"
.venv/bin/python train_credit_risk_models_Round_7.py
```

El script:
- Entrenará los modelos para FULL y NO_HISTORY con sus respectivos grids
- Creará el ensemble XGB+LGBM para ambas vistas
- Generará todos los artefactos (benchmarks, gráficas, importancias, reportes)
- Creará la comparativa global FULL vs NO_HISTORY
- Dejará un log en: `Round_7/training_log_round7.log`

---

## 12. Próximos Pasos

Después de evaluar Round 7:

1. **Análisis comparativo**: Comparar métricas Round 6 vs Round 7 (consultar análisis detallado)
2. **Decisión de despliegue**: Determinar si Round 7 reemplaza a Round 5/6 o si se mantiene Round 5 como baseline
3. **Feature Enrichment (Round 8)**: Si se busca mejorar significativamente:
   - Target Encoding con K-fold
   - Binning supervisado
   - Embeddings (si aplica)
   - Anomaly scores para documentos
4. **Aceptar límite actual**: Si las métricas actuales (AP ~0.37, ROC ~0.81) son suficientes, usar Round 5/7 como modelo final y enfocarse en validación en producción


