# Análisis de Resultados Round 6 – NO_HISTORY

**Comparativa Round 5 vs Round 6: Impacto del Ensemble (Voting soft)**

---

## Resumen Ejecutivo

Round 6 implementó **Ensemble (Voting soft)** con LogisticRegression + XGBoost + LightGBM para el modelo NO_HISTORY. Los resultados muestran:

- ✅ **LightGBM individual**: Mejora marginal en F1 Test (+0.0005) y AP (+0.0015)
- ⚠️ **Ensemble**: **NO mejoró** sobre LightGBM individual (F1 Test: 0.4380 vs 0.4832)
- ⚠️ **ROC AUC**: Ligera caída (-0.0045) en LightGBM

**Conclusión**: El Ensemble con pesos iguales no mejoró el rendimiento debido a que LogisticRegression tiene performance muy pobre y "arrastra" el ensemble hacia abajo.

---

## 1. Comparación de Métricas – Round 5 vs Round 6 NO_HISTORY

### LightGBM (mejor modelo individual)

| Métrica | Round 5 | Round 6 | Diferencia | Interpretación |
|---------|---------|---------|------------|----------------|
| **F1 Test** | 0.4827 | 0.4832 | **+0.0005** (+0.1%) | Mejora marginal, prácticamente idéntico |
| **ROC AUC** | 0.8098 | 0.8053 | **-0.0045** (-0.6%) | Ligera caída, no significativa |
| **PR AUC (AP)** | 0.3735 | 0.3750 | **+0.0015** (+0.4%) | Mejora ligera |

**Análisis**:
- La mejora en F1 y AP es **marginal** (<0.5%), prácticamente dentro del margen de error
- La ligera caída en ROC AUC sugiere que el modelo puede haber cambiado ligeramente por diferencias en el proceso de entrenamiento (submuestra diferente, random seeds, etc.)
- **En términos prácticos: LightGBM se mantiene estable** entre Round 5 y Round 6

### Ensemble (nuevo en Round 6)

| Métrica | LightGBM (mejor individual) | Ensemble | Diferencia | Interpretación |
|---------|----------------------------|----------|------------|----------------|
| **F1 Test** | 0.4832 | 0.4380 | **-0.0452** (-9.3%) | **Ensemble es PEOR** que LightGBM individual |
| **ROC AUC** | 0.8053 | (similar o peor) | - | Verificar en gráficas |
| **PR AUC (AP)** | 0.3750 | (similar o peor) | - | Verificar en gráficas |

**Análisis crítico**:
- ❌ **El Ensemble NO mejoró** sobre el mejor modelo individual
- ❌ **F1 Test del Ensemble (0.4380) es 9.3% peor** que LightGBM individual (0.4832)
- Esto es **contrario a lo esperado** en teoría de ensembles

---

## 2. Análisis de Por Qué el Ensemble No Mejoró

### 2.1. Performance Individual de Modelos Base

| Modelo | F1 Test | Contribución al Ensemble |
|--------|---------|-------------------------|
| **LogisticRegression** | 0.1349 | ⚠️ **MUY BAJA** (27% del F1 de LightGBM) |
| **XGBoost** | 0.4386 | ✅ Moderada (91% del F1 de LightGBM) |
| **LightGBM** | 0.4832 | ✅ **ALTA** (100%, mejor modelo) |

### 2.2. Problema del Ensemble con Pesos Iguales

**El Ensemble usa Voting soft con pesos iguales (1/3 cada modelo):**

```
Proba_Ensemble = (1/3) * Proba_LR + (1/3) * Proba_XGB + (1/3) * Proba_LGBM
```

**Problema identificado:**
1. **LogisticRegression tiene F1 muy bajo (0.1349)**, lo que indica que sus predicciones son **poco confiables**
2. Al promediar con pesos iguales, las **predicciones pobres de LR "arrastran" el ensemble hacia abajo**
3. **XGBoost (0.4386)** y **LightGBM (0.4832)** tienen performance similar, pero LR (0.1349) introduce **ruido significativo**

### 2.3. Teoría vs Práctica

**Teoría de Ensembles:**
- Ensembles mejoran cuando los modelos base tienen:
  - **Errores distintos** (diversidad)
  - **Performance similar** (todos aportan señal útil)
  
**Nuestro caso:**
- ✅ Hay diversidad (LR lineal vs XGB/LGBM no lineales)
- ❌ **NO hay performance similar**: LR tiene F1 ~27% de LightGBM
- ❌ **LR aporta más ruido que señal**, degradando el ensemble

---

## 3. Recomendaciones para Mejorar el Ensemble

### 3.1. Opción 1: Pesos Ajustados (Recomendado)

Ajustar pesos del ensemble para dar **más peso a modelos con mejor performance**:

```python
ensemble = VotingClassifier(
    estimators=[
        ("lr", lr_final),
        ("xgb", xgb_final),
        ("lgbm", lgbm_final),
    ],
    voting="soft",
    weights=[0.1, 0.45, 0.45],  # LR: 10%, XGB: 45%, LGBM: 45%
)
```

**Ventajas**:
- Reduce el impacto de LR (peso 0.1 vs 0.33)
- Mantiene diversidad aportada por XGB y LGBM
- Implementación simple

**Impacto esperado**:
- F1 Test: ~0.46-0.48 (cercano a LightGBM individual, posible mejora marginal)

### 3.2. Opción 2: Excluir LogisticRegression del Ensemble

Crear ensemble solo con XGBoost + LightGBM:

```python
ensemble = VotingClassifier(
    estimators=[
        ("xgb", xgb_final),
        ("lgbm", lgbm_final),
    ],
    voting="soft",
    weights=[0.5, 0.5],  # Pesos iguales entre XGB y LGBM
)
```

**Ventajas**:
- Elimina el "ruido" de LR completamente
- Ambos modelos tienen performance similar (F1 ~0.44-0.48)
- Mayor probabilidad de mejora sobre modelos individuales

**Impacto esperado**:
- F1 Test: ~0.46-0.49 (posible mejora de +2-3% sobre LightGBM individual)

### 3.3. Opción 3: Stacking en Lugar de Voting

Usar StackingClassifier con un meta-modelo (ej: LogisticRegression) entrenado sobre las predicciones de los modelos base:

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression as MetaModel

ensemble = StackingClassifier(
    estimators=[
        ("xgb", xgb_final),
        ("lgbm", lgbm_final),
    ],
    final_estimator=MetaModel(),
    cv=5
)
```

**Ventajas**:
- El meta-modelo aprende cómo combinar mejor las predicciones
- Puede capturar interacciones no lineales entre modelos
- Más flexible que voting con pesos fijos

**Desventajas**:
- Más complejo de implementar
- Requiere más tiempo de entrenamiento (cross-validation adicional)

**Impacto esperado**:
- F1 Test: ~0.47-0.50 (posible mejora de +3-5% sobre LightGBM individual)

---

## 4. Comparación con Round 5 (Baseline)

### Round 5 NO_HISTORY (baseline)

- LightGBM: F1 Test = **0.4827**, ROC AUC = **0.8098**, AP = **0.3735**

### Round 6 NO_HISTORY

- LightGBM: F1 Test = **0.4832** (+0.0005), ROC AUC = **0.8053** (-0.0045), AP = **0.3750** (+0.0015)
- Ensemble: F1 Test = **0.4380** (-0.0447 vs LightGBM Round 6)

**Conclusión sobre Round 6 vs Round 5:**
- ✅ **Mejora marginal** en F1 y AP para LightGBM individual (prácticamente estable)
- ❌ **Ensemble no aportó mejora** en Round 6 (es peor que LightGBM individual)
- 📊 **En términos de negocio**: Round 6 NO representa una mejora significativa sobre Round 5

---

## 5. Análisis del Ensemble en FULL vs NO_HISTORY

**Resultados del Ensemble en FULL (clientes con historial):**

- Ensemble: F1 Test = **0.9558**, ROC AUC = **0.9984**, PR AUC = **0.9734**
- LightGBM individual: F1 Test = **0.9547**

**Análisis**:
- ✅ En FULL, el Ensemble **SÍ mejoró** ligeramente sobre LightGBM individual (+0.0011 en F1)
- ✅ Esto sugiere que el ensemble funciona **cuando los modelos base tienen performance similar**
- ❌ En NO_HISTORY, el Ensemble no funciona porque LR tiene performance muy pobre

**Lección aprendida**:
- Ensembles funcionan mejor cuando todos los modelos base tienen **performance comparable**
- Incluir un modelo con performance muy baja (como LR en NO_HISTORY) **degrada el ensemble**

---

## 6. Recomendaciones Finales

### Para Round 7 (si procede)

**Opción A: Ensemble con pesos ajustados (más rápido)**
1. Implementar ensemble con pesos `[0.1, 0.45, 0.45]` (LR, XGB, LGBM)
2. Validar si mejora sobre LightGBM individual

**Opción B: Ensemble sin LR (más recomendado)**
1. Crear ensemble solo con XGBoost + LightGBM (pesos iguales)
2. Validar mejora sobre modelos individuales

**Opción C: Stacking (más complejo, mayor potencial)**
1. Implementar StackingClassifier con XGB + LGBM
2. Usar LogisticRegression como meta-modelo
3. Validar mejora sobre modelos individuales

### Recomendación Principal

🎯 **Implementar Opción B (Ensemble sin LR)**:
- Es la más simple después de pesaje
- Elimina el "ruido" de LR completamente
- Mayor probabilidad de mejora sobre LightGBM individual
- Si no mejora, considerar Opción C (Stacking)

### Si Ningún Ensemble Mejora

**Considerar otras mejoras:**
1. **Target Encoding con K-fold** (según análisis previo)
2. **Feature Engineering adicional** (nuevos ratios, interacciones)
3. **Optimización de hiperparámetros más agresiva** para LightGBM
4. **Ensembles más sofisticados** (boosting de ensembles)

---

## 7. Conclusiones

### Round 6 NO mejoró significativamente sobre Round 5

1. **LightGBM individual**: Mejora marginal (prácticamente estable)
2. **Ensemble con pesos iguales**: **NO mejoró**, es peor que LightGBM individual
3. **Causa raíz**: LogisticRegression tiene performance muy pobre (F1=0.1349) y "arrastra" el ensemble hacia abajo

### Lecciones Aprendidas

- ✅ Ensembles funcionan cuando todos los modelos base tienen **performance similar**
- ❌ Incluir un modelo con performance muy baja **degrada el ensemble**
- ✅ **Pesos ajustados** o **exclusión de modelos débiles** son necesarios para ensembles efectivos

### Próximos Pasos

1. **Implementar Round 7** con ensemble sin LR (XGB + LGBM) o con pesos ajustados
2. **O considerar Target Encoding** (Fase 2 del análisis de sugerencias)
3. **O continuar con feature engineering** si no se busca complejidad adicional

---

**Documento generado para**: FinanSmart-AI – Análisis Resultados Round 6  
**Fecha**: Post-entrenamiento Round 6  
**Autor**: Equipo de ML/AI – FinanSmart-AI


