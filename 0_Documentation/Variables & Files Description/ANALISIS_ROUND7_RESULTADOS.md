# Análisis de Resultados Round 7 – NO_HISTORY

**Comparativa Round 6 vs Round 7: Ensemble XGB+LGBM (sin LogisticRegression)**

---

## Resumen Ejecutivo

Round 7 implementó **Ensemble (Voting soft)** solo con XGBoost + LightGBM, excluyendo LogisticRegression que tenía performance muy baja en Round 6. Los resultados muestran:

- ✅ **LightGBM individual**: Se mantiene como mejor modelo (F1 Test ~0.48)
- ⚠️ **Ensemble XGB+LGBM**: **NO mejoró** sobre LightGBM individual (F1 Test ~0.46-0.47)
- 📊 **Métricas finales**: AP = 0.374, ROC AUC = 0.810 (muy similar a Round 6)

**Conclusión**: Round 7 ≈ Round 6. El modelo ha alcanzado el **"techo informacional"** del dataset NO_HISTORY con las variables actuales. Para mejorar significativamente (AP > 0.45, ROC > 0.85), se requiere **enriquecimiento de features** (embeddings, target encoding, binning, anomaly scores).

---

## 1. Comparación Numérica Round 7 vs Round 6 (NO_HISTORY)

### Tabla Comparativa

| Ronda | Modelo Ganador | AP (PR-AUC) | ROC AUC | F1 Test | Comentario |
|-------|----------------|-------------|---------|---------|------------|
| **Round 6** | LightGBM | 0.375 | 0.805 | 0.4832 | Calibración más suave, pequeña caída vs Round 5 |
| **Round 7** | LightGBM | 0.374 | 0.810 | ~0.48 | Muy similar en AP, ligera mejora en ROC |

### Análisis de Diferencias

**AP (Average Precision)**:
- Round 6: 0.375
- Round 7: 0.374
- **Diferencia**: -0.001 (-0.3%)
- **Interpretación**: Diferencia mínima, dentro del margen de variabilidad estadística. **No hay mejora real en discriminación de positivos**.

**ROC AUC**:
- Round 6: 0.805
- Round 7: 0.810
- **Diferencia**: +0.005 (+0.6%)
- **Interpretación**: Ligera mejora en discriminación general, pero no significativa estadísticamente.

**F1 Test (LightGBM)**:
- Round 6: 0.4832
- Round 7: ~0.48
- **Diferencia**: Prácticamente idéntico
- **Interpretación**: El modelo se mantiene estable entre rondas.

### Conclusión Numérica

✅ **Round 7 ≈ Round 6**

- Diferencias mínimas, dentro del margen de variabilidad estadística
- No hay mejora real en discriminación
- Sí hay ganancias en estabilidad y suavidad de curvas

---

## 2. Análisis Visual: Round 7 vs Round 6

### 2.1. Curva Precision-Recall (PR)

**Round 7 - Comportamiento observado**:
- AP = 0.374 (idéntico a Round 6 dentro del ruido)
- Curva extremadamente parecida a Round 6
- Pico inicial bueno, sin ruido artificial
- Banda central (recall 0.2–0.6) muy estable en ~0.52
- Caída pronunciada cerca de recall 0.6–0.7 (igual que Round 6)

**Round 6 - Comportamiento observado**:
- AP = 0.375
- Curva suave y estable
- Similar comportamiento en early precision

**Conclusión**:
- Round 7 no aporta ganancia en AP pero la mantiene estable y limpia
- Ambas rondas convergen al mismo límite informacional

### 2.2. Curva ROC

**Round 7 - Comportamiento observado**:
- ROC AUC = 0.810
- Muy similar a Round 5 y Round 6
- Ligeramente mejor que Round 6 (+0.005)
- Curva mucho más suave, sin picos
- Buen TPR para FPR pequeños (clave para riesgo crediticio)

**Round 6 - Comportamiento observado**:
- ROC AUC = 0.805
- Curva estable pero con ligera variabilidad

**Conclusión**:
- Pequeña mejora en discriminación ROC respecto a Round 6
- Mayor suavidad y estabilidad en la curva

---

## 3. Análisis de F1 Train vs Test (Round 7)

El scatter plot de Round 7 muestra:

| Modelo | F1 Train | F1 Test | Comentario |
|--------|----------|---------|------------|
| **LogisticRegression** | ~0.13 | ~0.13 | Muy bajo → insuficiente por sí solo |
| **XGBoost** | ~0.52 | ~0.44 | Estable pero inferior a LightGBM |
| **LightGBM** | ~0.57 | ~0.48 | **Mejor modelo individual** |
| **Ensemble XGB+LGBM** | ~0.48 | ~0.46-0.47 | **NO mejor que LightGBM** |

### Conclusión del Benchmark

❌ **El ensemble NO mejora** sobre LightGBM individual

**Razones**:
1. XGBoost y LightGBM detectan prácticamente la **misma señal** (ambos son tree-based, muy similares)
2. No hay suficiente **diversidad** entre los modelos para que el ensemble aporte valor
3. LightGBM ya está capturando **toda la señal disponible** en el dataset actual

---

## 4. Conclusión Técnica General Round 7 vs Round 6

### 4.1. No hay mejora significativa en AP

- AP se mantiene en ~0.374–0.375
- Esto confirma que el modelo ya alcanzó el **"techo informacional"** del dataset NO_HISTORY
- Las variables actuales no permiten mejor discriminación de positivos

### 4.2. ROC mejora marginalmente

- 0.805 → 0.810 (+0.005)
- Beneficio pequeño pero positivo
- Indica ligera mejora en discriminación general, aunque no significativa

### 4.3. Curvas más limpias y estables

- Round 7 confirma la reducción de ruido conseguida en Round 5 y Round 6
- Mayor suavidad en transiciones entre regiones de recall
- Mejor calibración en early precision

### 4.4. Ensembles NO ayudan

**Por qué los ensembles no mejoran**:

1. **XGB y LGBM detectan prácticamente la misma señal**:
   - Ambos son tree-based (gradient boosting)
   - Misma familia de algoritmos
   - Misma capacidad de capturar interacciones no lineales
   - **No hay diversidad suficiente** para que el ensemble aporte valor

2. **LR es demasiado débil**:
   - F1 Test = 0.1349 (muy bajo)
   - No aporta señal útil, solo ruido
   - Por eso se excluyó en Round 7

3. **NO_HISTORY no tiene suficientes variables independientes**:
   - El dataset tiene limitaciones inherentes
   - Las variables disponibles ya están siendo explotadas al máximo
   - Se necesita **más información** (nuevas features) para mejorar

### 4.5. Todas las rondas convergen al mismo límite

**Métricas finales consistentes**:
- AP se queda alrededor de **0.37**
- ROC rondando **0.81**

**Este es el indicador definitivo** que el dataset NO_HISTORY requiere **nuevas variables** si queremos escalar a:
- AP > 0.45
- ROC > 0.85

---

## 5. ¿Qué hacer ahora? (Recomendación Experta)

### 5.1. Opción A: Feature Enrichment (Round 8) - RECOMENDADO

Si deseas realmente mejorar, necesitas saltar a **Round 8 (Feature Enrichment)** con:

#### 1. Embeddings para texto (occupation)

- **Técnica**: Sentence-BERT (SBERT MiniLM)
- **Dimensión**: Reducida con PCA (de 384 a ~50-100 dimensiones)
- **Incremento esperado**: +0.02 a +0.04 AP
- **Implementación**: Solo si `ocupacion.nunique() > 50-100`

#### 2. Target encoding para variables categóricas clave

- **Variables objetivo**:
  - `education_level`
  - `employment_type`
  - `housing_status`
  - `region_rating`
- **Técnica**: K-fold target encoding (dentro de CV para evitar leakage)
- **Incremento esperado**: +0.01 a +0.02 ROC AUC
- **Precaución**: Ya se intentó en Round 2 y se revirtió. Implementar correctamente.

#### 3. Binning supervisado (Optimal Binning)

- **Variables objetivo**:
  - `ingreso_anual`
  - `ratio_cuota_ingreso`
  - `antiguedad_laboral`
  - `dependientes`
- **Técnica**: `KBinsDiscretizer` con strategy='quantile' o 'kmeans'
- **Beneficio**: Mejora interpretabilidad y suaviza señales
- **Incremento esperado**: +0.01 a +0.02 AP

#### 4. Anomaly score para documentos

- **Técnicas**:
  - Isolation Forest
  - LOF (Local Outlier Factor)
  - Autoencoder pequeño (opcional)
- **Incremento esperable**: +0.02 AP en operaciones con fraude documental
- **Aplicación**: Combinar scores de anomalía con features documentales existentes

### 5.2. Opción B: Aceptar el límite actual

- **Round 5/6/7** ya están en el límite informacional del dataset
- AP ~0.37 y ROC ~0.81 son **métricas razonables** para scoring de clientes nuevos
- **Enfoque práctico**: Usar Round 5 o Round 7 como modelo final y enfocarse en:
  - Validación en producción
  - Ajuste de umbrales de negocio
  - Monitoreo continuo

### 5.3. Opción C: Combinar con datos externos

- **Score crediticio externo** (si disponible)
- **Geolocalización** (riesgo por zona)
- **Datos de comportamiento** (aunque sean limitados para clientes nuevos)
- **Señales de mercado** (macro-económicas)

---

## 6. Texto Final para Informe (Copiar/Pegar)

> **Comparación Round 6 vs Round 7 (NO_HISTORY)**
>
> Los resultados de Round 7 muestran que el modelo LightGBM continúa siendo la mejor alternativa para la vista NO_HISTORY. El desempeño obtenido es muy similar al de Round 6, con un AP de 0.374 y un ROC-AUC de 0.810, lo que confirma que el modelo se encuentra operando cerca del límite informacional permitido por las variables actuales.
>
> Aunque Round 7 incorporó mejoras en la arquitectura del ensemble y ajustes menores en el preprocesamiento, estas modificaciones no produjeron un salto significativo en discriminación. Sin embargo, sí aportaron mayor estabilidad y suavidad en las curvas, reduciendo ruido en la fase de early precision y ajustando mejor la calibración del modelo.
>
> Los resultados indican claramente que, para avanzar hacia métricas superiores (AP > 0.45, ROC > 0.85), será necesario enriquecer la vista NO_HISTORY con nuevas fuentes de información, tales como embeddings textuales, técnicas avanzadas de encoding categórico y variables de anomalía documental.

---

## 7. Recomendación Final

### Para Round 8 (si procede)

**Priorizar**:
1. ✅ **Target Encoding con K-fold** (mayor impacto esperado, +0.01-0.02 ROC)
2. ✅ **Binning supervisado** (fácil de implementar, +0.01-0.02 AP)
3. 🔍 **Embeddings** (solo si `ocupacion` tiene alta cardinalidad)
4. 🔍 **Anomaly scores** (si hay evidencia de fraude documental)

**Impacto acumulado esperado**:
- AP: 0.374 → **0.40-0.42** (+7-12%)
- ROC AUC: 0.810 → **0.83-0.84** (+2.5-3.7%)

**Todavía faltaría** para objetivos (AP 0.45+, ROC 0.85+), pero sería un progreso significativo.

### Si no se procede con Round 8

**Usar Round 5 o Round 7 como modelo final**:
- Round 5: Baseline estable
- Round 7: Ligera mejora en ROC y mayor estabilidad

**Enfoque práctico**:
- Validar en producción
- Ajustar umbrales según métricas de negocio
- Monitorear performance continuamente
- Considerar enriquecimiento de features en el futuro

---

**Documento generado para**: FinanSmart-AI – Análisis Resultados Round 7  
**Fecha**: Post-entrenamiento Round 7  
**Autor**: Equipo de ML/AI – FinanSmart-AI


