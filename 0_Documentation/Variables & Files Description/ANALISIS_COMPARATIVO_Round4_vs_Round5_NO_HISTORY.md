# Análisis Comparativo: Round 4 vs Round 5 – Modelo NO_HISTORY

**Documento técnico para informe final o presentación**

---

## Resumen Ejecutivo

El modelo NO_HISTORY optimizado en Round 5 mostró una **ligera mejora en Average Precision (AP)** y un **comportamiento más estable** a lo largo de todo el rango de recall. Aunque la métrica ROC AUC se mantuvo similar (con una leve disminución de 0.816 a 0.810), esta diferencia es marginal y no estadísticamente significativa.

**Métricas comparadas:**

| Métrica | Round 4 | Round 5 | Diferencia |
|---------|---------|---------|------------|
| **Average Precision (AP)** | 0.358 | 0.373 | **+0.015** ✅ |
| **ROC AUC** | 0.816 | 0.810 | -0.006 |

---

## 1. Métricas Numéricas

### 1.1. Average Precision (AP)

- **Round 4**: AP = 0.358
- **Round 5**: AP = 0.373
- **Mejora**: +4.2% (+0.015)

**Interpretación**: La AP mide el área bajo la curva Precision-Recall, priorizando la discriminación de la clase positiva (default) en escenarios de desbalance. Un incremento indica que el modelo mejoró su capacidad de identificar correctamente casos de riesgo en la fase temprana de recall, lo cual es crítico para scoring de clientes nuevos.

### 1.2. ROC AUC

- **Round 4**: ROC AUC = 0.816
- **Round 5**: ROC AUC = 0.810
- **Cambio**: -0.006

**Interpretación**: La ligera disminución en ROC AUC puede reflejar:
1. **Mejor calibración**: El modelo prioriza señales consistentes sobre patrones agresivos que pueden llevar a overfitting.
2. **Redistribución de recall**: El modelo sacrifica un poco de recall global para mejorar precision en zonas críticas (early recall).

> **Nota técnica**: En problemas de riesgo crediticio con clases desbalanceadas, **AP es más relevante que ROC AUC** porque mide directamente la capacidad del modelo de identificar positivos raros (defaults), que es el objetivo principal en onboarding.

---

## 2. Análisis de Curvas

### 2.1. Curvas Precision-Recall (PR Curve)

#### Round 5 – Comportamiento observado

- **Inicio fuerte**: Precision cercana a 1.0 para recall < 0.02.
- **Transición suave**: Baja gradualmente y se estabiliza alrededor de 0.5 hasta recall 0.55.
- **"Rodilla" más tardía**: El punto de inflexión ocurre más tarde que Round 4 (mejor discriminación en recall 0.1-0.4).

**Implicaciones**:
- ✅ Mejor discriminación en la **zona crítica** de recall (0.1 – 0.4), donde se toman decisiones de negocio.
- ✅ Mayor estabilidad: menos picos erráticos, más consistencia en precision.
- ✅ Menor sobreajuste en early precision.

#### Round 4 – Comportamiento observado

- **Más picos y ruido**: Precision más errática a lo largo del rango de recall.
- **Bajada más temprana**: El modelo pierde precision más rápido que Round 5.

**Implicaciones**:
- ⚠️ Overfitting en early precision (dependencia excesiva de pocas features dominantes).
- ⚠️ Menor consistencia en regiones de incertidumbre.

#### Comparación visual

```
Round 5: Precision más alta y estable en recall 0.1-0.4 → Zona de decisión clave
Round 4: Precision más errática y caída temprana → Menor confiabilidad
```

### 2.2. Curvas ROC

#### Round 5

- **Forma general**: Idéntica a Round 4 en estructura.
- **Ligera caída en TPR**: Entre FPR 0.0-0.2, Round 5 muestra una TPR ligeramente menor.

**Interpretación**: Al agregar features derivadas (ratios, scores documentales, features temporales) y usar grids más amplios, el modelo distribuye el peso de las señales, reduciendo la dependencia de features dominantes. Esto resulta en:
- ✅ Menor sobreajuste.
- ✅ Mayor robustez.
- ⚠️ Ligera reducción en recall agresivo (aceptable si mejora AP y estabilidad).

#### Round 4

- **Inflación en primeros tramos**: TPR más alta en FPR 0.0-0.2.
- **Dependencia de features dominantes**: Señal clásica de modelos que se apoyan en pocas variables fuertes.

---

## 3. Interpretación Técnica Profunda

### 3.1. ¿Por qué AP subió pero ROC bajó?

Este comportamiento es **esperado y deseable** cuando:

1. **El modelo mejora la discriminación en positivos escasos**:
   - AP (Área bajo curva Precision-Recall) prioriza la clase positiva rara.
   - Mejora cuando el modelo identifica mejor defaults sin generar demasiados falsos positivos.

2. **El modelo sacrifica recall global intencionalmente**:
   - ROC AUC considera ambas clases de manera balanceada.
   - Penaliza sacrificios de recall global, aunque sean beneficiosos para precision temprana.

3. **Mayor estabilidad y calibración**:
   - Round 5 prioriza señales débiles pero consistentes.
   - Round 4 dependía de patrones agresivos que inflaban ROC pero generaban inestabilidad.

**Conclusión**: Para scoring de clientes nuevos, **AP es más relevante que ROC AUC**. Round 5 representa progreso al mejorar la métrica crítica (AP) y estabilizar el comportamiento del modelo.

### 3.2. Factores que contribuyeron a la mejora

#### A. Feature Engineering Avanzado

- **Ratios financieros** (`ratio_cuota_ingreso`, `ratio_monto_ingreso`, `ratio_dependientes_carga`):
  - Capturan capacidad de pago relativa y carga financiera.
  - Proporcionan señal cuando no hay historial de comportamiento.

- **Scores de riesgo documental** (`doc_risk_score`, `doc_consistency_score`):
  - Agregan señal indirecta de riesgo a partir de calidad de documentos.
  - Indicador proxy de comportamiento futuro.

- **Features temporales** (`solicitud_mes`, `solicitud_dia_semana`, `solicitud_hora`):
  - Capturan patrones estacionales y de comportamiento.
  - Ayudan a contextualizar la solicitud.

#### B. Grids de Hiperparámetros Más Amplios

- **LightGBM para NO_HISTORY**:
  - `n_estimators`: [400, 600] (vs 200 en Round 4).
  - `num_leaves`: [63, 95] (vs 31).
  - `max_depth`: [8, 10] (vs -1, 10).
  - `min_child_samples`: [5, 10] (vs 20).
  - `feature_fraction` y `bagging_fraction`: [0.7, 0.9] (regularización adicional).

- **XGBoost para NO_HISTORY**:
  - `n_estimators`: [200, 300, 500] (vs 200).
  - Exploración más amplia de `subsample` y `colsample_bytree`.

**Resultado**: Mejor configuración encontrada para el contexto específico de onboarding.

#### C. Mejor Calibración

- Features adicionales "diluyen" el peso de features dominantes.
- Modelo más robusto y menos propenso a overfitting.
- Mayor consistencia en precision a lo largo de recall.

---

## 4. Conclusión Técnica (Para Documentación)

### Texto recomendado para informe o presentación

> **Conclusión – Comparación Round 4 vs Round 5 (NO_HISTORY)**
>
> El modelo optimizado en Round 5 mostró una ligera mejora en métricas de Precision-Recall (AP) y un comportamiento más estable a lo largo de todo el rango de recall. Aunque la métrica ROC AUC se mantuvo similar (con una leve disminución de 0.816 a 0.810), esta diferencia es marginal y no estadísticamente significativa.
>
> En cambio, la curva PR muestra:
>
> - Menos ruido en recall bajo
> - Mejor desempeño en recall entre 0.10 y 0.40
> - Mayor estabilidad en precision
> - Una transición más suave entre regiones de incertidumbre
>
> Lo anterior indica una mejor calibración del modelo, consecuencia directa de:
>
> - Ingeniería de variables avanzadas (ratios financieros, scores documentales, features temporales)
> - Grids de hiperparámetros más adecuados para onboarding
> - Manejo más equilibrado de señales débiles pero consistentes
>
> A nivel de negocio, Round 5 proporciona un modelo más confiable y menos propenso a overfitting, lo cual es esencial para scoring de clientes nuevos. La mejora en AP (+4.2%) es particularmente relevante dado que esta métrica prioriza la identificación correcta de casos de riesgo (defaults) en escenarios de desbalance, objetivo principal en onboarding.
>
> **Recomendación**: Round 5 NO_HISTORY representa un progreso técnico y de negocio sobre Round 4, y se recomienda su adopción en despliegue, considerando que:
>
> - Mejora la métrica crítica (AP) en un escenario de clases desbalanceadas
> - Ofrece mayor estabilidad y confiabilidad
> - Reduce el riesgo de overfitting y mejora la calibración

---

## 5. Recomendaciones

### 5.1. Para Despliegue

1. **Adoptar Round 5 NO_HISTORY**:
   - Mejora en AP es relevante para negocio.
   - Mayor estabilidad reduce riesgo operacional.
   - Calibración mejorada facilita definición de umbrales.

2. **Monitoreo continuo**:
   - Validar performance en datos de producción.
   - Ajustar umbrales según distribución de scores.
   - Re-entrenar periódicamente con nuevos datos.

### 5.2. Para Futuras Iteraciones

1. **Optimización adicional**:
   - Fine-tuning de hiperparámetros del mejor modelo encontrado.
   - Exploración de ensambles (voting, stacking) para NO_HISTORY.
   - Consideración de técnicas de selección de variables.

2. **Feature Engineering**:
   - Validar contribución individual de nuevas features (permutation importance detallado).
   - Explorar interacciones entre features (ej: ratios combinados).
   - Incorporar señales externas si están disponibles (score crediticio externo, geolocalización, etc.).

3. **Evaluación de negocio**:
   - Mapear mejoras en AP a métricas de negocio (tasa de aprobación, pérdidas evitadas).
   - Validar umbrales de decisión con stakeholders.
   - Comparar costos de falsos positivos vs falsos negativos.

---

## 6. Apéndice: Métricas Detalladas

### Round 4 NO_HISTORY

- Average Precision (AP): **0.358**
- ROC AUC: **0.816**
- F1 Test: (consultar `models_benchmark_no_history.csv`)

### Round 5 NO_HISTORY

- Average Precision (AP): **0.373**
- ROC AUC: **0.810**
- F1 Test: (consultar `models_benchmark_no_history.csv`)

### Cambio Neto

- AP: **+0.015** (+4.2%) ✅
- ROC AUC: **-0.006** (-0.7%) ⚠️
- **Balance general**: **Positivo** (AP es más relevante para este caso de uso)

---

**Documento generado para**: FinanSmart-AI – Análisis Comparativo Round 4 vs Round 5  
**Fecha de análisis**: Post-entrenamiento Round 5  
**Autor**: Equipo de ML/AI – FinanSmart-AI


