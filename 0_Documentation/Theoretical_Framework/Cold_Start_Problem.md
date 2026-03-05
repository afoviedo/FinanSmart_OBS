# 📘 Manejo del Problema de *Cold Start* en Modelos de Riesgo Crediticio

En el desarrollo del sistema de scoring de riesgo crediticio para FinanSmart-AI se identificó una situación habitual en proyectos de analítica financiera: la presencia de un conjunto significativo de variables históricas que aportan gran poder predictivo para clientes existentes, pero que no están disponibles cuando se evalúan clientes nuevos. Este escenario se conoce como **Cold Start Problem** y debe ser tratado explícitamente en la arquitectura del modelo para garantizar resultados coherentes y justos.

---

## 🧩 1. ¿Por qué ocurre el *Cold Start*?

Los modelos utilizados (LightGBM, XGBoost, RandomForest, entre otros) determinaron que las variables con mayor importancia corresponden al comportamiento histórico del cliente, tales como:

- días de mora en distintos períodos  
- número de atrasos previos  
- ratios de pago  
- antigüedad de la cuenta  
- historial de comportamiento mensual  
- métricas de cumplimiento y puntualidad  

Este tipo de variables es extremadamente valioso para predecir el riesgo futuro.  
Sin embargo, **los clientes nuevos no poseen ninguno de estos datos**, lo que genera:

1. **Ausencia total de atributos históricos.**  
2. **Riesgo de interpretaciones erróneas por parte del modelo**, ya que los valores nulos pueden parecer comportamiento riesgoso.  
3. **Inestabilidad en el score** para nuevos solicitantes si no se diseña una estrategia adecuada.

---

## 🏦 2. Enfoques utilizados en la industria para resolver *Cold Start*

Existen tres estrategias comunes en instituciones financieras, fintechs y empresas que otorgan líneas de crédito:

---

### **A. Arquitectura de modelos duales**

Consiste en entrenar dos modelos independientes:

- **Modelo A** → para clientes con historial  
- **Modelo B** → para clientes nuevos sin historial  

Cada solicitud se enruta al modelo correspondiente según su antigüedad.

**Ventajas:** Buena precisión por grupo.  
**Desventajas:** Mayor complejidad operativa (dos modelos para mantener, monitorear y recalibrar).

---

### **B. Modelo único con manejo explícito de valores faltantes (recomendado)**

Este enfoque fue seleccionado para FinanSmart-AI debido a su simplicidad y robustez.

La estrategia consiste en:

1. **Asignar valores especiales** (por ejemplo, `-1` o `NaN`) a las variables históricas cuando el cliente es nuevo.  
2. **Crear una nueva variable binaria** que indique explícitamente si el solicitante es nuevo:  
   ```text
   es_cliente_nuevo = 1 si antiguedad_meses == 0

# 🧩 Manejo del Problema de *Cold Start* en Modelos de Riesgo Crediticio

El sistema de scoring de FinanSmart-AI se enfrenta a un desafío frecuente en la industria financiera: evaluar a solicitantes que **no tienen historial previo**, lo que impide calcular variables históricas clave. Este fenómeno se conoce como **Cold Start Problem** y afecta a bancos, fintechs, telcos, microfinancieras y aseguradoras en todo el mundo.

---

## 🚨 1. ¿Qué es el *Cold Start*?

El *Cold Start* en Credit Scoring ocurre cuando un solicitante:

- no tiene historial de pagos  
- no tiene antigüedad como cliente  
- no tiene moras previas  
- no presenta patrones de comportamiento mensual  
- nunca había solicitado un producto financiero  

➡️ **El modelo queda “ciego”**, porque pierde acceso a las variables con mayor poder predictivo.

Esto genera riesgo de:

- predicciones inestables  
- decisiones injustas  
- tasas altas de falsos negativos o falsos positivos  
- modelos sesgados hacia clientes antiguos  

---

## 🔍 2. Cómo se resuelve en la industria (enfoques estándar)

Existen tres estrategias ampliamente utilizadas en credit scoring para resolver el Cold Start Problem.

---

## 🟦 **Estrategia A — Modelo Dual (Two-Model Architecture)**

Consiste en entrenar **dos modelos completamente distintos**:

### ✔ Modelo 1: Clientes con historial  
Incluye variables como:
- atrasos previos  
- días de mora  
- historial de cumplimiento  
- ratios de pago  
- antigüedad en meses  

### ✔ Modelo 2: Clientes nuevos  
Utiliza únicamente variables independientes del comportamiento pasado:
- edad  
- género  
- ingresos  
- ocupación  
- zona geográfica  
- scoring externo (si existe)  
- variables del onboarding  
- relación entre ingreso y monto solicitado  

### ✔ Motor de decisión  
```text
Si antigüedad_cliente >= 3 meses → usar Modelo 1
Si antigüedad_cliente == 0 → usar Modelo 2
