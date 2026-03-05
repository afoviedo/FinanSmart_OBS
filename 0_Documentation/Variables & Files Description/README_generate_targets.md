# Documentación: generate_targets.py

## 📋 Descripción General

`generate_targets.py` es un script de Python que deriva etiquetas (targets) de riesgo crediticio por préstamo a partir de los datos de solicitudes (`current_applications.csv`) y pagos (`payments.csv`), evitando data leakage mediante el uso de ventanas temporales de observación y performance.

### Objetivo

Producir un archivo `targets.csv` con etiquetas para modelos de:
- **PD (Probabilidad de Default)**: variable binaria `default_flag`
- **Métricas de desempeño**: DPD máximos, ever_30/60/90dpd, time-to-default
- **Severidad y exposición**: LGD (Loss Given Default) y EAD (Exposure at Default) si hay default

---

## 📥 Variables de Entrada

### 1. current_applications.csv (Obligatorio)

Archivo con información de las solicitudes de préstamo. Debe contener las siguientes columnas mínimas:

| Campo | Tipo | Descripción | Requerido |
|-------|------|-------------|-----------|
| `loan_id` | string | Identificador único del préstamo | ✅ Sí |
| `client_id` | string | Identificador del cliente | ✅ Sí |
| `application_id` | string | Identificador de la solicitud | ✅ Sí |
| `application_date` | date (YYYY-MM-DD) | Fecha de la solicitud | ✅ Sí |
| `requested_amount` | float | Monto solicitado | No |
| `duration_months` | int | Duración del préstamo en meses | No |
| `interest_rate_offer` | float | Tasa de interés ofrecida | No |
| `monthly_installment` | float | Cuota mensual | No |
| `pd_estimated` | float | Probabilidad de default estimada | No |
| `default_flag` | int | Flag de default simulado | No |

**Ejemplo de estructura:**
```csv
application_id,client_id,loan_id,application_date,loan_purpose,requested_amount,duration_months,interest_rate_offer,monthly_installment,pd_estimated,default_flag
A0000001,C0000861,L00000001,2025-05-21,Vehicle,1500.0,59,9.3,31.77,0.0478,0
```

### 2. payments.csv (Obligatorio)

Archivo con el historial de pagos por préstamo. Debe contener las siguientes columnas mínimas:

| Campo | Tipo | Descripción | Requerido |
|-------|------|-------------|-----------|
| `loan_id` | string | Identificador del préstamo | ✅ Sí |
| `client_id` | string | Identificador del cliente | ✅ Sí |
| `application_id` | string | Identificador de la solicitud | ✅ Sí |
| `period_index` | int | Índice del periodo de pago | No |
| `period_date` | date (YYYY-MM-DD) | Fecha del periodo de facturación | ✅ Sí |
| `billed_amount` | float | Monto facturado en el periodo | ✅ Sí |
| `paid_amount` | float | Monto pagado en el periodo | ✅ Sí |
| `delay_days` | int | Días de atraso en el pago | ✅ Sí |
| `status` | string | Estado del pago (on_time, late, partial, missed, charged_off, etc.) | ✅ Sí |
| `remaining_balance` | float | Saldo pendiente después del periodo | ✅ Sí |
| `cumulative_late_payments` | int | Pagos atrasados acumulados | No |
| `ever_30dpd` | int | Flag si alguna vez tuvo ≥30 días de atraso | No |
| `ever_60dpd` | int | Flag si alguna vez tuvo ≥60 días de atraso | No |

**Ejemplo de estructura:**
```csv
loan_id,client_id,application_id,period_index,period_date,billed_amount,paid_amount,delay_days,status,remaining_balance
L00000001,C0000861,A0000001,1,2025-06-21,31.77,31.9,2,on_time,1479.86
```

---

## 📤 Variables de Salida

### targets.csv

Archivo con una fila por `loan_id` que contiene todas las etiquetas y métricas calculadas.

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `loan_id` | string | Identificador del préstamo |
| `client_id` | string | Referencia al cliente |
| `application_id` | string | Referencia de solicitud |
| `snapshot_date` | date | Fecha de corte del dataset (máx `period_date` de pagos o especificada) |
| `observation_window_months` | int | Meses usados conceptualmente para features (no se calculan features aquí) |
| `performance_window_months` | int | Meses usados para observar default |
| `default_rule` | string | Regla aplicada (ej. "90dpd_or_chargedoff") |
| `default_flag` | int | **1** = Default dentro de performance window, **0** = No default |
| `default_date` | date | Primera fecha donde se cumple la regla de default (si existe) |
| `dpd_max` | int | Máximo `delay_days` observado en performance window |
| `ever_30dpd` | int | **1** si alcanzó ≥30 días de atraso, **0** si no |
| `ever_60dpd` | int | **1** si alcanzó ≥60 días de atraso, **0** si no |
| `ever_90dpd` | int | **1** si alcanzó ≥90 días de atraso, **0** si no |
| `time_to_default_months` | float | Meses desde `application_date` hasta `default_date` (si hay default) |
| `billed_6m` | float | Facturado acumulado primeros 6 meses (si cae dentro de la ventana) |
| `paid_6m` | float | Pagado acumulado primeros 6 meses |
| `paid_ratio_6m` | float | `paid_6m / billed_6m` (si `billed_6m` > 0), recortado a [0, 2] |
| `EAD_at_default` | float | Saldo (`remaining_balance`) en `default_date` (si hay default) |
| `recovery_amount` | float | Monto recuperado post-default (simulado si `--simulate_recovery`) |
| `LGD` | float | Loss Given Default = `(EAD - recovery) / EAD` en [0,1] |
| `split` | string | {train, valid, test} estratificado u OOT |
| `target_version` | string | Versión de especificación (ej. v1.0) |

---

## ⚙️ Parámetros de Línea de Comandos (CLI)

### Argumentos Principales

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--apps` | string | `./synthetic_data/current_applications.csv` | Ruta al archivo de aplicaciones |
| `--payments` | string | `./synthetic_data/payments.csv` | Ruta al archivo de pagos |
| `--out` | string | `./synthetic_data/targets.csv` | Ruta de salida para targets.csv |

### Parámetros de Ventanas Temporales

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--obs_window_months` | int | `3` | Meses de ventana de observación (para features) |
| `--perf_window_months` | int | `12` | Meses de ventana de performance (para targets) |
| `--snapshot_date` | string | `None` | Fecha de snapshot en formato YYYY-MM-DD (opcional, si no se especifica usa máx `period_date`) |

### Parámetros de Default

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--default_rule` | string | `90dpd_or_chargedoff` | Regla de default a aplicar |

**Reglas de default disponibles:**
- `90dpd_or_chargedoff`: Default si:
  - Algún pago alcanza `delay_days ≥ 90` en performance window, O
  - Existe un periodo con `status == "charged_off"` en performance window

### Parámetros de Split

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--split_strategy` | string | `stratified` | Estrategia: `stratified` o `oot` |
| `--train_valid_test` | string | `70,15,15` | Ratios de split separados por comas (solo para estratificado) |
| `--oot_months` | int | `3` | Meses finales para test en split OOT |

**Estrategias de split:**
- **stratified**: Divide por `default_flag` preservando proporciones
- **oot** (Out-of-Time): Separa por fecha usando `application_date` (últimos N meses a test)

### Parámetros Adicionales

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--simulate_recovery` | flag | `False` | Activar simulación de recovery_amount y LGD |
| `--seed` | int | `42` | Semilla aleatoria para reproducibilidad |

---

## 🚀 Ejemplos de Uso

### Uso Básico

```bash
python generate_targets.py \
    --apps ./synthetic_data/current_applications.csv \
    --payments ./synthetic_data/payments.csv \
    --out ./synthetic_data/targets.csv
```

### Con Recovery y LGD

```bash
python generate_targets.py \
    --apps ./synthetic_data/current_applications.csv \
    --payments ./synthetic_data/payments.csv \
    --out ./synthetic_data/targets.csv \
    --simulate_recovery
```

### Ventanas Personalizadas

```bash
python generate_targets.py \
    --obs_window_months 6 \
    --perf_window_months 18 \
    --apps ./synthetic_data/current_applications.csv \
    --payments ./synthetic_data/payments.csv
```

### Split Out-of-Time (OOT)

```bash
python generate_targets.py \
    --split_strategy oot \
    --oot_months 3 \
    --apps ./synthetic_data/current_applications.csv \
    --payments ./synthetic_data/payments.csv
```

### Split Estratificado Personalizado

```bash
python generate_targets.py \
    --split_strategy stratified \
    --train_valid_test "80,10,10" \
    --apps ./synthetic_data/current_applications.csv \
    --payments ./synthetic_data/payments.csv
```

### Snapshot Date Específico

```bash
python generate_targets.py \
    --snapshot_date "2025-12-31" \
    --apps ./synthetic_data/current_applications.csv \
    --payments ./synthetic_data/payments.csv
```

### Ejemplo Completo

```bash
python generate_targets.py \
    --apps ./synthetic_data/current_applications.csv \
    --payments ./synthetic_data/payments.csv \
    --out ./synthetic_data/targets.csv \
    --obs_window_months 3 \
    --perf_window_months 12 \
    --snapshot_date "2025-12-31" \
    --default_rule 90dpd_or_chargedoff \
    --split_strategy stratified \
    --train_valid_test "70,15,15" \
    --simulate_recovery \
    --seed 42
```

---

## 📐 Lógica de Cálculo

### 1. Ventanas Temporales

Para cada préstamo:

```
base_date = application_date
observation_window = [base_date, base_date + obs_window_months)
performance_window = [base_date + obs_window_months, base_date + obs_window_months + perf_window_months)
```

**Ejemplo:**
- `application_date`: 2025-01-01
- `obs_window_months`: 3
- `perf_window_months`: 12

Resultado:
- **Observation window**: 2025-01-01 a 2025-04-01 (para features)
- **Performance window**: 2025-04-01 a 2026-04-01 (para targets)

### 2. Regla de Default

**Regla: `90dpd_or_chargedoff`**

Un préstamo se marca como default (`default_flag = 1`) si en la **performance window**:
- Algún pago tiene `delay_days ≥ 90`, O
- Existe un periodo con `status == "charged_off"`

El `default_date` es la primera fecha donde se cumple alguna de estas condiciones.

### 3. Métricas de DPD (Days Past Due)

- **dpd_max**: Máximo valor de `delay_days` en performance window
- **ever_30dpd**: 1 si algún pago tiene `delay_days ≥ 30`, 0 en caso contrario
- **ever_60dpd**: 1 si algún pago tiene `delay_days ≥ 60`, 0 en caso contrario
- **ever_90dpd**: 1 si algún pago tiene `delay_days ≥ 90`, 0 en caso contrario

### 4. Time to Default

```
time_to_default_months = (default_date - application_date).days / 30.0
```

Solo se calcula si `default_flag = 1` y `default_date` existe.

### 5. Métricas de 6 Meses

Se calculan sobre los primeros 6 meses desde `application_date`, recortando a `performance_window` si es necesario:

- **billed_6m**: Suma de `billed_amount` en los primeros 6 meses
- **paid_6m**: Suma de `paid_amount` en los primeros 6 meses
- **paid_ratio_6m**: `paid_6m / billed_6m` (si `billed_6m > 0`), recortado a [0, 2]

### 6. EAD (Exposure at Default)

```
EAD_at_default = remaining_balance en el periodo de default_date
```

Si no hay default o no se encuentra el periodo, se asigna `NaN`.

### 7. Recovery y LGD (Opcional)

Solo se calculan si `--simulate_recovery` está activo:

- **recovery_amount**: Simulado como `Uniform(10%, 60%)` de `EAD_at_default`
- **LGD** (Loss Given Default): `1 - (recovery_amount / EAD_at_default)`, recortado a [0, 1]

### 8. Split de Datos

#### Estratificado
- Divide por `default_flag` preservando proporciones
- Usa `sklearn.model_selection.train_test_split` con estratificación
- Si hay muy pocos ejemplos en una clase (< 2), hace split aleatorio simple

#### Out-of-Time (OOT)
- Separa por `application_date`
- Los préstamos con `application_date` en los últimos `oot_months` van a **test**
- El resto se divide en **train** (80%) y **valid** (20%)

---

## ✅ Validaciones

El script realiza las siguientes validaciones:

1. **Existencia de archivos**: Verifica que `current_applications.csv` y `payments.csv` existan
2. **Columnas requeridas**: Verifica que todas las columnas mínimas estén presentes
3. **NaNs en claves**: Verifica que no haya NaNs en `loan_id`, `client_id`, `application_id`
4. **Rangos de valores**:
   - `dpd_max ≥ 0`
   - `paid_ratio_6m ∈ [0, 2]`
   - `LGD ∈ [0, 1]` (si se calcula)
5. **Default date en ventana**: Verifica que `default_date` esté dentro de `performance_window` si `default_flag = 1`

---

## 📊 Salida del Script

Al ejecutar el script, se muestra:

```
[INFO] Cargando ./synthetic_data/current_applications.csv...
[INFO] Cargando ./synthetic_data/payments.csv...
[INFO] Generando targets...
[OK] targets.csv generado (préstamos=100)
Default rate: 3.0% | dpd_max p95: 24 | LGD medio: 0.56
Split: train=69, test=16, valid=15
```

**Estadísticas mostradas:**
- Número de préstamos procesados
- Tasa de default (%)
- Percentil 95 de `dpd_max`
- LGD medio (si `--simulate_recovery` está activo)
- Distribución del split (train, valid, test)

---

## 🔧 Dependencias

El script requiere las siguientes librerías de Python:

```python
pandas
numpy
sklearn
dateutil
argparse (incluido en Python estándar)
os (incluido en Python estándar)
datetime (incluido en Python estándar)
math (incluido en Python estándar)
```

**Instalación:**
```bash
pip install pandas numpy scikit-learn python-dateutil
```

---

## ⚠️ Consideraciones Importantes

### Data Leakage

El script está diseñado para **evitar data leakage** mediante:
1. **Ventanas temporales**: Los targets se calculan solo con datos de la `performance_window`, que comienza después de la `observation_window`
2. **Filtrado por fechas**: Todos los cálculos respetan las ventanas temporales definidas
3. **Snapshot date**: Permite establecer una fecha de corte para simular condiciones reales

### Casos Edge

- **Préstamos sin pagos**: Se crean registros con valores por defecto (default_flag=0, métricas en 0)
- **Split estratificado con pocos defaults**: Si hay menos de 2 ejemplos en una clase, se hace split aleatorio simple
- **Default date fuera de ventana**: Se muestra un warning pero no se detiene la ejecución

### Performance

- El script procesa préstamo por préstamo, lo que puede ser lento para datasets muy grandes
- Para optimizar, se recomienda filtrar los datos antes de pasarlos al script si es posible

---

## 📝 Versión

- **Versión del script**: v1.0
- **Versión de targets**: v1.0 (registrada en columna `target_version`)

---

## 🐛 Solución de Problemas

### Error: "Faltan columnas en applications"
**Solución**: Verifica que el archivo `current_applications.csv` tenga las columnas requeridas: `loan_id`, `client_id`, `application_id`, `application_date`

### Error: "NaNs encontrados en loan_id"
**Solución**: Limpia los datos de entrada, asegurándote de que no haya valores faltantes en las columnas clave

### Error: "The least populated class has only 1 member"
**Solución**: El script ahora maneja este caso automáticamente, pero si persiste, considera usar split OOT en lugar de estratificado

### Warning: "default_date fuera de performance_window"
**Solución**: Revisa las fechas en los datos de entrada y las ventanas configuradas

---

## 📚 Referencias

- **Conceptos de riesgo crediticio**: PD (Probability of Default), LGD (Loss Given Default), EAD (Exposure at Default)
- **Data leakage**: Evitar usar información futura para predecir el pasado
- **Ventanas temporales**: Separación entre datos de observación (features) y performance (targets)

---

## 📧 Contacto

Para preguntas o sugerencias sobre este script, contactar al equipo de FinanSmart S.A.

---

**Última actualización**: 2025-01-XX

