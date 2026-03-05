# Documentación: generate_targets.py

## 📋 Descripción General

`generate_targets.py` es un script de Python que deriva etiquetas (targets) de riesgo crediticio por préstamo a partir de los datos de solicitudes (`current_applications.csv`) y pagos (`payments.csv`), evitando data leakage mediante el uso de ventanas temporales de observación y performance.

### Objetivo

Producir un archivo `targets.csv` con etiquetas para modelos de:
- **PD (Probabilidad de Default)**: variable binaria `flag_default`
- **Métricas de desempeño**: DPD máximos, ever_30/60/90dpd, time-to-default
- **Severidad y exposición**: LGD (Loss Given Default) y EAD (Exposure at Default) si hay default

---

## 📥 Variables de Entrada

### 1. current_applications.csv (Obligatorio)

Archivo con información de las solicitudes de préstamo. Debe contener las siguientes columnas mínimas (exactamente las que valida el script):

| Campo | Tipo | Descripción | Requerido |
|-------|------|-------------|-----------|
| `id_credito` | string | Identificador único del préstamo | ✅ Sí |
| `id_cliente` | string | Identificador del cliente | ✅ Sí |
| `id_solicitud` | string | Identificador de la solicitud | ✅ Sí |
| `fecha_solicitud` | date (YYYY-MM-DD) | Fecha de la solicitud | ✅ Sí |
| `monto_solicitado` | float | Monto solicitado | No |
| `duracion_meses` | int | Duración del préstamo en meses | No |
| `tasa_interes_ofrecida` | float | Tasa de interés ofrecida | No |
| `cuota_mensual` | float | Cuota mensual | No |
| `pd_estimada` | float | Probabilidad de default estimada | No |
| `indicador_incumplimiento` | int | Flag de default simulado | No |

**Ejemplo de estructura:**
```csv
id_solicitud,id_cliente,id_credito,fecha_solicitud,proposito_prestamo,monto_solicitado,duracion_meses,tasa_interes_ofrecida,cuota_mensual,pd_estimada,indicador_incumplimiento
A0000001,C0000861,L00000001,2025-05-21,Vehículo,1500.0,59,9.3,31.77,0.0478,0
```

### 2. payments.csv (Obligatorio)

Archivo con el historial de pagos por préstamo. Debe contener las siguientes columnas mínimas:

| Campo | Tipo | Descripción | Requerido |
|-------|------|-------------|-----------|
| `id_prestamo` | string | Identificador del préstamo (debe coincidir con `id_credito`) | ✅ Sí |
| `fecha_periodo` | date (YYYY-MM-DD) | Fecha del periodo de facturación | ✅ Sí |
| `dias_atraso` | int | Días de atraso en el pago | ✅ Sí |
| `estado_pago` | string | Estado del pago (al_dia, atrasado, pago_parcial, impago, prepago, castigado, etc.) | ✅ Sí |
| `monto_facturado` | float | Monto facturado en el periodo | ✅ Sí |
| `monto_pagado` | float | Monto pagado en el periodo | ✅ Sí |
| `saldo_restante` | float | Saldo pendiente después del periodo | ✅ Sí |
| `indice_periodo` | int | Índice del periodo de pago | No |
| `id_cliente`, `id_solicitud` | string | Se pueden incluir pero no son obligatorias para el script | No |
| `pagos_atrasados_acumulados`, `flag_30_dias`, `flag_60_dias` | varios | Métricas auxiliares (no requeridas) | No |

**Ejemplo de estructura:**
```csv
id_prestamo,id_cliente,id_solicitud,indice_periodo,fecha_periodo,monto_facturado,monto_pagado,dias_atraso,estado_pago,saldo_restante
L00000001,C0000861,A0000001,1,2025-06-21,31.77,31.90,2,al_dia,1479.86
```

---

## 📤 Variables de Salida

### targets.csv

Archivo con una fila por `id_prestamo` que contiene todas las etiquetas y métricas calculadas.

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `id_prestamo` | string | Identificador del préstamo |
| `id_cliente` | string | Referencia al cliente |
| `id_solicitud` | string | Referencia de solicitud |
| `fecha_corte` | date | Fecha de snapshot (máx `fecha_periodo` o provista por CLI) |
| `ventana_observacion_meses` | int | Meses usados conceptualmente para features |
| `ventana_performance_meses` | int | Meses usados para observar default |
| `regla_default` | string | Regla aplicada (p. ej. `90dias_o_castigo`) |
| `flag_default` | int | **1** = Default dentro de la performance window, **0** = No default |
| `fecha_default` | date | Primera fecha donde se cumple la regla de default (si existe) |
| `dpd_maximo` | int | Máximo `dias_atraso` observado en performance window |
| `flag_30_dias` | int | **1** si alcanzó ≥30 días de atraso, **0** si no |
| `flag_60_dias` | int | **1** si alcanzó ≥60 días de atraso, **0** si no |
| `flag_90_dias` | int | **1** si alcanzó ≥90 días de atraso, **0** si no |
| `meses_hasta_default` | float | Meses desde `fecha_solicitud` hasta `fecha_default` (si aplica) |
| `monto_facturado_6m` | float | Facturado acumulado en los primeros 6 meses |
| `monto_pagado_6m` | float | Pagado acumulado primeros 6 meses |
| `ratio_pago_6m` | float | `monto_pagado_6m / monto_facturado_6m` (si >0), recortado a [0, 2] |
| `ead_en_default` | float | Saldo (`saldo_restante`) en `fecha_default` (si hay default) |
| `monto_recuperado` | float | Monto recuperado post-default (simulado si `--simulate_recovery`) |
| `lgd` | float | Loss Given Default = `(EAD - recuperación) / EAD` en [0,1] |
| `split` | string | {train, valid, test} estratificado u OOT (soporta datasets muy pequeños sin fallar) |
| `version_target` | string | Versión de especificación (ej. v1.0) |

---

## ⚙️ Parámetros de Línea de Comandos (CLI)

### Argumentos Principales

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--apps` | string | `../Synthetic_data/current_applications.csv` | Ruta al archivo de aplicaciones |
| `--payments` | string | `../Synthetic_data/payments.csv` | Ruta al archivo de pagos |
| `--out` | string | `../Synthetic_data/targets.csv` | Ruta de salida para targets.csv |

### Parámetros de Ventanas Temporales

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--obs_window_months` | int | `3` | Meses de ventana de observación (para features) |
| `--perf_window_months` | int | `12` | Meses de ventana de performance (para targets) |
| `--snapshot_date` | string | `None` | Fecha de snapshot en formato YYYY-MM-DD (opcional, si no se especifica usa máx `period_date`) |

### Parámetros de Default

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--default_rule` | string | `90dias_o_castigo` | Regla de default a aplicar |

**Reglas de default disponibles:**
- `90dias_o_castigo`: Default si:
  - Algún pago alcanza `dias_atraso ≥ 90` en la performance window, O
  - Existe un periodo con `estado_pago == "castigado"` en la performance window

### Parámetros de Split

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--split_strategy` | string | `stratified` | Estrategia: `stratified` o `oot` |
| `--train_valid_test` | string | `70,15,15` | Ratios de split separados por comas (solo para estratificado) |
| `--oot_months` | int | `3` | Meses finales para test en split OOT |

**Estrategias de split:**
- **stratified**: Divide por `flag_default` preservando proporciones; en datasets con muy pocos registros reasigna automáticamente los mínimos necesarios para evitar errores de `train_test_split`
- **oot** (Out-of-Time): Separa por fecha usando `fecha_solicitud` (últimos N meses a test)

### Parámetros Adicionales

| Argumento | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `--simulate_recovery` | flag | `False` | Activar simulación de recovery_amount y LGD |
| `--no_progress` | flag | `False` | Desactiva la barra de progreso (usa tqdm por defecto) |
| `--seed` | int | `42` | Semilla aleatoria para reproducibilidad |

---

## 🚀 Ejemplos de Uso

### Uso Básico

```bash
python generate_targets.py \
    --apps ../Synthetic_data/current_applications.csv \
    --payments ../Synthetic_data/payments.csv \
    --out ../Synthetic_data/targets.csv
```

### Con Recovery y LGD

```bash
python generate_targets.py \
    --apps ../Synthetic_data/current_applications.csv \
    --payments ../Synthetic_data/payments.csv \
    --out ../Synthetic_data/targets.csv \
    --simulate_recovery
```

### Ventanas Personalizadas

```bash
python generate_targets.py \
    --obs_window_months 6 \
    --perf_window_months 18 \
    --apps ../Synthetic_data/current_applications.csv \
    --payments ../Synthetic_data/payments.csv
```

### Split Out-of-Time (OOT)

```bash
python generate_targets.py \
    --split_strategy oot \
    --oot_months 3 \
    --apps ../Synthetic_data/current_applications.csv \
    --payments ../Synthetic_data/payments.csv
```

### Split Estratificado Personalizado

```bash
python generate_targets.py \
    --split_strategy stratified \
    --train_valid_test "80,10,10" \
    --apps ../Synthetic_data/current_applications.csv \
    --payments ../Synthetic_data/payments.csv
```

### Snapshot Date Específico

```bash
python generate_targets.py \
    --snapshot_date "2025-12-31" \
    --apps ../Synthetic_data/current_applications.csv \
    --payments ../Synthetic_data/payments.csv
```

### Ejemplo Completo

```bash
python generate_targets.py \
    --apps ../Synthetic_data/current_applications.csv \
    --payments ../Synthetic_data/payments.csv \
    --out ../Synthetic_data/targets.csv \
    --obs_window_months 3 \
    --perf_window_months 12 \
    --snapshot_date "2025-12-31" \
    --default_rule 90dias_o_castigo \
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
base_date = fecha_solicitud
observation_window = [base_date, base_date + obs_window_months)
performance_window = [base_date + obs_window_months, base_date + obs_window_months + perf_window_months)
```

**Ejemplo:**
- `fecha_solicitud`: 2025-01-01
- `obs_window_months`: 3
- `perf_window_months`: 12

Resultado:
- **Observation window**: 2025-01-01 a 2025-04-01 (para features)
- **Performance window**: 2025-04-01 a 2026-04-01 (para targets)

### 2. Regla de Default

**Regla: `90dias_o_castigo`**

Un préstamo se marca como default (`flag_default = 1`) si en la **performance window**:
- Algún pago tiene `dias_atraso ≥ 90`, O
- Existe un periodo con `estado_pago == "castigado"`

La `fecha_default` es la primera fecha donde se cumple alguna de estas condiciones.

### 3. Métricas de DPD (Days Past Due)

- **dpd_maximo**: Máximo valor de `dias_atraso` en performance window
- **flag_30_dias**: 1 si algún pago tiene `dias_atraso ≥ 30`, 0 en caso contrario
- **flag_60_dias**: 1 si algún pago tiene `dias_atraso ≥ 60`, 0 en caso contrario
- **flag_90_dias**: 1 si algún pago tiene `dias_atraso ≥ 90`, 0 en caso contrario

### 4. Time to Default

```
meses_hasta_default = (fecha_default - fecha_solicitud).days / 30.0
```

Solo se calcula si `flag_default = 1` y `fecha_default` existe.

### 5. Métricas de 6 Meses

Se calculan sobre los primeros 6 meses desde `fecha_solicitud`, recortando a `performance_window` si es necesario:

- **monto_facturado_6m**: Suma de `monto_facturado` en los primeros 6 meses
- **monto_pagado_6m**: Suma de `monto_pagado` en los primeros 6 meses
- **ratio_pago_6m**: `monto_pagado_6m / monto_facturado_6m` (si > 0), recortado a [0, 2]

### 6. EAD (Exposure at Default)

```
ead_en_default = saldo_restante en el periodo de fecha_default
```

Si no hay default o no se encuentra el periodo, se asigna `NaN`.

### 7. Recovery y LGD (Opcional)

Solo se calculan si `--simulate_recovery` está activo:

- **monto_recuperado**: Simulado como `Uniform(10%, 60%)` de `ead_en_default`
- **lgd** (Loss Given Default): `1 - (monto_recuperado / ead_en_default)`, recortado a [0, 1]

### 8. Split de Datos

#### Estratificado
- Divide por `flag_default` preservando proporciones
- Usa `sklearn.model_selection.train_test_split` con estratificación
- Si hay muy pocos ejemplos en una clase (< 2), hace split aleatorio simple

#### Out-of-Time (OOT)
- Separa por `fecha_solicitud`
- Los préstamos con `fecha_solicitud` en los últimos `oot_months` van a **test**
- El resto se divide en **train** (80%) y **valid** (20%)

---

## ✅ Validaciones

El script realiza las siguientes validaciones:

1. **Existencia de archivos**: Verifica que `current_applications.csv` y `payments.csv` existan
2. **Columnas requeridas**: Verifica que todas las columnas mínimas estén presentes
3. **NaNs en claves**: Verifica que no haya NaNs en `id_credito`, `id_cliente`, `id_solicitud`
4. **Rangos de valores**:
   - `dpd_maximo ≥ 0`
   - `ratio_pago_6m ∈ [0, 2]`
   - `lgd ∈ [0, 1]` (si se calcula)
5. **Default date en ventana**: Verifica que `fecha_default` esté dentro de `performance_window` si `flag_default = 1`

---

## 📊 Salida del Script

Al ejecutar el script, se muestra:

```
[INFO] Cargando ../Synthetic_data/current_applications.csv...
[INFO] Cargando ../Synthetic_data/payments.csv...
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
pathlib (incluido en Python estándar)
```

**Instalación:**
```bash
pip install pandas numpy scikit-learn python-dateutil
pip install --upgrade bcrypt passlib 
```

---

## ⚠️ Consideraciones Importantes

### Data Leakage

El script está diseñado para **evitar data leakage** mediante:
1. **Ventanas temporales**: Los targets se calculan solo con datos de la `performance_window`, que comienza después de la `observation_window`
2. **Filtrado por fechas**: Todos los cálculos respetan las ventanas temporales definidas
3. **Snapshot date**: Permite establecer una fecha de corte para simular condiciones reales

### Casos Edge

- **Préstamos sin pagos**: Se crean registros con valores por defecto (`flag_default = 0`, métricas en 0)
- **Split estratificado con pocos defaults**: Si hay menos de 2 ejemplos en una clase, se hace split aleatorio simple
- **Default date fuera de ventana**: Se muestra un warning pero no se detiene la ejecución

### Performance

- El script procesa préstamo por préstamo, lo que puede ser lento para datasets muy grandes
- Para optimizar, se recomienda filtrar los datos antes de pasarlos al script si es posible

---

## 📝 Versión

- **Versión del script**: v1.1
- **Versión de targets**: v1.0 (registrada en columna `version_target`)

---

## 🐛 Solución de Problemas

### Error: "Faltan columnas en applications"
**Solución**: Verifica que el archivo `current_applications.csv` tenga las columnas requeridas: `id_credito`, `id_cliente`, `id_solicitud`, `fecha_solicitud`

### Error: "NaNs encontrados en id_credito"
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




