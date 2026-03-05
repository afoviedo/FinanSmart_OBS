# Análisis de Data Leakage - Modelo de Riesgo Crediticio

## 🚨 Problema Detectado: AUC de 0.998 es Sospechosamente Alto

### Contexto de la Industria

**Valores normales de AUC-ROC en modelos de riesgo crediticio:**

- **AUC 0.60-0.70**: Modelo pobre, no útil para producción
- **AUC 0.70-0.75**: Modelo aceptable, requiere mejoras
- **AUC 0.75-0.80**: Modelo bueno, estándar de la industria
- **AUC 0.80-0.85**: Modelo muy bueno, superior al promedio
- **AUC 0.85-0.90**: Modelo excelente, top 10% de la industria
- **AUC > 0.95**: **Sospechoso** - probable data leakage o overfitting extremo

**Tu resultado: AUC = 0.998** → Esto es **extremadamente sospechoso** y no es realista.

---

## 🔍 Causa Raíz: Data Leakage en Features de Pagos

### El Problema

En `create_dataset.ipynb`, las features de pagos se calculan sobre **TODOS los pagos del préstamo**, incluyendo pagos que ocurren **DESPUÉS** de la fecha de corte (`fecha_corte`).

```python
# Código problemático (create_dataset.ipynb, Cell 4):
payments_features = (
    payments_aug.groupby('id_prestamo').agg(
        pay_flag_30=('flag_30_dias', 'max'),      # ⚠️ LEAKAGE
        pay_flag_60=('flag_60_dias', 'max'),      # ⚠️ LEAKAGE
        pay_flag_castigo=('flag_castigo', 'max'), # ⚠️ LEAKAGE
        pay_atraso_max=('dias_atraso', 'max'),    # ⚠️ LEAKAGE
        # ... más features
    )
)
```

### Por qué es Data Leakage

1. **Target (`flag_default`)**: Se calcula usando la **ventana de performance** (12 meses después de `fecha_corte`)
   - `flag_default = 1` si hay `flag_90_dias = 1` o `flag_castigo = 1` en la ventana de performance

2. **Features (`pay_flag_30`, `pay_flag_60`, `pay_flag_castigo`)**: Se calculan sobre **TODOS los pagos**, incluyendo los de la ventana de performance

3. **Resultado**: El modelo "ve el futuro" porque las features contienen información que debería estar solo en el target

### Ejemplo Concreto

```
Préstamo L0000001:
- fecha_solicitud: 2025-01-01
- fecha_corte: 2025-04-01 (ventana observación: 3 meses)
- ventana_performance: 2025-04-01 a 2026-04-01 (12 meses)

❌ PROBLEMA:
- pay_flag_90 incluye pagos de TODO el préstamo (hasta 2026+)
- flag_default se calcula solo con pagos de la ventana de performance
- Pero pay_flag_90 ya "sabe" si habrá default porque incluye esos mismos pagos
```

---

## ✅ Solución: Filtrar Pagos por Fecha de Corte

### Cambio Necesario

Las features de pagos deben calcularse **SOLO con pagos anteriores a `fecha_corte`**:

```python
# SOLUCIÓN CORRECTA:
# 1. Merge targets para obtener fecha_corte
payments_with_cutoff = payments.merge(
    targets[['id_prestamo', 'fecha_corte']], 
    on='id_prestamo', 
    how='left'
)

# 2. Filtrar pagos ANTES de fecha_corte
payments_historical = payments_with_cutoff[
    payments_with_cutoff['fecha_periodo'] < payments_with_cutoff['fecha_corte']
]

# 3. Calcular features solo con pagos históricos
payments_features = (
    payments_historical.groupby('id_prestamo').agg(
        pay_flag_30=('flag_30_dias', 'max'),      # ✅ Solo histórico
        pay_flag_60=('flag_60_dias', 'max'),      # ✅ Solo histórico
        # ... resto de features
    )
)
```

### Features que Deben Filtrarse

Todas las features que usan información de pagos deben filtrarse:

- `pay_flag_30`, `pay_flag_60`, `pay_flag_90` (si existe)
- `pay_flag_castigo`
- `pay_atraso_max`, `pay_atraso_promedio`
- `pay_mora_ratio`
- Cualquier feature que use `dias_atraso`, `estado_pago`, etc.

### Features que NO Necesitan Filtro

- Features de `credit_history`: Son históricas por definición (préstamos anteriores)
- Features de `clients`: Información demográfica estática
- Features de `documents`: Documentos subidos al momento de la solicitud
- Features de `current_applications`: Información de la solicitud actual

---

## 📊 Impacto Esperado

Después de corregir el data leakage:

- **AUC esperado (con histórico)**: 0.80 - 0.90 (debe ser MEJOR que sin histórico)
- **AUC esperado (sin histórico)**: 0.75 - 0.85 (cold start)

**Importante**: El modelo con histórico DEBE tener mejor performance que el sin histórico. Si no es así, hay un problema.

### Situación Actual (ANTES de corrección)

- **Modelo FULL (con histórico)**: AUC = 0.998 ❌ (data leakage)
- **Modelo NO_HISTORY**: AUC = 0.81 ✅ (sin leakage, pero mejor de lo esperado)

**¿Por qué NO_HISTORY tiene 0.81 si debería ser ~0.65-0.75?**

El modelo NO_HISTORY tiene buen performance porque:
1. Usa features bien diseñadas (ratios financieros, documentos, demografía)
2. No tiene data leakage (no incluye las features problemáticas de pagos)
3. El feature engineering avanzado ayuda significativamente

**Después de la corrección**:
- **Modelo FULL**: Debería tener AUC ~0.85-0.90 (MEJOR que NO_HISTORY)
- **Modelo NO_HISTORY**: Debería mantener ~0.75-0.85

---

## 🎯 Recomendaciones para tu Profesor

### Explicación Técnica

1. **Reconocer el problema**: "Tienes razón, un AUC de 0.998 es sospechosamente alto"

2. **Explicar la causa**: "Hemos identificado data leakage en las features de pagos que incluyen información futura"

3. **Mostrar la solución**: "Estamos corrigiendo el código para filtrar pagos por fecha de corte"

4. **Valores esperados**: "Después de la corrección, esperamos un AUC entre 0.75-0.85, que es el rango normal en la industria"

### Valores de Referencia para Presentar

| Fuente | AUC Típico | Contexto |
|--------|-----------|----------|
| Modelos de scoring tradicionales | 0.70-0.80 | Variables demográficas y financieras básicas |
| Modelos con histórico de pagos | 0.75-0.85 | Incluye comportamiento histórico del cliente |
| Modelos avanzados (ML) | 0.80-0.90 | Features engineering avanzado, ensemble |
| Modelos con datos alternativos | 0.75-0.85 | Datos de teléfono, comportamiento digital |
| **Tu modelo (corregido)** | **0.75-0.85** | **Esperado después de corrección** |

### Documentación Adicional

- **FICO Score**: AUC típico ~0.75-0.80
- **Modelos bancarios**: AUC típico ~0.70-0.85
- **Modelos fintech**: AUC típico ~0.75-0.85

---

## 🔧 Próximos Pasos

1. ✅ Identificar el problema (completado)
2. ✅ Corregir `create_dataset.ipynb` para filtrar pagos por fecha (completado)
3. ⏳ Re-ejecutar `create_dataset.ipynb` para generar nuevo dataset sin leakage
4. ⏳ Re-entrenar modelos con dataset corregido
5. ⏳ Validar que:
   - Modelo FULL tenga AUC ~0.85-0.90 (MEJOR que NO_HISTORY)
   - Modelo NO_HISTORY mantenga AUC ~0.75-0.85
   - La diferencia entre ambos sea razonable (0.05-0.10 puntos)
6. ⏳ Documentar la corrección en el reporte final

---

## 📝 Notas Adicionales

- El modelo **sin histórico** (AUC ~0.81) es más realista porque no tiene este leakage
- La diferencia entre "full" (0.998) y "no_history" (0.81) sugiere que el problema está en las features históricas
- Es importante validar con datos out-of-time (OOT) para asegurar que el modelo generaliza

