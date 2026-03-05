# ============================================================
# Generate_Final_Datasets_Round5.R
# ============================================================
# 
# VERSIÓN: Round 5 - Sin Leakage en Variables de Buró
# 
# PROPÓSITO:
# Esta versión regenera completamente el bloque de variables de Buró
# para eliminar el leakage extremo que producía AUC ≈ 0.99.
# 
# CAMBIOS PRINCIPALES vs. versiones anteriores:
# 1. Las variables credit_* originales se ELIMINAN del dataset.
# 2. Se regeneran NUEVAS variables credit_* usando SOLO información
#    observable al momento de la solicitud (app_*, sociodemográficas).
# 3. NO se usa flag_default_new ni ninguna variable pay_* para
#    construir las nuevas variables de Buró.
# 4. El objetivo es producir desempeños realistas (AUC 0.70-0.85)
#    en lugar del ~0.99 causado por el leakage.
# 
# LÓGICA DE CONSTRUCCIÓN:
# - Se crea una variable "riesgo_latente" basada en:
#   * app_ratio_dti, app_ratio_monto_ingreso
#   * ingreso_anual, indice_estabilidad_ingreso
#   * antiguedad_laboral, edad, dependientes
#   * Ruido aleatorio (rnorm)
# - A partir de riesgo_latente se derivan las nuevas variables:
#   * credit_score_promedio (300-850, inversamente proporcional al riesgo)
#   * credit_monto_total, credit_num_creditos, credit_monto_promedio
#   * credit_morosidad_max, credit_pagos_atrasados
#   * credit_incumplimientos_previos, credit_tasa_media
#   * credit_utilizacion_media
# 
# SALIDAS:
# - application_dataset_ready.csv
# - behavior_dataset_ready.csv
# ============================================================

# ============================================================
# 0. Librerías
# ============================================================
library(dplyr)

set.seed(123)

# ============================================================
# 1. Cargar dataset maestro REALISTA
# ============================================================

df <- read.csv("training_dataset_unificado_realista.csv",
               header = TRUE,
               sep = ",",
               stringsAsFactors = FALSE)

cat("=" , rep("=", 60), "\n", sep = "")
cat("Round 5 - Generación de Datasets SIN LEAKAGE\n")
cat("=" , rep("=", 60), "\n", sep = "")
cat("Filas:", nrow(df), " Columnas:", ncol(df), "\n")

# ============================================================
# 2. Eliminar IDs, leakage y metadatos de PD
# ============================================================

id_cols <- c(
  "id_cliente",
  "id_prestamo",
  "id_solicitud",
  "app_id_credito",
  "nombre_completo",
  "id_nacional"
)

leakage_cols <- c(
  "flag_default",      # target original (ya no se usa)
  "flag_30_dias",
  "flag_60_dias",
  "flag_90_dias",
  "ead_en_default",
  "lgd"
)

meta_pd_cols <- c(
  "pd_app",
  "pd_beh",
  "pd_final",
  "pd_adj"
)

date_cols <- c("app_fecha_solicitud")
constant_cols <- c("doc_total")

cols_to_drop <- c(id_cols, leakage_cols, meta_pd_cols,
                  date_cols, constant_cols)

cols_to_drop <- intersect(cols_to_drop, names(df))

df <- df %>%
  select(-all_of(cols_to_drop))

cat("Columnas después de eliminar IDs y leakage:", ncol(df), "\n")

# ============================================================
# 3A. REGENERAR BLOQUE DE BURÓ SIN LEAKAGE
# ============================================================
# 
# IMPORTANTE: Esta sección elimina las variables de Buró originales
# y las reemplaza con nuevas variables construidas SOLO con 
# información de aplicación + ruido aleatorio.
# 
# NO SE USA:
# - flag_default_new (target)
# - Ninguna variable pay_* (comportamiento de pagos)
# 
# SE USA:
# - Variables de aplicación (app_*)
# - Variables socioeconómicas
# - Ruido aleatorio
# ============================================================

cat("\n--- 3A. Regenerando variables de Buró sin leakage ---\n")

# 3A.1 Eliminar variables de Buró originales (tienen leakage)
buro_orig_vars <- intersect(c(
  "credit_score_promedio",
  "credit_monto_total",
  "credit_monto_promedio",
  "credit_tasa_media",
  "credit_utilizacion_media",
  "credit_incumplimientos_previos",
  "credit_morosidad_max",
  "credit_num_creditos",
  "credit_pagos_atrasados"
), names(df))

if (length(buro_orig_vars) > 0) {
  cat("Eliminando variables de Buró originales (leakage):\n")
  cat("  ", paste(buro_orig_vars, collapse = ", "), "\n")
  df <- df %>% select(-all_of(buro_orig_vars))
}

# 3A.2 Verificar que existen las columnas base para generar riesgo
base_risk_cols <- intersect(c(
  "app_ratio_dti",
  "app_ratio_monto_ingreso",
  "ingreso_anual",
  "indice_estabilidad_ingreso",
  "antiguedad_laboral",
  "edad",
  "dependientes"
), names(df))

cat("Variables base para riesgo latente:", paste(base_risk_cols, collapse = ", "), "\n")

# 3A.3 Crear variable de riesgo latente
# Función auxiliar para escalar con manejo de NA
safe_scale <- function(x) {
  x_clean <- ifelse(is.na(x), median(x, na.rm = TRUE), x)
  if (sd(x_clean, na.rm = TRUE) == 0) return(rep(0, length(x)))
  as.numeric(scale(x_clean))
}

n <- nrow(df)

df <- df %>%
  mutate(
    # Escalado de variables base (reemplazando NA con mediana)
    app_ratio_dti_s         = safe_scale(app_ratio_dti),
    app_ratio_monto_ingreso_s = safe_scale(app_ratio_monto_ingreso),
    log_ingreso_s           = safe_scale(log1p(pmax(ingreso_anual, 0))),
    indice_estabilidad_s    = safe_scale(indice_estabilidad_ingreso),
    antiguedad_laboral_s    = safe_scale(antiguedad_laboral),
    edad_s                  = safe_scale(edad),
    dependientes_s          = safe_scale(dependientes)
  )

# Crear riesgo latente: valores ALTOS = MÁS riesgo
# IMPORTANTE: NO usa flag_default_new ni pay_*
df$riesgo_latente <- with(df,
  0.50 * app_ratio_dti_s +
  0.40 * app_ratio_monto_ingreso_s -
  0.40 * indice_estabilidad_s -
  0.30 * log_ingreso_s -
  0.25 * antiguedad_laboral_s -
  0.10 * edad_s +
  0.15 * dependientes_s +
  rnorm(n, mean = 0, sd = 1.0)  # Ruido significativo para evitar determinismo
)

# Normalizar a [0, 1] usando pnorm
df$riesgo_norm <- pmin(pmax(pnorm(df$riesgo_latente), 0.001), 0.999)

cat("Riesgo latente creado - Rango normalizado: [",
    round(min(df$riesgo_norm), 4), ",", round(max(df$riesgo_norm), 4), "]\n")

# 3A.4 Generar NUEVAS variables de Buró basadas en riesgo_norm
cat("Generando nuevas variables de Buró...\n")

# credit_score_promedio: 300-850, donde BAJO riesgo = ALTO score
df$credit_score_promedio <- round(300 + 550 * (1 - df$riesgo_norm) + 
                                   rnorm(n, 0, 30))
df$credit_score_promedio <- pmin(pmax(df$credit_score_promedio, 300), 850)

# credit_num_creditos: más créditos para personas de bajo riesgo
df$credit_num_creditos <- pmax(
  rpois(n, lambda = 1 + 4 * (1 - df$riesgo_norm)),
  0
)

# credit_monto_total: depende del ingreso y un poco del riesgo
df$credit_monto_total <- exp(
  log1p(pmax(df$ingreso_anual, 1000)) * runif(n, 0.25, 0.55)
) * runif(n, 0.4, 1.8)
df$credit_monto_total <- pmax(df$credit_monto_total, 0)

# credit_monto_promedio: derivado
df$credit_monto_promedio <- ifelse(
  df$credit_num_creditos > 0,
  df$credit_monto_total / df$credit_num_creditos,
  0
)

# credit_morosidad_max: más días de mora para alto riesgo
df$credit_morosidad_max <- rpois(n, lambda = 1 + 5 * df$riesgo_norm)

# credit_pagos_atrasados: número de pagos atrasados
df$credit_pagos_atrasados <- rpois(n, lambda = 0.5 + 3 * df$riesgo_norm)

# credit_incumplimientos_previos: 0-3 incumplimientos según riesgo
df$credit_incumplimientos_previos <- rbinom(n, size = 3, prob = df$riesgo_norm * 0.6)

# credit_tasa_media: tasa de interés más alta para alto riesgo
df$credit_tasa_media <- pmin(pmax(
  0.08 + 0.25 * df$riesgo_norm + rnorm(n, 0, 0.03),
  0.05), 0.50)

# credit_utilizacion_media: % de uso del crédito
df$credit_utilizacion_media <- pmin(pmax(
  0.3 + 0.5 * df$riesgo_norm + rnorm(n, 0, 0.15),
  0.0), 1.0)

cat("  - credit_score_promedio: rango [", min(df$credit_score_promedio), 
    ",", max(df$credit_score_promedio), "]\n")
cat("  - credit_num_creditos: rango [", min(df$credit_num_creditos), 
    ",", max(df$credit_num_creditos), "]\n")
cat("  - credit_morosidad_max: rango [", min(df$credit_morosidad_max), 
    ",", max(df$credit_morosidad_max), "]\n")

# 3A.5 Eliminar columnas auxiliares (no deben entrar en los modelos)
# NOTA: Conservamos riesgo_norm para usarlo en la sección 3B
cols_auxiliares <- c(
  "app_ratio_dti_s", "app_ratio_monto_ingreso_s", "log_ingreso_s",
  "indice_estabilidad_s", "antiguedad_laboral_s", "edad_s", "dependientes_s",
  "riesgo_latente"  # riesgo_norm NO se elimina aquí
)
cols_auxiliares <- intersect(cols_auxiliares, names(df))
df <- df %>% select(-all_of(cols_auxiliares))

cat("Columnas auxiliares eliminadas. Nuevas variables de Buró listas.\n")
cat("(riesgo_norm conservado para re-simular flag_default_new)\n")

# ============================================================
# 3B. Re-simular flag_default_new con riesgo de App + Behavior
# ============================================================
# 
# OBJETIVO: Crear una relación realista y sin leakage entre features y target.
# 
# LÓGICA:
# - El modelo BEHAVIOR tendrá la mejor capacidad predictiva (usa pay_*)
# - El modelo APPLICATION_HIT tendrá AUC intermedio (usa buró)
# - El modelo APPLICATION_NOHIT tendrá AUC más bajo (sin buró)
# 
# El target se simula combinando:
# - Riesgo de aplicación (riesgo_norm del buró + ratios)
# - Riesgo de comportamiento (variables pay_*)
# - Ruido aleatorio
# ============================================================

cat("\n--- 3B. Re-simulando flag_default_new ---\n")

n <- nrow(df)

# Función auxiliar para escalar con manejo de NA
safe_scale <- function(x) {
  x_clean <- ifelse(is.na(x), median(x, na.rm = TRUE), x)
  if (sd(x_clean, na.rm = TRUE) == 0) return(rep(0, length(x)))
  as.numeric(scale(x_clean))
}

# 3B.1 Score de riesgo de aplicación (basado en riesgo_norm del buró)
app_risk_score <- safe_scale(df$riesgo_norm)

# 3B.2 Score de riesgo de comportamiento (SOLO variables pay_*)
pay_ratio_mean_s   <- if ("pay_ratio_mean"   %in% names(df)) safe_scale(df$pay_ratio_mean)   else rep(0, n)
pay_atraso_max_s   <- if ("pay_atraso_max"   %in% names(df)) safe_scale(df$pay_atraso_max)   else rep(0, n)
pay_mora_ratio_s   <- if ("pay_mora_ratio"   %in% names(df)) safe_scale(df$pay_mora_ratio)   else rep(0, n)
pay_atraso_prom_s  <- if ("pay_atraso_promedio" %in% names(df)) safe_scale(df$pay_atraso_promedio) else rep(0, n)
pay_flag_30_s      <- if ("pay_flag_30"      %in% names(df)) ifelse(df$pay_flag_30 == 1, 1, 0) else rep(0, n)
pay_flag_60_s      <- if ("pay_flag_60"      %in% names(df)) ifelse(df$pay_flag_60 == 1, 1, 0) else rep(0, n)

# Comportamiento: más mora/atraso = más riesgo, más pago = menos riesgo
behavior_risk_score <- 
  0.60 * pay_mora_ratio_s +
  0.50 * pay_atraso_max_s +
  0.40 * pay_atraso_prom_s -
  0.40 * pay_ratio_mean_s +
  0.50 * pay_flag_30_s +
  0.80 * pay_flag_60_s

# Escalar behavior_risk_score
behavior_risk_score <- safe_scale(behavior_risk_score)

# 3B.3 Combinar ambos scores en predictor lineal
# Comportamiento tiene más peso que aplicación
lin_pred <- -2.2 + 
  1.1 * app_risk_score +       # aplicación aporta, pero menos
  1.8 * behavior_risk_score +  # comportamiento muy relevante
  rnorm(n, mean = 0, sd = 0.7) # ruido

# 3B.4 Convertir a probabilidad usando función logística
p_default_raw <- plogis(lin_pred)

# 3B.5 Recalibrar para tasa de default ≈ 10%
tasa_objetivo <- 0.10
tasa_actual   <- mean(p_default_raw)

ajuste <- tasa_objetivo / max(tasa_actual, 1e-6)
p_default_adj <- p_default_raw * ajuste

# Limitar para evitar extremos
p_default_adj <- pmin(pmax(p_default_adj, 0.001), 0.80)

# 3B.6 Sobrescribir flag_default_new con nuevo target simulado
set.seed(123)  # reproducible
df$flag_default_new <- rbinom(n, size = 1, prob = p_default_adj)

cat("Tasa de default objetivo:", tasa_objetivo, "\n")
cat("Tasa de default lograda :", round(mean(df$flag_default_new), 4), "\n")
cat("Rango p_default_adj: [", round(min(p_default_adj), 4), 
    ",", round(max(p_default_adj), 4), "]\n")

# 3B.7 Eliminar columnas auxiliares de esta sección y riesgo_norm
# (no deben entrar en los modelos)
df <- df %>%
  select(-any_of(c("riesgo_norm")))

cat("flag_default_new re-simulado exitosamente.\n")

# ============================================================
# 3. Feature engineering común (Application + Behavioral)
# ============================================================

# 3.1 Ratios derivados (ahora usando las NUEVAS variables de Buró)
df <- df %>%
  mutate(
    # Ratio de utilización de crédito respecto a ingreso anual
    credit_utilization_ratio2 = credit_monto_total / pmax(ingreso_anual, 1),
    
    # Índice de estrés de pagos (mora promedio / número de periodos)
    payment_stress_index = pay_atraso_promedio / pmax(pay_num_periodos, 1),
    
    # Carga de servicio de deuda (cuota mensual / ingreso mensual)
    debt_service_burden = app_cuota_mensual / pmax(ingreso_anual / 12, 1),
    
    # Transformaciones log
    log_ingreso_anual = log1p(ingreso_anual),
    log_credit_monto_total = log1p(credit_monto_total),
    log_credit_pagos_atrasados = log1p(credit_pagos_atrasados)
  )

# ============================================================
# 4. Convertir variables categóricas a factor
# ============================================================

cat_cols <- c(
  "split",
  "app_proposito_prestamo",
  "app_categoria_riesgo",
  "codigo_pais",
  "genero",
  "estado_civil",
  "nivel_educativo",
  "situacion_vivienda",
  "tipo_empleo"
)

cat_cols <- intersect(cat_cols, names(df))
df[cat_cols] <- lapply(df[cat_cols], factor)

if ("ocupacion" %in% names(df)) {
  df <- df %>% select(-ocupacion)
}

# ============================================================
# 5. Definir variables para cada modelo
# ============================================================

target_col <- "flag_default_new"
split_col  <- "split"

# --- Application features ---
# Solo variables de aplicación + sociodemográficas + Buró regenerado
# NO incluir variables pay_* (comportamiento)
app_vars <- c(
  # Application / socio-demográfico
  "app_monto_solicitado",
  "app_duracion_meses",
  "app_tasa_interes_ofrecida",
  "app_cuota_mensual",
  "app_ratio_dti",
  "app_ratio_monto_ingreso",
  "app_categoria_riesgo",
  "app_pd_estimada",
  "app_indicador_incumplimiento",
  "codigo_pais",
  "edad",
  "genero",
  "estado_civil",
  "nivel_educativo",
  "dependientes",
  "duracion_residencia",
  "situacion_vivienda",
  "calificacion_region",
  "antiguedad_laboral",
  "tipo_empleo",
  "ingreso_anual",
  "ingreso_verificado",
  "indice_estabilidad_ingreso",
  
  # Documentación / KYC
  "doc_valid_address",
  "doc_flag_duplicado",
  "doc_flag_inconsistencias",
  "doc_avg_confianza",
  "doc_max_alteracion",
  "doc_avg_alteracion",
  
  # Buró REGENERADO (sin leakage)
  "credit_score_promedio",
  "credit_incumplimientos_previos",
  "credit_num_creditos",
  "credit_monto_total",
  "credit_morosidad_max",
  "credit_monto_promedio",
  "credit_tasa_media",
  "credit_utilizacion_media",
  "credit_pagos_atrasados",
  
  # Features derivados
  "credit_utilization_ratio2",
  "debt_service_burden",
  "log_ingreso_anual",
  "log_credit_monto_total"
  # NOTA: flag_tiene_buro se añade después de crearlo en sección 5B.4
)

app_vars <- intersect(app_vars, names(df))

# --- Behavioral features ---
# Incluye variables de pago + Buró + KYC + derivados
beh_vars <- c(
  # Pagos (comportamiento histórico)
  "pay_num_periodos",
  "pay_total_facturado",
  "pay_total_pagado",
  "pay_ratio_mean",
  "pay_atraso_promedio",
  "pay_atraso_max",
  "pay_flag_30",
  "pay_flag_60",
  "pay_flag_prepago",
  "pay_mora_ratio",
  "pay_gap_pagado_vs_facturado",
  
  # Buró REGENERADO
  "credit_num_creditos",
  "credit_monto_total",
  "credit_monto_promedio",
  "credit_tasa_media",
  "credit_morosidad_max",
  "credit_utilizacion_media",
  "credit_pagos_atrasados",
  "credit_incumplimientos_previos",
  "credit_score_promedio",
  
  # Doc / KYC
  "doc_valid_address",
  "doc_flag_duplicado",
  "doc_flag_inconsistencias",
  "doc_avg_confianza",
  "doc_max_alteracion",
  "doc_avg_alteracion",
  
  # Features derivados
  "credit_utilization_ratio2",
  "payment_stress_index",
  "debt_service_burden",
  "log_ingreso_anual",
  "log_credit_monto_total",
  "log_credit_pagos_atrasados"
)

beh_vars <- intersect(beh_vars, names(df))

# ============================================================
# 5B. Simular disponibilidad de información de buró
#     (HIT = tiene buró / NO-HIT = NA)
# ============================================================

cat("\n--- 5B. Simulando disponibilidad de Buró (HIT/THIN/NO-HIT) ---\n")

porcentaje_con_buro <- 0.65   # 65% tienen buró (HIT)
porcentaje_thinfile <- 0.10   # 10% tienen buró limitado (THIN FILE)

n <- nrow(df)

df$grupo_buro <- sample(
  c("HIT", "THIN", "NO_HIT"),
  size = n,
  replace = TRUE,
  prob = c(
    porcentaje_con_buro,
    porcentaje_thinfile,
    1 - porcentaje_con_buro - porcentaje_thinfile
  )
)

# Variables de buró a afectar
vars_buro <- intersect(
  c(
    "credit_score_promedio",
    "credit_monto_total",
    "credit_monto_promedio",
    "credit_tasa_media",
    "credit_utilizacion_media",
    "credit_incumplimientos_previos",
    "credit_morosidad_max",
    "credit_num_creditos",
    "credit_pagos_atrasados"
  ),
  names(df)
)

# NO HIT → NA total en variables de buró
for (v in vars_buro) {
  df[df$grupo_buro == "NO_HIT", v] <- NA
}

# THIN FILE → valores atenuados y ruido
for (v in vars_buro) {
  if (is.numeric(df[[v]])) {
    mask_thin <- df$grupo_buro == "THIN"
    df[mask_thin, v] <- df[mask_thin, v] * runif(sum(mask_thin), 0.2, 0.6)
  }
}

# HIT → se dejan los valores generados

# 5B.4 Crear flag explícito para Python
df$flag_tiene_buro <- ifelse(df$grupo_buro == "HIT", 1, 0)
df$flag_tiene_buro <- ifelse(df$grupo_buro == "THIN", 1, df$flag_tiene_buro)

# Añadir flag_tiene_buro a app_vars
app_vars <- c(app_vars, "flag_tiene_buro")

cat("Distribución de flag_tiene_buro:\n")
cat("  HIT+THIN (=1):", sum(df$flag_tiene_buro == 1), 
    "(", round(100 * mean(df$flag_tiene_buro == 1), 1), "%)\n")
cat("  NO-HIT (=0):", sum(df$flag_tiene_buro == 0),
    "(", round(100 * mean(df$flag_tiene_buro == 0), 1), "%)\n")

# 5B.5 Limpieza
df$grupo_buro <- NULL

# ============================================================
# 5B.7 Reemplazar NA en variables de buró con -9999
# ============================================================

buro_vars_to_fix <- intersect(
  c(
    "credit_score_promedio",
    "credit_incumplimientos_previos",
    "credit_num_creditos",
    "credit_monto_total",
    "credit_morosidad_max",
    "credit_monto_promedio",
    "credit_tasa_media",
    "credit_utilizacion_media",
    "credit_pagos_atrasados"
  ),
  names(df)
)

cat("\nReemplazando NA por -9999 (valor centinela) en variables de buró...\n")
for (v in buro_vars_to_fix) {
  na_count <- sum(is.na(df[[v]]))
  if (na_count > 0) {
    df[[v]][is.na(df[[v]])] <- -9999
    cat("  -", v, ":", na_count, "NA → -9999\n")
  }
}

# También las variables derivadas
derived_from_buro <- c("credit_utilization_ratio2", "log_credit_monto_total", 
                        "log_credit_pagos_atrasados")
for (v in derived_from_buro) {
  if (v %in% names(df) && is.numeric(df[[v]])) {
    na_count <- sum(is.na(df[[v]]))
    if (na_count > 0) {
      df[[v]][is.na(df[[v]])] <- -9999
      cat("  -", v, ":", na_count, "NA → -9999\n")
    }
  }
}

cat("NA restantes en df:", sum(is.na(df)), "\n")

# ============================================================
# 6. Construir dataset Application (numérico)
# ============================================================

cat("\n--- 6. Construyendo dataset Application ---\n")

df_app <- df %>%
  select(all_of(c(target_col, split_col, app_vars)))

cat("Columnas en df_app:", ncol(df_app), "\n")
cat("Variables (primeras 10):", paste(head(app_vars, 10), collapse = ", "), "...\n")

# model.matrix
df_app_features <- df_app[, setdiff(names(df_app), c(target_col, split_col)), drop = FALSE]

mm_app <- model.matrix(
  ~ . - 1,
  data      = df_app_features,
  na.action = stats::na.pass
)

stopifnot(nrow(mm_app) == nrow(df_app))

application_ready <- data.frame(
  flag_default_new = df_app[[target_col]],
  split            = df_app[[split_col]],
  mm_app,
  check.names = TRUE
)

cat("Application dataset - filas:", nrow(application_ready),
    " columnas:", ncol(application_ready), "\n")

# ============================================================
# 7. Construir dataset Behavioral (numérico)
# ============================================================

cat("\n--- 7. Construyendo dataset Behavioral ---\n")

df_beh <- df %>%
  select(all_of(c(target_col, split_col, beh_vars)))

cat("Columnas en df_beh:", ncol(df_beh), "\n")
cat("Variables (primeras 10):", paste(head(beh_vars, 10), collapse = ", "), "...\n")

df_beh_features <- df_beh[, setdiff(names(df_beh), c(target_col, split_col)), drop = FALSE]

mm_beh <- model.matrix(
  ~ . - 1,
  data      = df_beh_features,
  na.action = stats::na.pass
)

stopifnot(nrow(mm_beh) == nrow(df_beh))

behavior_ready <- data.frame(
  flag_default_new = df_beh[[target_col]],
  split            = df_beh[[split_col]],
  mm_beh,
  check.names = TRUE
)

cat("Behavior dataset - filas:", nrow(behavior_ready),
    " columnas:", ncol(behavior_ready), "\n")

# ============================================================
# 8. Guardar CSVs listos para Python
# ============================================================

write.csv(application_ready,
          "application_dataset_ready.csv",
          row.names = FALSE)

write.csv(behavior_ready,
          "behavior_dataset_ready.csv",
          row.names = FALSE)

cat("\n", rep("=", 60), "\n", sep = "")
cat("Round 5 - Generación completada SIN LEAKAGE\n")
cat(rep("=", 60), "\n", sep = "")
cat("\nArchivos generados:\n")
cat("  - application_dataset_ready.csv (", ncol(application_ready), " columnas)\n", sep = "")
cat("  - behavior_dataset_ready.csv (", ncol(behavior_ready), " columnas)\n", sep = "")
cat("\nNOTAS IMPORTANTES:\n")
cat("  - Variables de Buró regeneradas SIN usar flag_default_new\n")
cat("  - flag_default_new re-simulado con riesgo de App + Behavior\n")
cat("  - Desempeño esperado (aprox.):\n")
cat("      * Behavior        : AUC ~ 0.80-0.90\n")
cat("      * Application HIT : AUC ~ 0.70-0.80\n")
cat("      * Application NOHIT: AUC ~ 0.60-0.70\n")
cat("  - flag_tiene_buro incluido para segmentar HIT vs NO-HIT\n")

