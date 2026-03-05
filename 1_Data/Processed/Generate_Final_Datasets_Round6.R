# ============================================================
# Generate_Final_Datasets_Round6.R
# ============================================================
# 
# VERSIÓN: Round 6 - Variables de Ventanas Temporales (estilo Fábrica)
# 
# CAMBIOS vs. Round 5:
# 1. Se añaden variables de VENTANAS TEMPORALES para mora y pagos:
#    - mora_max_3m, mora_max_6m, mora_max_12m (mora máxima en últimos N meses)
#    - mora_min_3m, mora_min_6m, mora_min_12m (mora mínima)
#    - mora_prom_3m, mora_prom_6m, mora_prom_12m (mora promedio)
#    - meses_atraso_mayor_0_ult_6m, meses_atraso_mayor_30_ult_6m, etc.
#    - reduccion_saldo_3m, reduccion_saldo_6m, reduccion_saldo_12m
#    - tendencia_mora (mejorando/empeorando)
# 
# 2. Estas variables capturan TENDENCIAS en el comportamiento de pago,
#    lo cual mejora la capacidad predictiva del modelo Behavior.
# 
# 3. Se mantiene toda la lógica de Round 5:
#    - Regeneración de Buró sin leakage
#    - Re-simulación de flag_default_new
#    - Simulación HIT/THIN/NO-HIT
# 
# NOTA: Como no tenemos datos históricos mensuales granulares,
# las ventanas temporales se SIMULAN a partir de las variables
# agregadas existentes (pay_*) + ruido, manteniendo consistencia.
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
cat("Round 6 - Generación de Datasets con VENTANAS TEMPORALES\n")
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
  "flag_default",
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

cat("\n--- 3A. Regenerando variables de Buró sin leakage ---\n")

# 3A.1 Eliminar variables de Buró originales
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

# 3A.2 Función auxiliar para escalar
safe_scale <- function(x) {
  x_clean <- ifelse(is.na(x), median(x, na.rm = TRUE), x)
  if (sd(x_clean, na.rm = TRUE) == 0) return(rep(0, length(x)))
  as.numeric(scale(x_clean))
}

n <- nrow(df)

# 3A.3 Crear riesgo latente
df <- df %>%
  mutate(
    app_ratio_dti_s         = safe_scale(app_ratio_dti),
    app_ratio_monto_ingreso_s = safe_scale(app_ratio_monto_ingreso),
    log_ingreso_s           = safe_scale(log1p(pmax(ingreso_anual, 0))),
    indice_estabilidad_s    = safe_scale(indice_estabilidad_ingreso),
    antiguedad_laboral_s    = safe_scale(antiguedad_laboral),
    edad_s                  = safe_scale(edad),
    dependientes_s          = safe_scale(dependientes)
  )

df$riesgo_latente <- with(df,
  0.50 * app_ratio_dti_s +
  0.40 * app_ratio_monto_ingreso_s -
  0.40 * indice_estabilidad_s -
  0.30 * log_ingreso_s -
  0.25 * antiguedad_laboral_s -
  0.10 * edad_s +
  0.15 * dependientes_s +
  rnorm(n, mean = 0, sd = 1.0)
)

df$riesgo_norm <- pmin(pmax(pnorm(df$riesgo_latente), 0.001), 0.999)

cat("Riesgo latente creado - Rango: [",
    round(min(df$riesgo_norm), 4), ",", round(max(df$riesgo_norm), 4), "]\n")

# 3A.4 Generar NUEVAS variables de Buró
cat("Generando nuevas variables de Buró...\n")

df$credit_score_promedio <- round(300 + 550 * (1 - df$riesgo_norm) + rnorm(n, 0, 30))
df$credit_score_promedio <- pmin(pmax(df$credit_score_promedio, 300), 850)

df$credit_num_creditos <- pmax(rpois(n, lambda = 1 + 4 * (1 - df$riesgo_norm)), 0)

df$credit_monto_total <- exp(
  log1p(pmax(df$ingreso_anual, 1000)) * runif(n, 0.25, 0.55)
) * runif(n, 0.4, 1.8)
df$credit_monto_total <- pmax(df$credit_monto_total, 0)

df$credit_monto_promedio <- ifelse(
  df$credit_num_creditos > 0,
  df$credit_monto_total / df$credit_num_creditos,
  0
)

df$credit_morosidad_max <- rpois(n, lambda = 1 + 5 * df$riesgo_norm)
df$credit_pagos_atrasados <- rpois(n, lambda = 0.5 + 3 * df$riesgo_norm)
df$credit_incumplimientos_previos <- rbinom(n, size = 3, prob = df$riesgo_norm * 0.6)

df$credit_tasa_media <- pmin(pmax(
  0.08 + 0.25 * df$riesgo_norm + rnorm(n, 0, 0.03),
  0.05), 0.50)

df$credit_utilizacion_media <- pmin(pmax(
  0.3 + 0.5 * df$riesgo_norm + rnorm(n, 0, 0.15),
  0.0), 1.0)

# 3A.5 Eliminar columnas auxiliares (conservar riesgo_norm)
cols_auxiliares <- c(
  "app_ratio_dti_s", "app_ratio_monto_ingreso_s", "log_ingreso_s",
  "indice_estabilidad_s", "antiguedad_laboral_s", "edad_s", "dependientes_s",
  "riesgo_latente"
)
cols_auxiliares <- intersect(cols_auxiliares, names(df))
df <- df %>% select(-all_of(cols_auxiliares))

cat("Nuevas variables de Buró listas.\n")

# ============================================================
# 3C. GENERAR VARIABLES DE VENTANAS TEMPORALES (ESTILO FÁBRICA)
# ============================================================
# 
# Como no tenemos datos históricos mensuales granulares, 
# SIMULAMOS las ventanas temporales a partir de las variables
# agregadas existentes (pay_*) + correlación + ruido.
# 
# Esto crea variables que capturan TENDENCIAS en el comportamiento.
# ============================================================

cat("\n--- 3C. Generando variables de VENTANAS TEMPORALES ---\n")

n <- nrow(df)

# Función para generar variación temporal realista
generate_window_var <- function(base_var, window_months, type = "max", noise_sd = 0.2) {
  # Más meses = más variación acumulada
  factor <- sqrt(window_months / 12)
  noise <- rnorm(length(base_var), 0, noise_sd * factor)
  
  if (type == "max") {
    # El máximo tiende a ser >= valor actual
    result <- base_var * (1 + abs(noise) * 0.5)
  } else if (type == "min") {
    # El mínimo tiende a ser <= valor actual
    result <- base_var * pmax(0.3, 1 - abs(noise) * 0.7)
  } else if (type == "mean") {
    # El promedio está cerca del valor actual
    result <- base_var * (1 + noise * 0.3)
  }
  
  return(pmax(result, 0))
}

# --- Variables base de mora ---
pay_atraso_base <- ifelse(is.na(df$pay_atraso_promedio), 0, df$pay_atraso_promedio)
pay_atraso_max_base <- ifelse(is.na(df$pay_atraso_max), 0, df$pay_atraso_max)
pay_mora_ratio_base <- ifelse(is.na(df$pay_mora_ratio), 0, df$pay_mora_ratio)
pay_num_periodos_base <- ifelse(is.na(df$pay_num_periodos), 12, pmax(df$pay_num_periodos, 1))

# ============================================================
# MORA MÁXIMA en ventanas temporales
# ============================================================
df$mora_max_3m <- generate_window_var(pay_atraso_max_base, 3, "max", 0.3)
df$mora_max_6m <- generate_window_var(pay_atraso_max_base, 6, "max", 0.25)
df$mora_max_12m <- generate_window_var(pay_atraso_max_base, 12, "max", 0.2)
df$mora_max_24m <- generate_window_var(pay_atraso_max_base, 24, "max", 0.15)

# Asegurar consistencia: mora_max_3m <= mora_max_6m <= mora_max_12m <= mora_max_24m
df$mora_max_6m <- pmax(df$mora_max_6m, df$mora_max_3m)
df$mora_max_12m <- pmax(df$mora_max_12m, df$mora_max_6m)
df$mora_max_24m <- pmax(df$mora_max_24m, df$mora_max_12m)

# ============================================================
# MORA MÍNIMA en ventanas temporales
# ============================================================
df$mora_min_3m <- generate_window_var(pay_atraso_base, 3, "min", 0.4)
df$mora_min_6m <- generate_window_var(pay_atraso_base, 6, "min", 0.35)
df$mora_min_12m <- generate_window_var(pay_atraso_base, 12, "min", 0.3)

# Asegurar consistencia: mora_min_3m >= mora_min_6m >= mora_min_12m
df$mora_min_6m <- pmin(df$mora_min_6m, df$mora_min_3m)
df$mora_min_12m <- pmin(df$mora_min_12m, df$mora_min_6m)

# ============================================================
# MORA PROMEDIO en ventanas temporales
# ============================================================
df$mora_prom_3m <- generate_window_var(pay_atraso_base, 3, "mean", 0.25)
df$mora_prom_6m <- generate_window_var(pay_atraso_base, 6, "mean", 0.2)
df$mora_prom_12m <- generate_window_var(pay_atraso_base, 12, "mean", 0.15)

# ============================================================
# MESES CON ATRASO MAYOR A X DÍAS (conteo)
# ============================================================

# Probabilidad base de tener atraso en un mes dado
prob_atraso_base <- pmin(pay_mora_ratio_base * 0.8 + df$riesgo_norm * 0.3, 0.95)

# Meses con atraso > 0 días
df$meses_atraso_may_0_ult_3m <- rbinom(n, size = 3, prob = prob_atraso_base)
df$meses_atraso_may_0_ult_6m <- df$meses_atraso_may_0_ult_3m + rbinom(n, size = 3, prob = prob_atraso_base * 0.9)
df$meses_atraso_may_0_ult_12m <- df$meses_atraso_may_0_ult_6m + rbinom(n, size = 6, prob = prob_atraso_base * 0.85)

# Meses con atraso > 30 días
prob_atraso_30 <- prob_atraso_base * 0.4
df$meses_atraso_may_30_ult_3m <- rbinom(n, size = 3, prob = prob_atraso_30)
df$meses_atraso_may_30_ult_6m <- df$meses_atraso_may_30_ult_3m + rbinom(n, size = 3, prob = prob_atraso_30 * 0.9)
df$meses_atraso_may_30_ult_12m <- df$meses_atraso_may_30_ult_6m + rbinom(n, size = 6, prob = prob_atraso_30 * 0.85)

# Meses con atraso > 60 días
prob_atraso_60 <- prob_atraso_base * 0.2
df$meses_atraso_may_60_ult_6m <- rbinom(n, size = 6, prob = prob_atraso_60)
df$meses_atraso_may_60_ult_12m <- df$meses_atraso_may_60_ult_6m + rbinom(n, size = 6, prob = prob_atraso_60 * 0.9)

# ============================================================
# REDUCCIÓN DE SALDO (indica pagos regulares)
# ============================================================

# Probabilidad de reducir saldo (clientes buenos lo hacen más)
prob_reduccion <- pmax(0.1, 1 - df$riesgo_norm - pay_mora_ratio_base * 0.5)

df$reduccion_saldo_3m <- rbinom(n, size = 3, prob = prob_reduccion)
df$reduccion_saldo_6m <- df$reduccion_saldo_3m + rbinom(n, size = 3, prob = prob_reduccion * 0.95)
df$reduccion_saldo_12m <- df$reduccion_saldo_6m + rbinom(n, size = 6, prob = prob_reduccion * 0.9)

# ============================================================
# TENDENCIA DE MORA (mejorando vs empeorando)
# ============================================================

# Diferencia entre mora reciente y mora histórica
# Positivo = empeorando, Negativo = mejorando
df$tendencia_mora <- (df$mora_prom_3m - df$mora_prom_12m) / pmax(df$mora_prom_12m, 1)
df$tendencia_mora <- pmin(pmax(df$tendencia_mora, -1), 2)  # Limitar extremos

# Flag binario: ¿está empeorando?
df$mora_empeorando <- ifelse(df$tendencia_mora > 0.1, 1, 0)

# ============================================================
# VOLATILIDAD DE MORA (variabilidad en el comportamiento)
# ============================================================
df$volatilidad_mora <- (df$mora_max_12m - df$mora_min_12m) / pmax(df$mora_prom_12m, 1)
df$volatilidad_mora <- pmin(df$volatilidad_mora, 5)  # Limitar extremos

# ============================================================
# RATIO DE CONSISTENCIA DE PAGOS
# ============================================================
df$ratio_consistencia_pago <- df$reduccion_saldo_12m / 12
df$ratio_consistencia_pago <- pmin(df$ratio_consistencia_pago, 1)

cat("Variables de ventanas temporales generadas:\n")
cat("  - Mora máxima: mora_max_3m, mora_max_6m, mora_max_12m, mora_max_24m\n")
cat("  - Mora mínima: mora_min_3m, mora_min_6m, mora_min_12m\n")
cat("  - Mora promedio: mora_prom_3m, mora_prom_6m, mora_prom_12m\n")
cat("  - Meses con atraso: meses_atraso_may_*_ult_*m (9 variables)\n")
cat("  - Reducción saldo: reduccion_saldo_3m, 6m, 12m\n")
cat("  - Tendencias: tendencia_mora, mora_empeorando, volatilidad_mora\n")
cat("  - Consistencia: ratio_consistencia_pago\n")

# ============================================================
# 3B. Re-simular flag_default_new
# ============================================================

cat("\n--- 3B. Re-simulando flag_default_new ---\n")

n <- nrow(df)

# Score de riesgo de aplicación
app_risk_score <- safe_scale(df$riesgo_norm)

# Score de comportamiento usando variables originales + nuevas ventanas
pay_ratio_mean_s   <- if ("pay_ratio_mean" %in% names(df)) safe_scale(df$pay_ratio_mean) else rep(0, n)
pay_atraso_max_s   <- if ("pay_atraso_max" %in% names(df)) safe_scale(df$pay_atraso_max) else rep(0, n)
pay_mora_ratio_s   <- if ("pay_mora_ratio" %in% names(df)) safe_scale(df$pay_mora_ratio) else rep(0, n)
pay_atraso_prom_s  <- if ("pay_atraso_promedio" %in% names(df)) safe_scale(df$pay_atraso_promedio) else rep(0, n)
pay_flag_30_s      <- if ("pay_flag_30" %in% names(df)) ifelse(df$pay_flag_30 == 1, 1, 0) else rep(0, n)
pay_flag_60_s      <- if ("pay_flag_60" %in% names(df)) ifelse(df$pay_flag_60 == 1, 1, 0) else rep(0, n)

# Incluir variables de ventanas temporales en el score
mora_max_12m_s <- safe_scale(df$mora_max_12m)
meses_atraso_60_s <- safe_scale(df$meses_atraso_may_60_ult_12m)
tendencia_s <- safe_scale(df$tendencia_mora)
reduccion_s <- safe_scale(df$reduccion_saldo_12m)

behavior_risk_score <- 
  0.50 * pay_mora_ratio_s +
  0.40 * pay_atraso_max_s +
  0.30 * pay_atraso_prom_s -
  0.35 * pay_ratio_mean_s +
  0.40 * pay_flag_30_s +
  0.70 * pay_flag_60_s +
  0.35 * mora_max_12m_s +
  0.50 * meses_atraso_60_s +
  0.25 * tendencia_s -
  0.30 * reduccion_s

behavior_risk_score <- safe_scale(behavior_risk_score)

# Combinar scores
lin_pred <- -2.2 + 
  1.0 * app_risk_score +
  1.9 * behavior_risk_score +
  rnorm(n, mean = 0, sd = 0.65)

p_default_raw <- plogis(lin_pred)

# Recalibrar a ~10%
tasa_objetivo <- 0.10
tasa_actual   <- mean(p_default_raw)
ajuste <- tasa_objetivo / max(tasa_actual, 1e-6)
p_default_adj <- pmin(pmax(p_default_raw * ajuste, 0.001), 0.80)

set.seed(123)
df$flag_default_new <- rbinom(n, size = 1, prob = p_default_adj)

cat("Tasa de default objetivo:", tasa_objetivo, "\n")
cat("Tasa de default lograda :", round(mean(df$flag_default_new), 4), "\n")

# Eliminar riesgo_norm
df <- df %>% select(-any_of(c("riesgo_norm")))

cat("flag_default_new re-simulado exitosamente.\n")

# ============================================================
# 3. Feature engineering común
# ============================================================

df <- df %>%
  mutate(
    credit_utilization_ratio2 = credit_monto_total / pmax(ingreso_anual, 1),
    payment_stress_index = pay_atraso_promedio / pmax(pay_num_periodos, 1),
    debt_service_burden = app_cuota_mensual / pmax(ingreso_anual / 12, 1),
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

# --- Application features (sin ventanas temporales de behavior) ---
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
  
  # Buró REGENERADO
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
)

app_vars <- intersect(app_vars, names(df))

# --- Behavioral features (CON ventanas temporales) ---
beh_vars <- c(
  # Pagos (comportamiento histórico original)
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
  
  # *** NUEVAS VARIABLES DE VENTANAS TEMPORALES ***
  # Mora máxima
  "mora_max_3m",
  "mora_max_6m",
  "mora_max_12m",
  "mora_max_24m",
  # Mora mínima
  "mora_min_3m",
  "mora_min_6m",
  "mora_min_12m",
  # Mora promedio
  "mora_prom_3m",
  "mora_prom_6m",
  "mora_prom_12m",
  # Meses con atraso > 0
  "meses_atraso_may_0_ult_3m",
  "meses_atraso_may_0_ult_6m",
  "meses_atraso_may_0_ult_12m",
  # Meses con atraso > 30
  "meses_atraso_may_30_ult_3m",
  "meses_atraso_may_30_ult_6m",
  "meses_atraso_may_30_ult_12m",
  # Meses con atraso > 60
  "meses_atraso_may_60_ult_6m",
  "meses_atraso_may_60_ult_12m",
  # Reducción de saldo
  "reduccion_saldo_3m",
  "reduccion_saldo_6m",
  "reduccion_saldo_12m",
  # Tendencias
  "tendencia_mora",
  "mora_empeorando",
  "volatilidad_mora",
  "ratio_consistencia_pago",
  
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
# 5B. Simular disponibilidad de buró (HIT/THIN/NO-HIT)
# ============================================================

cat("\n--- 5B. Simulando disponibilidad de Buró ---\n")

porcentaje_con_buro <- 0.65
porcentaje_thinfile <- 0.10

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

# ============================================================
# REGLAS ACTUALIZADAS PARA HIT / THIN / NO-HIT
# ============================================================
# 
# NO_HIT (sin buró): Variables = 0 (no NA ni -9999)
#   Un no bancarizado realmente tiene 0 créditos, 0 monto, etc.
#   Esto es información real, no un valor faltante.
# 
# THIN (buró limitado): Atenuar fuerte (0.05-0.3) + ruido
#   Historial crediticio muy corto o con pocos datos.
# 
# HIT (buró completo): Mantener valores originales
# ============================================================

cat("\nAplicando reglas HIT/THIN/NO-HIT:\n")

# --- NO_HIT: Valores = 0 (persona sin historial crediticio) ---
mask_nohit <- df$grupo_buro == "NO_HIT"
n_nohit <- sum(mask_nohit)

df[mask_nohit, "credit_score_promedio"] <- 0
df[mask_nohit, "credit_monto_total"] <- 0
df[mask_nohit, "credit_monto_promedio"] <- 0
df[mask_nohit, "credit_num_creditos"] <- 0
df[mask_nohit, "credit_morosidad_max"] <- 0
df[mask_nohit, "credit_pagos_atrasados"] <- 0
df[mask_nohit, "credit_utilizacion_media"] <- 0
df[mask_nohit, "credit_incumplimientos_previos"] <- 0
df[mask_nohit, "credit_tasa_media"] <- 0

cat("  NO_HIT:", n_nohit, "registros → variables de buró = 0\n")

# --- THIN FILE: Atenuar fuerte (0.05-0.3) + ruido ---
mask_thin <- df$grupo_buro == "THIN"
n_thin <- sum(mask_thin)

for (v in vars_buro) {
  if (is.numeric(df[[v]])) {
    # Atenuación más fuerte: multiplicar por 0.05-0.3
    df[mask_thin, v] <- df[mask_thin, v] * runif(n_thin, 0.05, 0.30)
  }
}

cat("  THIN:", n_thin, "registros → valores atenuados (×0.05-0.30)\n")

# --- HIT: Mantener valores originales ---
n_hit <- sum(df$grupo_buro == "HIT")
cat("  HIT:", n_hit, "registros → valores originales\n")

df$flag_tiene_buro <- ifelse(df$grupo_buro == "HIT", 1, 0)
df$flag_tiene_buro <- ifelse(df$grupo_buro == "THIN", 1, df$flag_tiene_buro)

app_vars <- c(app_vars, "flag_tiene_buro")

cat("Distribución de flag_tiene_buro:\n")
cat("  HIT+THIN (=1):", sum(df$flag_tiene_buro == 1), 
    "(", round(100 * mean(df$flag_tiene_buro == 1), 1), "%)\n")
cat("  NO-HIT (=0):", sum(df$flag_tiene_buro == 0),
    "(", round(100 * mean(df$flag_tiene_buro == 0), 1), "%)\n")

df$grupo_buro <- NULL

# ============================================================
# 5B.7 Verificar que no hay NA en variables de buró
# ============================================================
# Ya no se usa -9999. Ahora:
#   - NO_HIT tiene valores = 0 (real, no faltante)
#   - THIN tiene valores atenuados
#   - HIT tiene valores completos

# Recalcular variables derivadas para NO_HIT (que ahora tienen base 0)
mask_nohit <- df$flag_tiene_buro == 0
df[mask_nohit, "credit_utilization_ratio2"] <- 0
df[mask_nohit, "log_credit_monto_total"] <- 0
df[mask_nohit, "log_credit_pagos_atrasados"] <- 0

# Verificar NA
na_count <- sum(is.na(df[, vars_buro]))
if (na_count > 0) {
  cat("\nADVERTENCIA: Aún hay", na_count, "NA en variables de buró\n")
} else {
  cat("\nVariables de buró sin NA (NO_HIT=0, THIN=atenuado, HIT=original)\n")
}

cat("NA restantes en df:", sum(is.na(df)), "\n")

# ============================================================
# 6. Construir dataset Application
# ============================================================

cat("\n--- 6. Construyendo dataset Application ---\n")

df_app <- df %>%
  select(all_of(c(target_col, split_col, app_vars)))

cat("Columnas en df_app:", ncol(df_app), "\n")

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
# 7. Construir dataset Behavioral
# ============================================================

cat("\n--- 7. Construyendo dataset Behavioral ---\n")

df_beh <- df %>%
  select(all_of(c(target_col, split_col, beh_vars)))

cat("Columnas en df_beh:", ncol(df_beh), "\n")
cat("  (incluye", sum(grepl("mora_|meses_atraso|reduccion_saldo|tendencia|volatilidad|consistencia", beh_vars)), 
    "variables de ventanas temporales)\n")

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
# 8. Guardar CSVs
# ============================================================

write.csv(application_ready,
          "application_dataset_ready.csv",
          row.names = FALSE)

write.csv(behavior_ready,
          "behavior_dataset_ready.csv",
          row.names = FALSE)

cat("\n", rep("=", 60), "\n", sep = "")
cat("Round 6 - Generación completada con VENTANAS TEMPORALES\n")
cat(rep("=", 60), "\n", sep = "")
cat("\nArchivos generados:\n")
cat("  - application_dataset_ready.csv (", ncol(application_ready), " columnas)\n", sep = "")
cat("  - behavior_dataset_ready.csv (", ncol(behavior_ready), " columnas)\n", sep = "")
cat("\nNUEVAS VARIABLES DE VENTANAS TEMPORALES:\n")
cat("  - mora_max/min/prom en 3M, 6M, 12M, 24M\n")
cat("  - meses_atraso_may_0/30/60 en últimos 3M, 6M, 12M\n")
cat("  - reduccion_saldo en 3M, 6M, 12M\n")
cat("  - tendencia_mora, mora_empeorando, volatilidad_mora\n")
cat("  - ratio_consistencia_pago\n")
cat("\nLÓGICA DE BURÓ MEJORADA:\n")
cat("  - NO_HIT: Variables de buró = 0 (no bancarizado real)\n")
cat("  - THIN: Valores atenuados (×0.05-0.30) + ruido\n")
cat("  - HIT: Valores originales completos\n")
cat("  - Ya NO se usa -9999 como centinela\n")
cat("\nDESEMPEÑO ESPERADO (aprox.):\n")
cat("  * Behavior        : AUC ~ 0.82-0.92 (mejora por ventanas)\n")
cat("  * Application HIT : AUC ~ 0.72-0.82\n")
cat("  * Application NOHIT: AUC ~ 0.58-0.68 (sin buró, más difícil)\n")
cat("\nflag_tiene_buro incluido para segmentar HIT vs NO-HIT\n")

