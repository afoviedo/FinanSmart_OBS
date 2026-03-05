# ======================================================
# 0. Librerías (solo si las necesitas para más adelante)
# ======================================================
# library(dplyr)   # opcional
# library(ggplot2) # opcional, si quieres luego gráficos más pro

set.seed(123)  # para reproducibilidad

# ============================================
# 1. Cargar dataset original
# ============================================

mi_dataset <- read.csv("training_dataset_unificado.csv",
                       header = TRUE,
                       sep = ",",
                       stringsAsFactors = FALSE)

df <- mi_dataset  # trabajamos sobre una copia

# ============================================
# 2. Generar PDs sintéticas realistas por riesgo
#    (modelo dual: Application + Behavioral)
# ============================================

# ---- 2.1 PD Application (riesgo al originar) ----
df$pd_app <- with(df,
                  0.01 +
                    0.05 * (app_ratio_dti > 0.45) +
                    0.04 * (app_ratio_monto_ingreso > 10) +
                    0.03 * (app_tasa_interes_ofrecida > 8) +
                    0.06 * (app_categoria_riesgo %in% c("D", "E")) +
                    0.02 * (tipo_empleo == "Temporal")
)

# ---- 2.2 PD Behavioral (riesgo por comportamiento) ----
df$pd_beh <- with(df,
                  0.02 +
                    0.08 * (pay_flag_30 == 1) +
                    0.15 * (pay_flag_60 == 1) +
                    0.30 * (credit_incumplimientos_previos > 0) +
                    0.10 * (credit_morosidad_max > 50) +
                    0.05 * (credit_score_promedio < 600)
)

# ---- 2.3 Combinar ambas (modelo dual) ----
df$pd_final <- pmin(df$pd_app + df$pd_beh, 0.80)  # límite superior del 80%

# ============================================
# 3. Ajustar tasa global a ~10% de default
# ============================================

target_rate   <- 0.10                         # tasa objetivo de default ~10%
current_rate  <- mean(df$pd_final)            # tasa implícita actual
adj_factor    <- target_rate / current_rate   # factor de ajuste

df$pd_adj <- pmin(df$pd_final * adj_factor, 0.90)  # cap al 90% para evitar extremos

# Generar nuevo flag de default basado en pd_adj
df$flag_default_new <- rbinom(nrow(df), 1, df$pd_adj)

# Verificar tasa resultante
cat("Tasa de default original (flag_default):",
    mean(df$flag_default), "\n")
cat("Tasa de default nueva (flag_default_new):",
    mean(df$flag_default_new), "\n")

# ============================================
# 4. Paso C: visualización rápida antes de entrenar
# ============================================

# Configuración de panel de gráficos (2 x 2)
par(mfrow = c(2, 2))

# 4.1 Histograma de PD ajustada
hist(df$pd_adj,
     main = "Distribución PD ajustada",
     xlab = "PD ajustada",
     col = "lightgray",
     border = "white")

# 4.2 Boxplot PD por default/no default
boxplot(pd_adj ~ flag_default_new,
        data = df,
        main = "PD ajustada por flag_default_new",
        names = c("Buenos (0)", "Malos (1)"),
        ylab = "PD ajustada",
        col = c("lightblue", "salmon"))

# 4.3 Barras: tasa de default por categoría de riesgo
# (si hay muchas categorías, puedes filtrar o reordenar después)
tasa_por_riesgo <- tapply(df$flag_default_new, df$app_categoria_riesgo, mean)
barplot(tasa_por_riesgo,
        main = "Tasa de default por categoría de riesgo",
        ylab = "Tasa de default",
        xlab = "Categoría riesgo",
        col = "orange")

# 4.4 Barras: tasa de default por banditas de score de crédito
# Creamos bandas de score (ejemplo: <600, 600-700, 700-800, >800)
score_band <- cut(df$credit_score_promedio,
                  breaks = c(-Inf, 600, 700, 800, Inf),
                  labels = c("<600", "600-700", "700-800", ">800"),
                  right = FALSE)

tasa_por_band_score <- tapply(df$flag_default_new, score_band, mean)
barplot(tasa_por_band_score,
        main = "Tasa de default por banda de score",
        ylab = "Tasa de default",
        xlab = "Banda de score buró",
        col = "darkseagreen")

# Reset layout
par(mfrow = c(1, 1))

# ============================================
# 5. Guardar nuevo CSV con defaults realistas
# ============================================

# Opción 1: conservar ambos flags (original y nuevo)
# y nuevo dataset para entrenamiento
write.csv(df,
          "training_dataset_unificado_realista.csv",
          row.names = FALSE)

cat("\nNuevo archivo guardado como: training_dataset_unificado_realista.csv\n")
cat("Columnas clave añadidas: pd_app, pd_beh, pd_final, pd_adj, flag_default_new\n")

