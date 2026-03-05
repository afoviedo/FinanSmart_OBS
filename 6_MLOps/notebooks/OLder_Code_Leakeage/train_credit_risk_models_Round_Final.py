"""
Script Final de Producción - Round Final
========================================

Este script entrena los modelos finales de producción basados en Round 7:

- **FULL (clientes con historial)**: Ensemble XGB+LGBM
  - ROC AUC: 0.9998, PR AUC: 0.9929
  - Modelo óptimo para decisión automatizada

- **NO_HISTORY (clientes nuevos)**: LightGBM individual
  - ROC AUC: 0.8099, PR AUC: 0.3736
  - Modelo de aproximación con proceso de negocio

Los modelos se guardan como pipelines completos (.joblib) listos para consumo
por bots, agentes y APIs externas.

Uso:
    python train_credit_risk_models_Round_Final.py

Outputs:
    - model_outputs/Round_Final/full/ensemble_full_pipeline.joblib
    - model_outputs/Round_Final/no_history/lightgbm_no_history_pipeline.joblib
    - model_outputs/Round_Final/*/metrics_*.csv
    - model_outputs/Round_Final/*/model_report_*.md
"""

import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier
from sklearn.base import clone
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import joblib


# -------------------------------------------------------------------
# Configuración de paths, logging y dispositivo
# -------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "1_Data" / "Processed"
BASE_OUTPUT_DIR = ROOT_DIR / "6_MLOps" / "notebooks" / "model_outputs" / "Round_Final"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = BASE_OUTPUT_DIR / "training_log_round_final.log"

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

try:
    import torch

    USE_GPU = torch.cuda.is_available()
    DEVICE = "cuda" if USE_GPU else "cpu"
except Exception:
    USE_GPU = False
    DEVICE = "cpu"

logger.info("Dispositivo detectado: %s", DEVICE)


TARGET_COL = "flag_default"
IDENTIFIER_COLS = ["id_cliente", "id_prestamo", "id_solicitud", "nombre_completo"]
AUX_TARGET_COLS = [
    "flag_30_dias",
    "flag_60_dias",
    "flag_90_dias",
    "lgd",
    "ead_en_default",
    "split",
]


# -------------------------------------------------------------------
# Carga y construcción de vistas FULL y NO_HISTORY con FE para NO_HISTORY
# -------------------------------------------------------------------


def load_datasets_full_and_no_history():
    """
    Carga el dataset y prepara las vistas FULL y NO_HISTORY.
    
    FULL: Todas las features disponibles (incluye histórico)
    NO_HISTORY: Solo features disponibles para clientes nuevos (con feature engineering avanzado)
    
    Returns:
        tuple: ((X_full, y_full), (X_no_hist, y_no_hist))
    """
    data_path = DATA_DIR / "training_dataset_unificado.csv"
    if not data_path.exists():
        msg = f"No se encontró el dataset unificado en: {data_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    logger.info("Cargando dataset desde %s", data_path)
    df = pd.read_csv(data_path)

    if TARGET_COL not in df.columns:
        msg = f"La columna target '{TARGET_COL}' no existe en el dataset."
        logger.error(msg)
        raise KeyError(msg)

    # Eliminar columnas identificadoras / auxiliares
    drop_cols = [c for c in IDENTIFIER_COLS + AUX_TARGET_COLS if c in df.columns]
    df_model = df.drop(columns=drop_cols, errors="ignore").copy()

    logger.info(
        "Dataset base Round Final. Registros: %s, Features: %s",
        df_model.shape[0],
        df_model.shape[1],
    )

    y_full = df_model[TARGET_COL].astype(int)
    X_full = df_model.drop(columns=[TARGET_COL])

    # NO_HISTORY: eliminar variables históricas + variables de fuga / solo históricas
    history_prefixes = ("pay_", "credit_")
    history_cols = [c for c in X_full.columns if c.startswith(history_prefixes)]

    leak_like_cols = [
        "app_pd_estimada",
        "app_indicador_incumplimiento",
        "app_categoria_riesgo",
        "id_nacional",
        "es_cliente_nuevo",
    ]

    drop_no_hist = history_cols + [c for c in leak_like_cols if c in X_full.columns]
    X_no_hist = X_full.drop(columns=drop_no_hist, errors="ignore").copy()
    y_no_hist = y_full.copy()

    # Feature engineering avanzado SOLO para NO_HISTORY (basado en Round 7)
    logger.info("Aplicando feature engineering avanzado a NO_HISTORY")

    # Ratios financieros
    if {"app_cuota_mensual", "ingreso_verificado"}.issubset(X_no_hist.columns):
        X_no_hist["ratio_cuota_ingreso"] = X_no_hist["app_cuota_mensual"] / (
            X_no_hist["ingreso_verificado"].replace(0, np.nan).fillna(0) + 1
        )
    if {"app_monto_solicitado", "ingreso_verificado"}.issubset(X_no_hist.columns):
        X_no_hist["ratio_monto_ingreso"] = X_no_hist["app_monto_solicitado"] / (
            X_no_hist["ingreso_verificado"].replace(0, np.nan).fillna(0) + 1
        )
    if {"dependientes", "ingreso_anual"}.issubset(X_no_hist.columns):
        X_no_hist["ratio_dependientes_carga"] = X_no_hist["dependientes"] / (
            X_no_hist["ingreso_anual"].replace(0, np.nan).fillna(0) + 1
        )

    # Scores de riesgo y consistencia de documentos
    if {
        "doc_avg_alteracion",
        "doc_total",
        "doc_flag_inconsistencias",
    }.issubset(X_no_hist.columns):
        X_no_hist["doc_risk_score"] = (
            X_no_hist["doc_avg_alteracion"]
            * X_no_hist["doc_total"]
            * (1 + X_no_hist["doc_flag_inconsistencias"])
        )
    if {"doc_avg_confianza", "doc_max_alteracion"}.issubset(X_no_hist.columns):
        X_no_hist["doc_consistency_score"] = X_no_hist["doc_avg_confianza"] / (
            1 + X_no_hist["doc_max_alteracion"]
        )

    # Timestamp engineering (app_fecha_solicitud)
    if "app_fecha_solicitud" in X_no_hist.columns:
        dt = pd.to_datetime(X_no_hist["app_fecha_solicitud"], errors="coerce")
        X_no_hist["solicitud_mes"] = dt.dt.month.fillna(0).astype(int)
        X_no_hist["solicitud_dia_semana"] = dt.dt.weekday.fillna(0).astype(int)
        X_no_hist["solicitud_hora"] = dt.dt.hour.fillna(0).astype(int)

    logger.info(
        "FULL dataset: Registros=%s, Features=%s",
        X_full.shape[0],
        X_full.shape[1],
    )
    logger.info(
        "NO_HISTORY dataset (con FE): Registros=%s, Features=%s",
        X_no_hist.shape[0],
        X_no_hist.shape[1],
    )

    return (X_full, y_full), (X_no_hist, y_no_hist)


# -------------------------------------------------------------------
# Preprocesadores
# -------------------------------------------------------------------


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Construye el preprocesador para las features.
    
    - OneHotEncoder para variables categóricas
    - Passthrough para variables numéricas
    
    Args:
        X_train: DataFrame de entrenamiento
        
    Returns:
        ColumnTransformer configurado
    """
    categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X_train.columns.difference(categorical_cols).tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat_oh",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                categorical_cols,
            ),
            ("num", "passthrough", numeric_cols),
        ],
        remainder="passthrough",
        sparse_threshold=0.3,  # Mantener sparse si >30% ceros (ahorra memoria)
    )
    return preprocessor


# -------------------------------------------------------------------
# Modelos Finales (Parámetros fijos basados en Round 7)
# -------------------------------------------------------------------


def build_xgboost_full(scale_pos_weight: float) -> XGBClassifier:
    """
    Construye modelo XGBoost para FULL con parámetros optimizados de Round 7.
    
    Args:
        scale_pos_weight: Peso para clase positiva
        
    Returns:
        XGBClassifier configurado
    """
    return XGBClassifier(
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
    )


def build_lightgbm_full(scale_pos_weight: float) -> LGBMClassifier:
    """
    Construye modelo LightGBM para FULL con parámetros optimizados de Round 7.
    
    Args:
        scale_pos_weight: No se usa directamente, se usa class_weight='balanced'
        
    Returns:
        LGBMClassifier configurado
    """
    return LGBMClassifier(
        random_state=42,
        class_weight="balanced",
        objective="binary",
        device="gpu" if USE_GPU else "cpu",
        n_estimators=200,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
    )


def build_lightgbm_no_history(scale_pos_weight: float) -> LGBMClassifier:
    """
    Construye modelo LightGBM para NO_HISTORY con parámetros optimizados de Round 7.
    
    Parámetros del mejor modelo según Round 7:
    - bagging_fraction=0.9
    - feature_fraction=0.7
    - learning_rate=0.03
    - max_depth=10
    - min_child_samples=5
    - n_estimators=400
    - num_leaves=95
    
    Args:
        scale_pos_weight: No se usa directamente, se usa class_weight='balanced'
        
    Returns:
        LGBMClassifier configurado
    """
    return LGBMClassifier(
        random_state=42,
        class_weight="balanced",
        objective="binary",
        device="gpu" if USE_GPU else "cpu",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=95,
        max_depth=10,
        min_child_samples=5,
        feature_fraction=0.7,
        bagging_fraction=0.9,
    )


# -------------------------------------------------------------------
# Entrenamiento y guardado de modelos de producción
# -------------------------------------------------------------------


def train_and_save_full(X_full: pd.DataFrame, y_full: pd.Series):
    """
    Entrena y guarda el modelo FULL (Ensemble XGB+LGBM).
    
    Este es el modelo óptimo para clientes con historial crediticio.
    Proporciona decisión automatizada con alta confianza.
    
    Args:
        X_full: Features completas (incluye histórico)
        y_full: Target (flag_default)
        
    Returns:
        dict: Métricas y resultados del entrenamiento
    """
    logger.info("=== Round Final – Entrenamiento vista: FULL (Ensemble XGB+LGBM) ===")

    output_dir = BASE_OUTPUT_DIR / "full"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_full,
        y_full,
        test_size=0.2,
        random_state=42,
        stratify=y_full,
    )

    # scale_pos_weight
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)
    logger.info("[full] scale_pos_weight: %.2f", scale_pos_weight)

    # Preprocessor
    preprocessor = build_preprocessor(X_train)
    X_train_preprocessed = preprocessor.fit_transform(X_train)
    X_test_preprocessed = preprocessor.transform(X_test)

    # Modelos base (XGBoost y LightGBM)
    logger.info("[full] Entrenando modelos base: XGBoost y LightGBM")
    xgb = build_xgboost_full(scale_pos_weight)
    lgbm = build_lightgbm_full(scale_pos_weight)

    # Entrenar modelos individuales primero
    with tqdm(total=2, desc="Entrenando modelos base FULL") as pbar:
        xgb.fit(X_train_preprocessed, y_train)
        pbar.update(1)
        lgbm.fit(X_train_preprocessed, y_train)
        pbar.update(1)

    # Crear Ensemble (Voting soft)
    logger.info("[full] Creando Ensemble (Voting soft) con XGBoost + LightGBM")
    ensemble_base = VotingClassifier(
        estimators=[
            ("xgb", xgb),
            ("lgbm", lgbm),
        ],
        voting="soft",
        weights=[0.5, 0.5],
    )

    # Entrenar ensemble (re-entrenará los modelos base en conjunto)
    logger.info("[full] Entrenando Ensemble en train completo")
    ensemble_base.fit(X_train_preprocessed, y_train)

    # Crear pipeline completo (preprocessor + ensemble)
    ensemble_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("ensemble", ensemble_base),
        ]
    )

    # Evaluación
    logger.info("[full] Evaluando modelo Ensemble")
    y_pred_train = ensemble_pipeline.predict(X_train)
    y_pred_test = ensemble_pipeline.predict(X_test)
    y_proba_test = ensemble_pipeline.predict_proba(X_test)[:, 1]

    f1_train = f1_score(y_train, y_pred_train)
    f1_test = f1_score(y_test, y_pred_test)
    roc_auc = roc_auc_score(y_test, y_proba_test)
    pr_auc = average_precision_score(y_test, y_proba_test)

    logger.info(
        "[full] Ensemble entrenado. F1 Train: %.4f | F1 Test: %.4f | ROC AUC: %.4f | PR AUC: %.4f",
        f1_train,
        f1_test,
        roc_auc,
        pr_auc,
    )

    # Reporte clasificación
    report = classification_report(y_test, y_pred_test)
    logger.info("[full] Reporte clasificación:\n%s", report)

    # Guardar checkpoint del modelo (pipeline completo: preprocesamiento + modelo)
    model_path = output_dir / "ensemble_full_pipeline.joblib"
    joblib.dump(ensemble_pipeline, model_path)
    logger.info("[full] Pipeline guardado en: %s", model_path)

    # Guardar métricas
    metrics_path = output_dir / "metrics_full.csv"
    pd.DataFrame(
        {
            "dataset": ["full"],
            "model": ["Ensemble_XGB_LGBM"],
            "F1_Train": [f1_train],
            "F1_Test": [f1_test],
            "ROC_AUC": [roc_auc],
            "PR_AUC": [pr_auc],
        }
    ).to_csv(metrics_path, index=False)

    # Generar gráficas
    _generate_plots_full(output_dir, y_test, y_proba_test, y_pred_test)

    # Guardar reporte Markdown
    report_md_path = output_dir / "model_report_full.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# Modelo Final de Producción - FULL (Clientes con Historial)\n\n")
        f.write("## Resumen de Métricas\n\n")
        f.write(f"- **Modelo**: Ensemble (XGBoost + LightGBM)\n")
        f.write(f"- **F1 Train**: **{f1_train:.4f}**\n")
        f.write(f"- **F1 Test**: **{f1_test:.4f}**\n")
        f.write(f"- **ROC AUC**: **{roc_auc:.4f}**\n")
        f.write(f"- **PR AUC**: **{pr_auc:.4f}**\n\n")
        f.write("## Uso del Modelo\n\n")
        f.write("### Cargar modelo:\n\n")
        f.write("```python\n")
        f.write("import joblib\n")
        f.write("model = joblib.load('ensemble_full_pipeline.joblib')\n")
        f.write("```\n\n")
        f.write("### Predecir:\n\n")
        f.write("```python\n")
        f.write("# Input: DataFrame con features del cliente (incluye histórico)\n")
        f.write("proba_default = model.predict_proba(X)[:, 1]  # Probabilidad de default\n")
        f.write("prediccion = model.predict(X)  # 0=bueno, 1=default\n")
        f.write("```\n\n")
        f.write("## Estrategia de Uso\n\n")
        f.write("- ✅ **Decisión automatizada** con alta confianza\n")
        f.write("- ✅ Revisión manual solo en casos especiales (<5%)\n")
        f.write("- ✅ Proceso eficiente y rápido\n\n")
        f.write("## Reporte de Clasificación (Test)\n\n")
        f.write("```\n")
        f.write(report)
        f.write("\n```\n")

    print(f"[FULL] Entrenamiento completado.")
    print(f"[FULL] F1 Test: {f1_test:.4f}, ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
    print(f"[FULL] Modelo guardado en: {model_path}")

    return {
        "dataset_name": "full",
        "y_test": y_test,
        "y_proba_test": y_proba_test,
        "f1_test": f1_test,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "model_path": str(model_path),
    }


def train_and_save_no_history(X_no_hist: pd.DataFrame, y_no_hist: pd.Series):
    """
    Entrena y guarda el modelo NO_HISTORY (LightGBM individual).
    
    Este es el modelo de aproximación para clientes nuevos (sin historial).
    Requiere proceso de negocio robusto alrededor (revisión manual, reglas).
    
    Args:
        X_no_hist: Features sin histórico (con feature engineering avanzado)
        y_no_hist: Target (flag_default)
        
    Returns:
        dict: Métricas y resultados del entrenamiento
    """
    logger.info("=== Round Final – Entrenamiento vista: NO_HISTORY (LightGBM) ===")

    output_dir = BASE_OUTPUT_DIR / "no_history"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_no_hist,
        y_no_hist,
        test_size=0.2,
        random_state=42,
        stratify=y_no_hist,
    )

    # scale_pos_weight
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)
    logger.info("[no_history] scale_pos_weight: %.2f", scale_pos_weight)

    # Preprocessor
    preprocessor = build_preprocessor(X_train)

    # Modelo LightGBM (parámetros optimizados de Round 7)
    logger.info("[no_history] Entrenando modelo LightGBM")
    lgbm = build_lightgbm_no_history(scale_pos_weight)

    # Pipeline completo
    lgbm_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", lgbm),
        ]
    )

    # Entrenamiento
    logger.info("[no_history] Entrenando pipeline completo")
    lgbm_pipeline.fit(X_train, y_train)

    # Evaluación
    logger.info("[no_history] Evaluando modelo LightGBM")
    y_pred_train = lgbm_pipeline.predict(X_train)
    y_pred_test = lgbm_pipeline.predict(X_test)
    y_proba_test = lgbm_pipeline.predict_proba(X_test)[:, 1]

    f1_train = f1_score(y_train, y_pred_train)
    f1_test = f1_score(y_test, y_pred_test)
    roc_auc = roc_auc_score(y_test, y_proba_test)
    pr_auc = average_precision_score(y_test, y_proba_test)

    logger.info(
        "[no_history] LightGBM entrenado. F1 Train: %.4f | F1 Test: %.4f | ROC AUC: %.4f | PR AUC: %.4f",
        f1_train,
        f1_test,
        roc_auc,
        pr_auc,
    )

    # Reporte clasificación
    report = classification_report(y_test, y_pred_test)
    logger.info("[no_history] Reporte clasificación:\n%s", report)

    # Guardar checkpoint del modelo (pipeline completo: preprocesamiento + modelo)
    model_path = output_dir / "lightgbm_no_history_pipeline.joblib"
    joblib.dump(lgbm_pipeline, model_path)
    logger.info("[no_history] Pipeline guardado en: %s", model_path)

    # Guardar métricas
    metrics_path = output_dir / "metrics_no_history.csv"
    pd.DataFrame(
        {
            "dataset": ["no_history"],
            "model": ["LightGBM"],
            "F1_Train": [f1_train],
            "F1_Test": [f1_test],
            "ROC_AUC": [roc_auc],
            "PR_AUC": [pr_auc],
        }
    ).to_csv(metrics_path, index=False)

    # Generar gráficas
    _generate_plots_no_history(output_dir, y_test, y_proba_test, y_pred_test)

    # Guardar reporte Markdown
    report_md_path = output_dir / "model_report_no_history.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# Modelo Final de Producción - NO_HISTORY (Clientes Nuevos)\n\n")
        f.write("## Resumen de Métricas\n\n")
        f.write(f"- **Modelo**: LightGBM Individual\n")
        f.write(f"- **F1 Train**: **{f1_train:.4f}**\n")
        f.write(f"- **F1 Test**: **{f1_test:.4f}**\n")
        f.write(f"- **ROC AUC**: **{roc_auc:.4f}**\n")
        f.write(f"- **PR AUC**: **{pr_auc:.4f}**\n\n")
        f.write("## Uso del Modelo\n\n")
        f.write("### Cargar modelo:\n\n")
        f.write("```python\n")
        f.write("import joblib\n")
        f.write("model = joblib.load('lightgbm_no_history_pipeline.joblib')\n")
        f.write("```\n\n")
        f.write("### Predecir:\n\n")
        f.write("```python\n")
        f.write("# Input: DataFrame con features del cliente (SIN histórico)\n")
        f.write("# IMPORTANTE: Asegurar que el DataFrame tenga el feature engineering aplicado:\n")
        f.write("# - ratio_cuota_ingreso, ratio_monto_ingreso, ratio_dependientes_carga\n")
        f.write("# - doc_risk_score, doc_consistency_score\n")
        f.write("# - solicitud_mes, solicitud_dia_semana, solicitud_hora\n")
        f.write("proba_default = model.predict_proba(X)[:, 1]  # Probabilidad de default\n")
        f.write("prediccion = model.predict(X)  # 0=bueno, 1=default\n")
        f.write("```\n\n")
        f.write("## Estrategia de Uso\n\n")
        f.write("- ⚠️ **Aproximación de riesgo** con incertidumbre aceptada\n")
        f.write("- ⚠️ Requiere **proceso de negocio robusto** alrededor\n")
        f.write("- ⚠️ Revisión manual obligatoria en zona amarilla (score 0.4-0.7)\n")
        f.write("- ⚠️ Combinar con reglas de negocio y verificación de documentos\n\n")
        f.write("## Umbrales Recomendados\n\n")
        f.write("- **Zona Verde** (Score > 0.7): Aprobar automáticamente\n")
        f.write("- **Zona Amarilla** (0.4 < Score ≤ 0.7): Revisión manual obligatoria\n")
        f.write("- **Zona Roja** (Score ≤ 0.4): Rechazar automáticamente\n\n")
        f.write("**Nota**: Ajustar umbrales según análisis de ganancias/pérdidas.\n\n")
        f.write("## Reporte de Clasificación (Test)\n\n")
        f.write("```\n")
        f.write(report)
        f.write("\n```\n")

    print(f"[NO_HISTORY] Entrenamiento completado.")
    print(f"[NO_HISTORY] F1 Test: {f1_test:.4f}, ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
    print(f"[NO_HISTORY] Modelo guardado en: {model_path}")

    return {
        "dataset_name": "no_history",
        "y_test": y_test,
        "y_proba_test": y_proba_test,
        "f1_test": f1_test,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "model_path": str(model_path),
    }


def _generate_plots_full(output_dir: Path, y_test: pd.Series, y_proba_test: np.ndarray, y_pred_test: np.ndarray):
    """Genera gráficas para modelo FULL."""
    # ROC Curve
    plt.figure(figsize=(7, 6))
    fpr, tpr, _ = roc_curve(y_test, y_proba_test)
    roc_auc = roc_auc_score(y_test, y_proba_test)
    plt.plot(fpr, tpr, label=f"Ensemble (AUC={roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    plt.title("Curva ROC - Modelo FULL (Ensemble XGB+LGBM)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve_full.jpg", dpi=200)
    plt.close()

    # Precision-Recall Curve
    plt.figure(figsize=(7, 6))
    prec, rec, _ = precision_recall_curve(y_test, y_proba_test)
    pr_auc = average_precision_score(y_test, y_proba_test)
    baseline = y_test.mean()
    plt.plot(rec, prec, label=f"Ensemble (AP={pr_auc:.4f})")
    plt.hlines(baseline, 0, 1, colors="k", linestyles="--", label=f"Baseline (pos={baseline:.2f})")
    plt.title("Curva Precision-Recall - Modelo FULL (Ensemble XGB+LGBM)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "pr_curve_full.jpg", dpi=200)
    plt.close()


def _generate_plots_no_history(output_dir: Path, y_test: pd.Series, y_proba_test: np.ndarray, y_pred_test: np.ndarray):
    """Genera gráficas para modelo NO_HISTORY."""
    # ROC Curve
    plt.figure(figsize=(7, 6))
    fpr, tpr, _ = roc_curve(y_test, y_proba_test)
    roc_auc = roc_auc_score(y_test, y_proba_test)
    plt.plot(fpr, tpr, label=f"LightGBM (AUC={roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    plt.title("Curva ROC - Modelo NO_HISTORY (LightGBM)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve_no_history.jpg", dpi=200)
    plt.close()

    # Precision-Recall Curve
    plt.figure(figsize=(7, 6))
    prec, rec, _ = precision_recall_curve(y_test, y_proba_test)
    pr_auc = average_precision_score(y_test, y_proba_test)
    baseline = y_test.mean()
    plt.plot(rec, prec, label=f"LightGBM (AP={pr_auc:.4f})")
    plt.hlines(baseline, 0, 1, colors="k", linestyles="--", label=f"Baseline (pos={baseline:.2f})")
    plt.title("Curva Precision-Recall - Modelo NO_HISTORY (LightGBM)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "pr_curve_no_history.jpg", dpi=200)
    plt.close()


# -------------------------------------------------------------------
# main – ejecutar entrenamiento de ambos modelos
# -------------------------------------------------------------------


def main():
    """
    Función principal que entrena ambos modelos finales de producción.
    
    - FULL: Ensemble XGB+LGBM (clientes con historial)
    - NO_HISTORY: LightGBM individual (clientes nuevos)
    
    Genera checkpoints .joblib listos para consumo por bots/agentes.
    """
    start = datetime.now()
    logger.info("==== Round Final - Inicio %s ====", start.isoformat())
    
    try:
        # Cargar datos
        (X_full, y_full), (X_no_hist, y_no_hist) = load_datasets_full_and_no_history()

        # Entrenar modelo FULL (Ensemble XGB+LGBM)
        logger.info("=" * 60)
        logger.info("Entrenando modelo FULL (Ensemble XGB+LGBM)")
        logger.info("=" * 60)
        res_full = train_and_save_full(X_full, y_full)

        # Entrenar modelo NO_HISTORY (LightGBM)
        logger.info("=" * 60)
        logger.info("Entrenando modelo NO_HISTORY (LightGBM)")
        logger.info("=" * 60)
        res_no_hist = train_and_save_no_history(X_no_hist, y_no_hist)

        # Gráficas comparativas entre modelos FULL y NO_HISTORY
        logger.info("Generando gráficas comparativas FULL vs NO_HISTORY")
        
        # ROC comparativa
        plt.figure(figsize=(8, 6))
        fpr_full, tpr_full, _ = roc_curve(res_full["y_test"], res_full["y_proba_test"])
        fpr_no, tpr_no, _ = roc_curve(res_no_hist["y_test"], res_no_hist["y_proba_test"])
        plt.plot(
            fpr_full,
            tpr_full,
            label=f"FULL - Ensemble (AUC={res_full['roc_auc']:.4f})",
            linewidth=2,
        )
        plt.plot(
            fpr_no,
            tpr_no,
            label=f"NO_HISTORY - LightGBM (AUC={res_no_hist['roc_auc']:.4f})",
            linewidth=2,
        )
        plt.plot([0, 1], [0, 1], "k--", label="Aleatorio", alpha=0.5)
        plt.title("Curvas ROC Comparativas - FULL vs NO_HISTORY (Round Final)")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        roc_cmp_path = BASE_OUTPUT_DIR / "roc_curve_full_vs_no_history.jpg"
        plt.savefig(roc_cmp_path, dpi=200)
        plt.close()

        # PR comparativa
        plt.figure(figsize=(8, 6))
        prec_full, rec_full, _ = precision_recall_curve(
            res_full["y_test"], res_full["y_proba_test"]
        )
        prec_no, rec_no, _ = precision_recall_curve(
            res_no_hist["y_test"], res_no_hist["y_proba_test"]
        )
        plt.plot(
            rec_full,
            prec_full,
            label=f"FULL - Ensemble (AP={res_full['pr_auc']:.4f})",
            linewidth=2,
        )
        plt.plot(
            rec_no,
            prec_no,
            label=f"NO_HISTORY - LightGBM (AP={res_no_hist['pr_auc']:.4f})",
            linewidth=2,
        )
        baseline = res_full["y_test"].mean()
        plt.hlines(
            baseline,
            0,
            1,
            colors="k",
            linestyles="--",
            label=f"Baseline (pos={baseline:.2f})",
            alpha=0.5,
        )
        plt.title("Curvas Precision-Recall Comparativas - FULL vs NO_HISTORY (Round Final)")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        pr_cmp_path = BASE_OUTPUT_DIR / "pr_curve_full_vs_no_history.jpg"
        plt.savefig(pr_cmp_path, dpi=200)
        plt.close()

        # Informe global comparativo
        report_global_path = BASE_OUTPUT_DIR / "model_report_full_vs_no_history.md"
        with open(report_global_path, "w", encoding="utf-8") as f:
            f.write("# Round Final – Comparativa FULL vs NO_HISTORY\n\n")
            f.write("## Resumen de Métricas Finales\n\n")
            f.write("### FULL (Clientes con Historial)\n\n")
            f.write(f"- **Modelo**: Ensemble (XGBoost + LightGBM)\n")
            f.write(f"- **F1 Test**: **{res_full['f1_test']:.4f}**\n")
            f.write(f"- **ROC AUC**: **{res_full['roc_auc']:.4f}**\n")
            f.write(f"- **PR AUC**: **{res_full['pr_auc']:.4f}**\n")
            f.write(f"- **Estrategia**: ✅ Decisión automatizada con alta confianza\n\n")
            f.write("### NO_HISTORY (Clientes Nuevos)\n\n")
            f.write(f"- **Modelo**: LightGBM Individual\n")
            f.write(f"- **F1 Test**: **{res_no_hist['f1_test']:.4f}**\n")
            f.write(f"- **ROC AUC**: **{res_no_hist['roc_auc']:.4f}**\n")
            f.write(f"- **PR AUC**: **{res_no_hist['pr_auc']:.4f}**\n")
            f.write(f"- **Estrategia**: ⚠️ Aproximación de riesgo con proceso de negocio\n\n")
            f.write("## Gráficas Comparativas\n\n")
            f.write("### Curvas ROC FULL vs NO_HISTORY\n\n")
            f.write("![ROC FULL vs NO_HISTORY](roc_curve_full_vs_no_history.jpg)\n\n")
            f.write("### Curvas Precision-Recall FULL vs NO_HISTORY\n\n")
            f.write("![PR FULL vs NO_HISTORY](pr_curve_full_vs_no_history.jpg)\n\n")
            f.write("## Checkpoints para Bots/Agentes\n\n")
            f.write("### Modelo FULL\n\n")
            f.write(f"- **Archivo**: `full/ensemble_full_pipeline.joblib`\n")
            f.write(f"- **Ruta completa**: `{res_full['model_path']}`\n")
            f.write("- **Uso**: Clientes con historial crediticio\n")
            f.write("- **Estrategia**: Decisión automatizada\n\n")
            f.write("### Modelo NO_HISTORY\n\n")
            f.write(f"- **Archivo**: `no_history/lightgbm_no_history_pipeline.joblib`\n")
            f.write(f"- **Ruta completa**: `{res_no_hist['model_path']}`\n")
            f.write("- **Uso**: Clientes nuevos (sin historial)\n")
            f.write("- **Estrategia**: Aproximación de riesgo + proceso de negocio\n\n")
            f.write("## Ejemplo de Uso para Bots/Agentes\n\n")
            f.write("```python\n")
            f.write("import joblib\n")
            f.write("import pandas as pd\n\n")
            f.write("# Cargar modelo según tipo de cliente\n")
            f.write("tiene_historial = True  # o False\n")
            f.write("if tiene_historial:\n")
            f.write("    model = joblib.load('full/ensemble_full_pipeline.joblib')\n")
            f.write("else:\n")
            f.write("    model = joblib.load('no_history/lightgbm_no_history_pipeline.joblib')\n")
            f.write("    # Asegurar que X tiene feature engineering aplicado\n\n")
            f.write("# Predecir\n")
            f.write("X_cliente = pd.DataFrame({...})  # Features del cliente\n")
            f.write("proba_default = model.predict_proba(X_cliente)[:, 1]\n")
            f.write("prediccion = model.predict(X_cliente)\n")
            f.write("```\n\n")
            f.write("## Notas Importantes\n\n")
            f.write("1. Los modelos están listos para producción\n")
            f.write("2. Los pipelines incluyen preprocesamiento completo\n")
            f.write("3. Para NO_HISTORY, asegurar que el feature engineering esté aplicado\n")
            f.write("4. Ajustar umbrales según análisis de ganancias/pérdidas\n")
            f.write("5. Monitorear continuamente en producción\n")

        logger.info("Informe comparativo guardado en: %s", report_global_path)

        # Resumen final
        print("\n" + "=" * 70)
        print("ENTRENAMIENTO FINAL COMPLETADO")
        print("=" * 70)
        print("\nModelos generados:")
        print(f"  ✅ FULL: {res_full['model_path']}")
        print(f"  ✅ NO_HISTORY: {res_no_hist['model_path']}")
        print("\nMétricas finales:")
        print(f"  FULL - ROC AUC: {res_full['roc_auc']:.4f}, PR AUC: {res_full['pr_auc']:.4f}")
        print(f"  NO_HISTORY - ROC AUC: {res_no_hist['roc_auc']:.4f}, PR AUC: {res_no_hist['pr_auc']:.4f}")
        print("\nReportes generados en:")
        print(f"  {BASE_OUTPUT_DIR}")
        print("\n" + "=" * 70)

    except Exception as e:
        logger.exception("Error durante Round Final: %s", e)
        raise
    finally:
        end = datetime.now()
        duration = end - start
        logger.info(
            "==== Round Final - Fin %s (duración: %s) ====", end.isoformat(), duration
        )


if __name__ == "__main__":
    main()
