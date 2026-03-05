#!/usr/bin/env python3
"""
Round 6 - Modelos de Riesgo Crediticio (3 Vistas + Ventanas Temporales)
========================================================================

Arquitectura de modelos crediticios con tres scorecards independientes:

1. BEHAVIOR Scorecard
   - Entrena sobre behavior_dataset_ready.csv
   - Incluye variables históricas de pago ORIGINALES
   - Incluye NUEVAS variables de VENTANAS TEMPORALES:
     * mora_max_3m, mora_max_6m, mora_max_12m, mora_max_24m
     * mora_min_3m, mora_min_6m, mora_min_12m
     * mora_prom_3m, mora_prom_6m, mora_prom_12m
     * meses_atraso_may_0/30/60 en últimos 3m, 6m, 12m
     * reduccion_saldo_3m, 6m, 12m
     * tendencia_mora, mora_empeorando, volatilidad_mora
     * ratio_consistencia_pago

2. APPLICATION HIT (con buró)
   - Entrena sobre application_dataset_ready.csv
   - Filtra flag_tiene_buro == 1
   - Usa variables de solicitud + buró (valores reales)

3. APPLICATION NO-HIT (sin buró)
   - Entrena sobre application_dataset_ready.csv
   - Filtra flag_tiene_buro == 0
   - Variables de buró = 0 (no bancarizado real, NO usa -9999)
   - Se eliminan columnas credit_* porque son constantes (=0)

CAMBIOS vs Round 4:
- Nuevas variables de ventanas temporales en Behavior (~26 nuevas)
- NO-HIT: buró = 0 (valor real) en lugar de -9999
- Documentación y comentarios actualizados

Modelos: LogisticRegression, RandomForest, XGBoost, LightGBM
Métricas: ROC AUC, Gini, KS, PR AUC, F1, Accuracy, Recall
"""

import gc
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    roc_curve,
    precision_recall_curve,
    accuracy_score,
    recall_score,
    confusion_matrix,
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------
# Configuración de paths, logging y dispositivo
# -------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "1_Data" / "Processed"
BASE_OUTPUT_DIR = ROOT_DIR / "6_MLOps" / "notebooks" / "model_outputs" / "Round_6"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = BASE_OUTPUT_DIR / "training_log_round6.log"

# Configurar logging para archivo y consola
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# Detectar GPU (para XGBoost / LightGBM)
try:
    import torch
    USE_GPU = torch.cuda.is_available()
    DEVICE = "cuda" if USE_GPU else "cpu"
    if USE_GPU:
        logger.info("GPU detectada: %s", torch.cuda.get_device_name(0))
    else:
        logger.info("GPU no disponible, usando CPU")
except Exception as e:
    USE_GPU = False
    DEVICE = "cpu"
    logger.warning("Error al detectar GPU: %s. Usando CPU", e)

# Configuración de matplotlib
try:
    plt.style.use("seaborn-v0_8")
except OSError:
    try:
        plt.style.use("seaborn")
    except OSError:
        plt.style.use("default")
sns.set_palette("husl")

# -------------------------------------------------------------------
# Constantes
# -------------------------------------------------------------------

TARGET_COL = "flag_default_new"
SPLIT_COL = "split"
BURO_FLAG_COL = "flag_tiene_buro"

# Columnas de buró a excluir en Application NO-HIT
# En Round 6, NO-HIT tiene buró=0 (constante), por lo que no aportan variabilidad
BURO_KEYWORDS = [
    "credit_",
    "score",
    "morosidad",
    "pagos_atrasados",
    "incumplimientos",
    "utilizacion",
]

# -------------------------------------------------------------------
# Métricas adicionales (Gini, KS)
# -------------------------------------------------------------------


def gini_from_auc(auc: float) -> float:
    """Calcula Gini a partir de AUC."""
    return 2 * auc - 1


def ks_from_scores(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Calcula estadístico KS (Kolmogorov-Smirnov)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return np.max(np.abs(tpr - fpr))


def compute_ks_curve(y_true: np.ndarray, y_score: np.ndarray):
    """Retorna los datos para graficar la curva KS."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    ks_values = tpr - fpr
    return fpr, tpr, ks_values, thresholds


# -------------------------------------------------------------------
# Carga de datos
# -------------------------------------------------------------------


def load_datasets():
    """
    Carga los datasets preprocesados por R (Round 6):
    - application_dataset_ready.csv
    - behavior_dataset_ready.csv (incluye ventanas temporales)

    Retorna:
        df_app: DataFrame de Application (con flag_tiene_buro)
        df_behavior: DataFrame de Behavior (con ventanas temporales)
    """
    app_path = DATA_DIR / "application_dataset_ready.csv"
    beh_path = DATA_DIR / "behavior_dataset_ready.csv"

    if not app_path.exists():
        msg = f"No se encontró application_dataset_ready.csv en: {app_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    if not beh_path.exists():
        msg = f"No se encontró behavior_dataset_ready.csv en: {beh_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    logger.info("Cargando dataset Application desde %s", app_path)
    df_app = pd.read_csv(app_path)

    logger.info("Cargando dataset Behavior desde %s", beh_path)
    df_behavior = pd.read_csv(beh_path)

    # Validaciones
    for name, df in [("Application", df_app), ("Behavior", df_behavior)]:
        if TARGET_COL not in df.columns:
            raise KeyError(f"La columna target '{TARGET_COL}' no existe en {name}")
        if SPLIT_COL not in df.columns:
            raise KeyError(f"La columna split '{SPLIT_COL}' no existe en {name}")
        logger.info("%s: Registros=%d, Columnas=%d", name, df.shape[0], df.shape[1])

    # Validar flag_tiene_buro en Application
    if BURO_FLAG_COL not in df_app.columns:
        logger.warning(
            "Columna '%s' no encontrada en Application. Creando con valor 1 (todos HIT).",
            BURO_FLAG_COL,
        )
        df_app[BURO_FLAG_COL] = 1

    # Estadísticas de buró
    n_hit = (df_app[BURO_FLAG_COL] == 1).sum()
    n_nohit = (df_app[BURO_FLAG_COL] == 0).sum()
    logger.info("Application HIT (con buró): %d registros (%.1f%%)", n_hit, 100 * n_hit / len(df_app))
    logger.info("Application NO-HIT (sin buró): %d registros (%.1f%%)", n_nohit, 100 * n_nohit / len(df_app))

    # Log de variables de ventanas temporales en Behavior
    window_vars = [c for c in df_behavior.columns if any(
        x in c.lower() for x in ['mora_max', 'mora_min', 'mora_prom', 'meses_atraso', 
                                   'reduccion_saldo', 'tendencia', 'volatilidad', 'consistencia']
    )]
    if window_vars:
        logger.info("Behavior incluye %d variables de ventanas temporales", len(window_vars))
    else:
        logger.warning("No se encontraron variables de ventanas temporales en Behavior")

    return df_app, df_behavior


# -------------------------------------------------------------------
# Preprocesamiento
# -------------------------------------------------------------------


def build_preprocessor(X_train: pd.DataFrame):
    """
    Construye un preprocesador con StandardScaler para columnas numéricas.
    """
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        sparse_threshold=0.0,
    )

    return preprocessor


def filter_buro_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elimina columnas de buró para vista NO-HIT.
    
    En Round 6, los NO-HIT tienen variables de buró = 0 (no bancarizado real).
    Aunque 0 es información válida, estas columnas tienen el mismo valor para
    todos los registros NO-HIT, por lo que no aportan variabilidad predictiva.
    
    Al eliminarlas, el modelo NO-HIT se enfoca en variables de aplicación
    y socioeconómicas únicamente.
    """
    cols_to_drop = []
    for col in df.columns:
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in BURO_KEYWORDS):
            cols_to_drop.append(col)

    # No eliminar target ni split ni flag de buró
    cols_to_drop = [c for c in cols_to_drop if c not in [TARGET_COL, SPLIT_COL, BURO_FLAG_COL]]

    if cols_to_drop:
        logger.info("NO-HIT: Eliminando %d columnas de buró (valor=0 constante): %s...", 
                    len(cols_to_drop), cols_to_drop[:5])
        df = df.drop(columns=cols_to_drop)

    return df


# -------------------------------------------------------------------
# Espacio de modelos (sin MLP)
# -------------------------------------------------------------------


def build_model_space(scale_pos_weight: float) -> Dict[str, Dict[str, Any]]:
    """
    Define los modelos y sus espacios de búsqueda.
    MLP eliminado en Round 4+.
    """
    models = {
        "LogisticRegression": {
            "estimator": LogisticRegression(
                random_state=42,
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
            ),
            "param_grid": {
                "C": [0.1, 1.0, 10.0],
                "penalty": ["l2"],
            },
        },
        "RandomForest": {
            "estimator": RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                n_jobs=2,
            ),
            "param_grid": {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            },
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                random_state=42,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                tree_method="hist",
                device="cuda" if USE_GPU else "cpu",
            ),
            "param_grid": {
                "n_estimators": [200, 300],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
            },
        },
        "LightGBM": {
            "estimator": LGBMClassifier(
                random_state=42,
                class_weight="balanced",
                objective="binary",
                device="gpu" if USE_GPU else "cpu",
                verbose=-1,
            ),
            "param_grid": {
                "n_estimators": [200, 300],
                "learning_rate": [0.05, 0.1],
                "num_leaves": [31],
                "max_depth": [5, 10, -1],
                "min_child_samples": [20],
            },
        },
    }

    return models


# -------------------------------------------------------------------
# Split de datos
# -------------------------------------------------------------------


def split_by_flag(df: pd.DataFrame, view_name: str):
    """
    Usa la columna 'split' para crear train/test.
    Aplica filtros específicos según la vista.
    """
    # Filtrar columnas de buró si es NO-HIT
    if view_name == "application_nohit":
        df = filter_buro_columns(df)

    train_mask = df[SPLIT_COL].isin(["train", "valid"])
    test_mask = df[SPLIT_COL] == "test"

    df_train = df[train_mask].copy()
    df_test = df[test_mask].copy()

    # Columnas a eliminar
    cols_to_drop = [TARGET_COL, SPLIT_COL]
    if BURO_FLAG_COL in df_train.columns:
        cols_to_drop.append(BURO_FLAG_COL)

    y_train = df_train[TARGET_COL].astype(int)
    X_train = df_train.drop(columns=[c for c in cols_to_drop if c in df_train.columns])

    y_test = df_test[TARGET_COL].astype(int)
    X_test = df_test.drop(columns=[c for c in cols_to_drop if c in df_test.columns])

    logger.info(
        "%s – Columnas usadas: %d (ejemplos: %s...)",
        view_name.upper(),
        len(X_train.columns),
        ", ".join(list(X_train.columns)[:5]),
    )

    return X_train, X_test, y_train, y_test


# -------------------------------------------------------------------
# Función principal de entrenamiento por vista
# -------------------------------------------------------------------


def train_view(view_name: str, df: pd.DataFrame) -> Dict[str, Any]:
    """
    Entrena y evalúa modelos para una vista específica.

    Args:
        view_name: 'behavior', 'application_hit', 'application_nohit'
        df: DataFrame filtrado correspondiente

    Returns:
        Diccionario con resultados (mejor modelo, métricas, etc.)
    """
    logger.info("=" * 60)
    logger.info("Round 6 – Entrenamiento vista: %s", view_name.upper())
    logger.info("=" * 60)

    start_time = time.time()

    # Crear directorio de salida
    output_dir = BASE_OUTPUT_DIR / view_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Log del shape inicial
    logger.info("%s – Shape inicial: %s", view_name.upper(), df.shape)

    # Split de datos
    X_train, X_test, y_train, y_test = split_by_flag(df, view_name)

    logger.info(
        "%s – Train: %d (%.2f%% default) | Test: %d (%.2f%% default)",
        view_name.upper(),
        len(X_train),
        100 * y_train.mean(),
        len(X_test),
        100 * y_test.mean(),
    )

    # Calcular peso para desbalance
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    logger.info("%s – scale_pos_weight: %.2f", view_name.upper(), scale_pos_weight)

    # Preprocesador
    preprocessor = build_preprocessor(X_train)

    # Submuestra para GridSearch
    train_size_gs = min(30000, len(X_train))
    if len(X_train) > train_size_gs:
        X_train_gs, _, y_train_gs, _ = train_test_split(
            X_train,
            y_train,
            train_size=train_size_gs,
            stratify=y_train,
            random_state=42,
        )
        logger.info(
            "%s – Submuestra para GridSearch: %d de %d",
            view_name.upper(),
            train_size_gs,
            len(X_train),
        )
    else:
        X_train_gs, y_train_gs = X_train, y_train

    # Espacio de modelos
    model_space = build_model_space(scale_pos_weight)

    results = []
    best_model = None
    best_score = 0.0
    best_name = None

    for model_name, model_config in model_space.items():
        model_start = time.time()
        logger.info("[%s] Entrenando %s...", view_name.upper(), model_name)

        try:
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", model_config["estimator"]),
            ])

            grid_search = GridSearchCV(
                pipeline,
                {f"classifier__{k}": v for k, v in model_config["param_grid"].items()},
                cv=KFold(n_splits=3, shuffle=True, random_state=42),
                scoring="roc_auc",
                n_jobs=2 if model_name not in ["XGBoost", "LightGBM"] else 1,
                verbose=0,
                error_score="raise",
            )

            # GridSearch en submuestra
            grid_search.fit(X_train_gs, y_train_gs)
            best_params = grid_search.best_params_

            # Re-entrenar con todo el train
            best_estimator = clone(model_config["estimator"])
            best_estimator.set_params(
                **{k.replace("classifier__", ""): v for k, v in best_params.items()}
            )
            best_pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", best_estimator),
            ])
            best_pipeline.fit(X_train, y_train)

            # Métricas en TRAIN
            y_pred_train = best_pipeline.predict(X_train)
            y_proba_train = best_pipeline.predict_proba(X_train)[:, 1]
            f1_train = f1_score(y_train, y_pred_train)
            auc_train = roc_auc_score(y_train, y_proba_train)

            # Métricas en TEST
            y_pred_test = best_pipeline.predict(X_test)
            y_proba_test = best_pipeline.predict_proba(X_test)[:, 1]

            roc_auc = roc_auc_score(y_test, y_proba_test)
            pr_auc = average_precision_score(y_test, y_proba_test)
            gini = gini_from_auc(roc_auc)
            ks = ks_from_scores(y_test, y_proba_test)
            f1_test = f1_score(y_test, y_pred_test)
            accuracy = accuracy_score(y_test, y_pred_test)
            recall = recall_score(y_test, y_pred_test)

            model_time = time.time() - model_start

            logger.info(
                "%s - %s - ROC AUC: %.4f | Gini: %.4f | KS: %.4f | F1: %.4f | Acc: %.4f | Recall: %.4f | Tiempo: %.1fs",
                view_name.upper(),
                model_name,
                roc_auc,
                gini,
                ks,
                f1_test,
                accuracy,
                recall,
                model_time,
            )

            results.append({
                "model": model_name,
                "roc_auc": roc_auc,
                "gini": gini,
                "ks": ks,
                "pr_auc": pr_auc,
                "f1_train": f1_train,
                "f1_test": f1_test,
                "accuracy": accuracy,
                "recall": recall,
                "best_params": str(best_params),
                "train_time_sec": model_time,
            })

            # Seleccionar mejor modelo por ROC AUC en TEST
            if roc_auc > best_score:
                best_score = roc_auc
                best_model = best_pipeline
                best_name = model_name

        except Exception as e:
            logger.error("Error entrenando %s en %s: %s", model_name, view_name, e)
        finally:
            gc.collect()

    # Guardar resultados
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "models_benchmark.csv", index=False)

    if best_model is not None:
        joblib.dump(best_model, output_dir / f"best_model_{best_name}.joblib")
        logger.info(
            "%s – Mejor modelo: %s (ROC AUC: %.4f)",
            view_name.upper(),
            best_name,
            best_score,
        )

    # Generar reportes y gráficas
    generate_reports(
        view_name=view_name,
        output_dir=output_dir,
        best_model=best_model,
        best_name=best_name,
        X_test=X_test,
        y_test=y_test,
        results_df=results_df,
    )

    total_time = time.time() - start_time
    logger.info("%s – Tiempo total: %.1f segundos", view_name.upper(), total_time)

    return {
        "view_name": view_name,
        "best_model": best_model,
        "best_name": best_name,
        "best_roc_auc": best_score,
        "best_gini": gini_from_auc(best_score),
        "results": results_df,
        "X_test": X_test,
        "y_test": y_test,
    }


# -------------------------------------------------------------------
# Generación de reportes y gráficas
# -------------------------------------------------------------------


def generate_reports(
    view_name: str,
    output_dir: Path,
    best_model,
    best_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    results_df: pd.DataFrame,
):
    """Genera reportes y gráficas para una vista."""
    if best_model is None:
        logger.warning("No hay mejor modelo para %s", view_name)
        return

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    # Métricas
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    gini = gini_from_auc(roc_auc)
    ks = ks_from_scores(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    report = classification_report(y_test, y_pred)
    logger.info("\n%s - Classification Report:\n%s", view_name, report)

    # ---------------------------
    # Reporte en Markdown
    # ---------------------------
    with open(output_dir / "model_report.md", "w") as f:
        f.write(f"# Modelo {view_name.upper()} - Round 6\n\n")
        f.write(f"## Mejor Modelo: {best_name}\n\n")
        f.write("### Métricas (Test)\n\n")
        f.write(f"| Métrica | Valor |\n")
        f.write(f"|---------|-------|\n")
        f.write(f"| ROC AUC | {roc_auc:.4f} |\n")
        f.write(f"| Gini | {gini:.4f} |\n")
        f.write(f"| KS | {ks:.4f} |\n")
        f.write(f"| PR AUC | {pr_auc:.4f} |\n")
        f.write(f"| F1 | {f1:.4f} |\n")
        f.write(f"| Accuracy | {accuracy:.4f} |\n")
        f.write(f"| Recall | {recall:.4f} |\n\n")
        f.write("### Reporte de Clasificación\n\n```\n")
        f.write(report)
        f.write("\n```\n\n")
        f.write("### Comparación de Modelos\n\n")
        try:
            f.write(results_df.to_markdown(index=False))
        except ImportError:
            f.write(results_df.to_string(index=False))

    # ---------------------------
    # Curva ROC
    # ---------------------------
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, label=f"{best_name} (AUC={roc_auc:.4f})", linewidth=2, color="blue")
    plt.plot([0, 1], [0, 1], "k--", label="Random", alpha=0.7)
    plt.fill_between(fpr, tpr, alpha=0.2)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(f"ROC Curve - {view_name.upper()}", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11, loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / f"roc_curve_{view_name}.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------
    # Curva Precision-Recall
    # ---------------------------
    precision, recall_vals, _ = precision_recall_curve(y_test, y_proba)
    baseline = y_test.mean()

    plt.figure(figsize=(10, 8))
    plt.plot(recall_vals, precision, label=f"{best_name} (AP={pr_auc:.4f})", linewidth=2, color="green")
    plt.axhline(y=baseline, color="k", linestyle="--", label=f"Baseline ({baseline:.4f})")
    plt.fill_between(recall_vals, precision, alpha=0.2, color="green")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title(f"Precision-Recall Curve - {view_name.upper()}", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11, loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / f"pr_curve_{view_name}.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------
    # Curva KS
    # ---------------------------
    fpr_ks, tpr_ks, ks_values, thresholds_ks = compute_ks_curve(y_test, y_proba)
    ks_max_idx = np.argmax(ks_values)

    plt.figure(figsize=(10, 8))
    plt.plot(thresholds_ks[:-1], tpr_ks[:-1], label="TPR (Sensibilidad)", linewidth=2, color="blue")
    plt.plot(thresholds_ks[:-1], fpr_ks[:-1], label="FPR (1 - Especificidad)", linewidth=2, color="red")
    plt.plot(thresholds_ks[:-1], ks_values[:-1], label=f"KS = {ks:.4f}", linewidth=2, color="green", linestyle="--")
    plt.axvline(x=thresholds_ks[ks_max_idx], color="gray", linestyle=":", alpha=0.7)
    plt.xlabel("Threshold", fontsize=12)
    plt.ylabel("Rate", fontsize=12)
    plt.title(f"KS Curve - {view_name.upper()} (KS={ks:.4f})", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11, loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / f"ks_curve_{view_name}.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------
    # Matriz de Confusión
    # ---------------------------
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Default", "Default"],
        yticklabels=["No Default", "Default"],
    )
    plt.xlabel("Predicción", fontsize=12)
    plt.ylabel("Real", fontsize=12)
    plt.title(f"Matriz de Confusión - {view_name.upper()}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix_{view_name}.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------
    # Comparación de modelos
    # ---------------------------
    if len(results_df) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # ROC AUC
        x_pos = np.arange(len(results_df))
        colors = ["#2ecc71" if m == best_name else "#3498db" for m in results_df["model"]]
        axes[0].bar(x_pos, results_df["roc_auc"], color=colors, alpha=0.8)
        axes[0].set_xlabel("Modelo", fontsize=12)
        axes[0].set_ylabel("ROC AUC", fontsize=12)
        axes[0].set_title(f"ROC AUC por Modelo - {view_name.upper()}", fontsize=12, fontweight="bold")
        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels(results_df["model"], rotation=45, ha="right")
        axes[0].grid(True, alpha=0.3, axis="y")

        # Gini
        axes[1].bar(x_pos, results_df["gini"], color=colors, alpha=0.8)
        axes[1].set_xlabel("Modelo", fontsize=12)
        axes[1].set_ylabel("Gini", fontsize=12)
        axes[1].set_title(f"Gini por Modelo - {view_name.upper()}", fontsize=12, fontweight="bold")
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(results_df["model"], rotation=45, ha="right")
        axes[1].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(output_dir / f"models_comparison_{view_name}.jpg", dpi=300, bbox_inches="tight")
        plt.close()

    # ---------------------------
    # Permutation Importance
    # ---------------------------
    try:
        result = permutation_importance(
            best_model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=42,
            scoring="roc_auc",
            n_jobs=2,
        )

        importances = result.importances_mean
        feature_names = X_test.columns

        # Top 20
        idx_sorted = np.argsort(np.abs(importances))[::-1][:20]
        top_features = feature_names[idx_sorted]
        top_importances = importances[idx_sorted]

        # Guardar CSV
        imp_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)
        imp_df.to_csv(output_dir / "feature_importance_permutation.csv", index=False)

        # Gráfica
        plt.figure(figsize=(10, 8))
        colors = ["#e74c3c" if imp > 0 else "#3498db" for imp in top_importances]
        plt.barh(range(len(top_features)), top_importances, color=colors)
        plt.yticks(range(len(top_features)), top_features)
        plt.gca().invert_yaxis()
        plt.xlabel("Impacto en ROC AUC al permutar", fontsize=12)
        plt.title(
            f"Top 20 Features - Permutation Importance\n{best_name} ({view_name.upper()})",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(output_dir / f"permutation_importance_{view_name}.jpg", dpi=300, bbox_inches="tight")
        plt.close()

    except Exception as e:
        logger.warning("No se pudo calcular permutation importance para %s: %s", view_name, e)


# -------------------------------------------------------------------
# Comparación entre las 3 vistas
# -------------------------------------------------------------------


def compare_views_round6(results: List[Dict[str, Any]]):
    """
    Genera comparación entre las 3 vistas:
    - behavior
    - application_hit
    - application_nohit
    """
    logger.info("=" * 60)
    logger.info("Comparación de las 3 vistas - Round 6")
    logger.info("=" * 60)

    # ---------------------------
    # ROC Comparativo
    # ---------------------------
    plt.figure(figsize=(12, 8))
    colors = {"behavior": "#3498db", "application_hit": "#2ecc71", "application_nohit": "#e74c3c"}

    for res in results:
        if res["best_model"] is not None:
            view = res["view_name"]
            y_proba = res["best_model"].predict_proba(res["X_test"])[:, 1]
            fpr, tpr, _ = roc_curve(res["y_test"], y_proba)
            roc_auc = roc_auc_score(res["y_test"], y_proba)
            plt.plot(
                fpr,
                tpr,
                label=f"{view.upper()} - {res['best_name']} (AUC={roc_auc:.4f})",
                linewidth=2,
                color=colors.get(view, "gray"),
            )

    plt.plot([0, 1], [0, 1], "k--", label="Random", alpha=0.7)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves - Comparación de Vistas (Round 6)", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10, loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_OUTPUT_DIR / "roc_comparison_round6.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------
    # PR Comparativo
    # ---------------------------
    plt.figure(figsize=(12, 8))

    for res in results:
        if res["best_model"] is not None:
            view = res["view_name"]
            y_proba = res["best_model"].predict_proba(res["X_test"])[:, 1]
            precision, recall, _ = precision_recall_curve(res["y_test"], y_proba)
            pr_auc = average_precision_score(res["y_test"], y_proba)
            plt.plot(
                recall,
                precision,
                label=f"{view.upper()} - {res['best_name']} (AP={pr_auc:.4f})",
                linewidth=2,
                color=colors.get(view, "gray"),
            )

    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("PR Curves - Comparación de Vistas (Round 6)", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10, loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_OUTPUT_DIR / "pr_comparison_round6.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------
    # Tabla comparativa
    # ---------------------------
    comparison_data = []
    for res in results:
        if res["best_model"] is not None:
            y_proba = res["best_model"].predict_proba(res["X_test"])[:, 1]
            roc_auc = roc_auc_score(res["y_test"], y_proba)
            gini = gini_from_auc(roc_auc)
            ks = ks_from_scores(res["y_test"], y_proba)
            pr_auc = average_precision_score(res["y_test"], y_proba)

            comparison_data.append({
                "view": res["view_name"],
                "best_model": res["best_name"],
                "roc_auc": roc_auc,
                "gini": gini,
                "ks": ks,
                "pr_auc": pr_auc,
                "n_test": len(res["y_test"]),
                "default_rate": res["y_test"].mean(),
            })

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv(BASE_OUTPUT_DIR / "models_benchmark_round6.csv", index=False)

    # ---------------------------
    # Reporte comparativo en Markdown
    # ---------------------------
    with open(BASE_OUTPUT_DIR / "model_report_round6.md", "w") as f:
        f.write("# Comparación de Modelos - Round 6\n\n")
        f.write("## Arquitectura de 3 Scorecards\n\n")
        f.write("| Vista | Descripción |\n")
        f.write("|-------|-------------|\n")
        f.write("| BEHAVIOR | Historial de pagos + ventanas temporales (mora_max, tendencias, etc.) |\n")
        f.write("| APPLICATION_HIT | Solicitud + Buró real (flag_tiene_buro=1) |\n")
        f.write("| APPLICATION_NOHIT | Solo solicitud (flag_tiene_buro=0, buró=0) |\n\n")

        f.write("## Resultados\n\n")
        try:
            f.write(comparison_df.to_markdown(index=False))
        except ImportError:
            f.write(comparison_df.to_string(index=False))

        f.write("\n\n## Notas Round 6\n\n")
        f.write("- **Nuevas variables de ventanas temporales** en Behavior (~26 nuevas):\n")
        f.write("  - mora_max/min/prom en 3M, 6M, 12M, 24M\n")
        f.write("  - meses_atraso_may_0/30/60 en últimos 3M, 6M, 12M\n")
        f.write("  - reduccion_saldo, tendencia_mora, volatilidad_mora\n")
        f.write("- **NO-HIT**: Buró = 0 (valor real, no -9999)\n")
        f.write("- Los modelos fueron seleccionados por ROC AUC en test\n")

    logger.info("Comparación guardada en: %s", BASE_OUTPUT_DIR)

    # Log resumen
    for _, row in comparison_df.iterrows():
        logger.info(
            "%s: %s | AUC=%.4f | Gini=%.4f | KS=%.4f",
            row["view"].upper(),
            row["best_model"],
            row["roc_auc"],
            row["gini"],
            row["ks"],
        )


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------


def main():
    """Función principal que ejecuta el entrenamiento de las 3 vistas."""
    logger.info("=" * 70)
    logger.info("Round 6 - Modelos de Riesgo Crediticio + Ventanas Temporales")
    logger.info("Arquitectura: BEHAVIOR + APPLICATION_HIT + APPLICATION_NOHIT")
    logger.info("=" * 70)
    logger.info("Dispositivo: %s", DEVICE)
    logger.info("GPU disponible: %s", USE_GPU)

    total_start = time.time()

    try:
        # Cargar datos
        df_app, df_behavior = load_datasets()

        # Filtrar Application por buró
        df_app_hit = df_app[df_app[BURO_FLAG_COL] == 1].copy()
        df_app_nohit = df_app[df_app[BURO_FLAG_COL] == 0].copy()

        logger.info("Datasets preparados:")
        logger.info("  - Behavior: %d registros, %d columnas", len(df_behavior), df_behavior.shape[1])
        logger.info("  - Application HIT: %d registros", len(df_app_hit))
        logger.info("  - Application NO-HIT: %d registros", len(df_app_nohit))

        # Sanity checks
        assert len(df_app_hit) > 0, "No hay registros HIT en Application"
        assert len(df_app_nohit) > 0, "No hay registros NO-HIT en Application"

        # Entrenar las 3 vistas
        results = []

        res_behavior = train_view("behavior", df_behavior)
        results.append(res_behavior)

        res_app_hit = train_view("application_hit", df_app_hit)
        results.append(res_app_hit)

        res_app_nohit = train_view("application_nohit", df_app_nohit)
        results.append(res_app_nohit)

        # Comparación final
        compare_views_round6(results)

        total_time = time.time() - total_start
        logger.info("=" * 70)
        logger.info("Round 6 completado exitosamente en %.1f segundos", total_time)
        logger.info("Outputs en: %s", BASE_OUTPUT_DIR)
        logger.info("=" * 70)

    except Exception as e:
        logger.error("Error durante Round 6: %s", e, exc_info=True)
        raise


if __name__ == "__main__":
    main()

