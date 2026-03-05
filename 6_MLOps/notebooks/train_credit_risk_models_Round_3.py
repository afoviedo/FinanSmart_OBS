#!/usr/bin/env python3
"""
Round 3 - Modelos de Riesgo Crediticio (Application & Behavior)
===============================================================

- Usa datasets preprocesados en R:
    * application_dataset_ready.csv
    * behavior_dataset_ready.csv

- Target: flag_default_new
- Columna de split: 'split' (train / valid / test)
- Métricas: ROC AUC, Gini, KS, PR AUC
- Modelos: LogisticRegression, RandomForest, XGBoost, LightGBM, MLP

CAMBIO PRINCIPAL en Round 3:
----------------------------
Separación estricta de variables para evitar leakage:

* APPLICATION scorecard:
  - Solo datos de solicitud (app_*)
  - Variables socioeconómicas y de perfil del cliente
  - Variables de buró disponibles en originación (credit_score_promedio, etc.)
  - SIN variables de comportamiento de pago histórico

* BEHAVIOR scorecard:
  - Todas las variables (incluyendo historial de pagos y morosidad)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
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
BASE_OUTPUT_DIR = ROOT_DIR / "6_MLOps" / "notebooks" / "model_outputs" / "Round_3"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = BASE_OUTPUT_DIR / "training_log_round3.log"

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="w",
)
logger = logging.getLogger(__name__)

# Detectar GPU (para XGBoost / LightGBM / MLP)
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

# -------------------------------------------------------------------
# Columnas permitidas para el modelo APPLICATION
# (solo datos de solicitud + socioeconómicos + buró disponible en originación)
# -------------------------------------------------------------------

APPLICATION_ALLOWED_PREFIXES = ["app_"]

APPLICATION_EXTRA_COLS = [
    # Socioeconómicas / perfil del cliente
    "generoMasculino",
    "dependientes",
    "nivel_educativo",
    "tipo_empleoTemporal",
    "tipo_empleoIndefinido",
    "antiguedad_laboral",
    "situacion_viviendaPropia",
    "situacion_viviendaAlquilada",
    "indice_estabilidad_ingreso",
    # Variables de buró que sí están disponibles al originar
    "credit_score_promedio",
    "credit_utilizacion_ratio2",
    "credit_monto_total",
    # Añade aquí cualquier otra columna que cumpla la lógica de "datos conocidos al originar"
]

# -------------------------------------------------------------------
# Métricas adicionales (Gini, KS)
# -------------------------------------------------------------------


def gini_from_auc(auc: float) -> float:
    return 2 * auc - 1


def ks_from_scores(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return np.max(np.abs(tpr - fpr))


# -------------------------------------------------------------------
# Carga de datos: Application & Behavior (ya preprocesados en R)
# -------------------------------------------------------------------


def load_datasets_application_and_behavior():
    """
    Carga los datasets preprocesados por R:

    - application_dataset_ready.csv
    - behavior_dataset_ready.csv

    Ambos deben contener:
        - flag_default_new  (target binario)
        - split             ('train', 'valid', 'test')
        - resto: features numéricos listos para ML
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
    application = pd.read_csv(app_path)

    logger.info("Cargando dataset Behavior desde %s", beh_path)
    behavior = pd.read_csv(beh_path)

    for name, df in [("Application", application), ("Behavior", behavior)]:
        if TARGET_COL not in df.columns:
            msg = f"La columna target '{TARGET_COL}' no existe en {name}"
            logger.error(msg)
            raise KeyError(msg)
        if SPLIT_COL not in df.columns:
            msg = f"La columna split '{SPLIT_COL}' no existe en {name}"
            logger.error(msg)
            raise KeyError(msg)
        logger.info(
            "%s: Registros: %s, Columnas: %s",
            name,
            df.shape[0],
            df.shape[1],
        )

    return application, behavior


# -------------------------------------------------------------------
# Preprocesamiento (muy simple: StandardScaler para numéricas)
# -------------------------------------------------------------------


def build_preprocessor(X_train: pd.DataFrame):
    """
    Construye un preprocesador con StandardScaler para todas las columnas numéricas.
    (Todos los features ya son numéricos en los CSV de R.)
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


# -------------------------------------------------------------------
# Espacio de modelos
# -------------------------------------------------------------------


def build_model_space(scale_pos_weight: float):
    """
    Define los modelos y sus espacios de búsqueda.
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
        "MLP": {
            "estimator": MLPClassifier(
                random_state=42,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.1,
            ),
            "param_grid": {
                "hidden_layer_sizes": [(100,), (100, 50)],
                "alpha": [0.001, 0.01],
                "learning_rate_init": [0.001],
            },
        },
    }

    if USE_GPU:
        models["MLP"]["estimator"].solver = "adam"
        models["MLP"]["estimator"].learning_rate = "adaptive"

    return models


# -------------------------------------------------------------------
# Entrenamiento y evaluación
# -------------------------------------------------------------------


def split_by_flag(df: pd.DataFrame, view_name: str):
    """
    Usa la columna 'split' para crear:
        - train+valid para entrenamiento/validación
        - test para evaluación final

    Si view_name == "application", filtra las columnas para usar solo
    variables de solicitud + socioeconómicas + buró (sin comportamiento histórico).
    """
    train_mask = df[SPLIT_COL].isin(["train", "valid"])
    test_mask = df[SPLIT_COL] == "test"

    df_train = df[train_mask].copy()
    df_test = df[test_mask].copy()

    # --- Filtro específico para APPLICATION ---
    if view_name == "application":
        # Filtrar solo columnas que existan en el dataframe
        allowed_cols = [
            c
            for c in df.columns
            if any(c.startswith(p) for p in APPLICATION_ALLOWED_PREFIXES)
            or c in APPLICATION_EXTRA_COLS
            or c in [TARGET_COL, SPLIT_COL]
        ]
        # Asegurar que solo usamos columnas que realmente existen
        allowed_cols = [c for c in allowed_cols if c in df.columns]
        
        df_train = df_train[allowed_cols]
        df_test = df_test[allowed_cols]

    y_train = df_train[TARGET_COL].astype(int)
    X_train = df_train.drop(columns=[TARGET_COL, SPLIT_COL])

    y_test = df_test[TARGET_COL].astype(int)
    X_test = df_test.drop(columns=[TARGET_COL, SPLIT_COL])

    # --- Logging informativo del filtrado ---
    if view_name == "application":
        logger.info(
            "APPLICATION – columnas usadas tras filtrado: %d de %d (ejemplos: %s...)",
            len(X_train.columns),
            df.shape[1] - 2,  # -2 para descontar TARGET_COL y SPLIT_COL
            ", ".join(list(X_train.columns)[:10]),
        )
    else:
        logger.info(
            "BEHAVIOR – usando todas las columnas: %d",
            len(X_train.columns),
        )

    return X_train, X_test, y_train, y_test


def train_and_evaluate_view(view_name: str, df: pd.DataFrame):
    """
    Entrena y evalúa modelos para una vista ('application' o 'behavior').
    Usa:
        - split == train/valid para entrenamiento (con CV interna)
        - split == test para evaluación final

    Además:
        - Guarda F1_train y F1_test para cada modelo
        - Selecciona mejor modelo por ROC AUC en TEST
    """
    logger.info("=== Round 3 – Entrenamiento vista: %s ===", view_name)

    output_dir = BASE_OUTPUT_DIR / view_name
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_by_flag(df, view_name)

    logger.info(
        "%s – Train: %s (%.2f%% default) | Test: %s (%.2f%% default)",
        view_name.upper(),
        len(X_train),
        100 * y_train.mean(),
        len(X_test),
        100 * y_test.mean(),
    )

    # Desbalance
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # Preprocesador simple (StandardScaler)
    preprocessor = build_preprocessor(X_train)

    # Submuestra para GridSearch (para no reventar memoria)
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
            "%s – Usando submuestra de %d muestras para GridSearch (de %d totales)",
            view_name.upper(),
            train_size_gs,
            len(X_train),
        )
    else:
        X_train_gs, y_train_gs = X_train, y_train

    model_space = build_model_space(scale_pos_weight)

    results = []
    best_model = None
    best_score = 0.0
    best_name = None

    for model_name, model_config in model_space.items():
        logger.info("[%s] Entrenando %s...", view_name.upper(), model_name)

        try:
            pipeline = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("classifier", model_config["estimator"]),
                ]
            )

            grid_search = GridSearchCV(
                pipeline,
                {
                    f"classifier__{k}": v
                    for k, v in model_config["param_grid"].items()
                },
                cv=KFold(n_splits=3, shuffle=True, random_state=42),
                scoring="roc_auc",
                n_jobs=2 if model_name not in ["XGBoost", "LightGBM"] else 1,
                verbose=1,
                error_score="raise",
            )

            # --- GridSearch en submuestra ---
            grid_search.fit(X_train_gs, y_train_gs)

            best_params = grid_search.best_params_

            # --- Re-entrenar mejor modelo con TODO el train ---
            best_estimator = clone(model_config["estimator"])
            best_estimator.set_params(
                **{
                    k.replace("classifier__", ""): v
                    for k, v in best_params.items()
                }
            )
            best_pipeline = Pipeline(
                [("preprocessor", preprocessor), ("classifier", best_estimator)]
            )
            best_pipeline.fit(X_train, y_train)

            # --- Métricas en TRAIN ---
            y_pred_train = best_pipeline.predict(X_train)
            y_proba_train = best_pipeline.predict_proba(X_train)[:, 1]
            f1_train = f1_score(y_train, y_pred_train)
            auc_train = roc_auc_score(y_train, y_proba_train)

            # --- Métricas en TEST ---
            y_pred_test = best_pipeline.predict(X_test)
            y_proba_test = best_pipeline.predict_proba(X_test)[:, 1]
            f1_test = f1_score(y_test, y_pred_test)
            roc_auc = roc_auc_score(y_test, y_proba_test)
            pr_auc = average_precision_score(y_test, y_proba_test)
            gini = gini_from_auc(roc_auc)
            ks = ks_from_scores(y_test, y_proba_test)

            logger.info(
                "%s - %s - F1_train: %.4f | F1_test: %.4f | ROC AUC: %.4f | Gini: %.4f | KS: %.4f | PR AUC: %.4f",
                view_name.upper(),
                model_name,
                f1_train,
                f1_test,
                roc_auc,
                gini,
                ks,
                pr_auc,
            )

            results.append(
                {
                    "model": model_name,
                    "f1_train": f1_train,
                    "f1_test": f1_test,
                    "roc_auc": roc_auc,
                    "gini": gini,
                    "ks": ks,
                    "pr_auc": pr_auc,
                    "best_params": best_params,
                }
            )

            # Seleccionar mejor modelo por ROC AUC en TEST
            if roc_auc > best_score:
                best_score = roc_auc
                best_model = best_pipeline
                best_name = model_name

        except Exception as e:
            logger.error("Error entrenando %s en %s: %s", model_name, view_name, e)
        finally:
            import gc
            gc.collect()

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "models_benchmark.csv", index=False)

    if best_model is not None:
        import joblib

        joblib.dump(best_model, output_dir / f"best_model_{best_name}.joblib")
        logger.info(
            "%s – Mejor modelo: %s (ROC AUC: %.4f)",
            view_name.upper(),
            best_name,
            best_score,
        )

    generate_reports(
        view_name,
        output_dir,
        best_model,
        best_name,
        X_test,
        y_test,
        results_df,
    )

    return {
        "view_name": view_name,
        "best_model": best_model,
        "best_name": best_name,
        "best_roc_auc": best_score,
        "results": results_df,
        "X_test": X_test,
        "y_test": y_test,
    }


# -------------------------------------------------------------------
# Reportes y gráficas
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
    if best_model is None:
        return

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    gini = gini_from_auc(roc_auc)
    ks = ks_from_scores(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)

    report = classification_report(y_test, y_pred)

    logger.info("\n%s - Classification Report:\n%s", view_name, report)

    # ---------------------------
    # Reporte en Markdown
    # ---------------------------
    with open(output_dir / "model_report.md", "w") as f:
        f.write(f"# Modelo {view_name.upper()} - Round 3\n\n")
        f.write(f"## Mejor Modelo: {best_name}\n\n")
        f.write(f"### Métricas (Test)\n\n")
        f.write(f"- **F1 Test**   : {f1:.4f}\n")
        f.write(f"- **ROC AUC**   : {roc_auc:.4f}\n")
        f.write(f"- **Gini**      : {gini:.4f}\n")
        f.write(f"- **KS**        : {ks:.4f}\n")
        f.write(f"- **PR AUC**    : {pr_auc:.4f}\n\n")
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
    plt.plot(fpr, tpr, label=f"{best_name} (AUC={roc_auc:.4f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(f"ROC Curve - {view_name.upper()}", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve_best_model.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------
    # Curva Precision-Recall
    # ---------------------------
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    baseline = y_test.mean()

    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, label=f"{best_name} (AP={pr_auc:.4f})", linewidth=2)
    plt.axhline(y=baseline, color="k", linestyle="--", label=f"Baseline ({baseline:.4f})")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title(
        f"Precision-Recall Curve - {view_name.upper()}",
        fontsize=14,
        fontweight="bold",
    )
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "pr_curve_best_model.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------
    # Comparación de modelos (ROC AUC)
    # ---------------------------
    if len(results_df) > 1:
        plt.figure(figsize=(12, 6))
        x_pos = np.arange(len(results_df))
        plt.bar(x_pos, results_df["roc_auc"], alpha=0.7)
        plt.xlabel("Modelo", fontsize=12)
        plt.ylabel("ROC AUC", fontsize=12)
        plt.title(
            f"Comparación de Modelos - {view_name.upper()}",
            fontsize=14,
            fontweight="bold",
        )
        plt.xticks(x_pos, results_df["model"], rotation=45, ha="right")
        plt.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(
            output_dir / "models_comparison.jpg", dpi=300, bbox_inches="tight"
        )
        plt.close()

    # =====================================================
    # 1) Gráfica F1 Train vs Test por modelo
    # =====================================================
    if {"f1_train", "f1_test"}.issubset(results_df.columns):
        plt.figure(figsize=(10, 8))
        for _, row in results_df.iterrows():
            plt.scatter(row["f1_train"], row["f1_test"], s=80, label=row["model"])
        max_val = max(results_df["f1_train"].max(), results_df["f1_test"].max()) + 0.05
        plt.plot([0, max_val], [0, max_val], "k--")
        plt.xlim(0, max_val)
        plt.ylim(0, max_val)
        plt.xlabel("F1 Train", fontsize=12)
        plt.ylabel("F1 Test", fontsize=12)
        plt.title(
            f"F1 Train vs Test por modelo ({view_name.upper()})",
            fontsize=14,
            fontweight="bold",
        )
        plt.legend(title="Model", fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            output_dir / "benchmark_f1_train_test.jpg",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    # =====================================================
    # 2) Permutation importance (Top 20 features)
    # =====================================================
    try:
        result = permutation_importance(
            best_model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=42,
            scoring="f1",
            n_jobs=2,
        )

        importances = result.importances_mean
        feature_names = X_test.columns

        # Top 20
        idx_sorted = np.argsort(np.abs(importances))[::-1][:20]
        top_features = feature_names[idx_sorted]
        top_importances = importances[idx_sorted]

        plt.figure(figsize=(10, 8))
        plt.barh(top_features, top_importances)
        plt.gca().invert_yaxis()
        plt.xlabel("Impacto medio en F1 al permutar", fontsize=12)
        plt.title(
            f"Top 20 variables según permutation importance\nModelo: {best_name} ({view_name.upper()})",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(
            output_dir / "feature_importance_permutation.jpg",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    except Exception as e:
        logger.warning(
            "No se pudo calcular permutation importance para %s: %s",
            view_name,
            e,
        )


# -------------------------------------------------------------------
# Comparación entre vistas Application vs Behavior
# -------------------------------------------------------------------


def compare_views(res_app, res_beh):
    """Compara resultados entre vistas Application y Behavior."""
    logger.info("=== Comparación APPLICATION vs BEHAVIOR ===")

    plt.figure(figsize=(12, 8))

    for res, label in [(res_app, "APPLICATION"), (res_beh, "BEHAVIOR")]:
        if res["best_model"] is not None:
            y_proba = res["best_model"].predict_proba(res["X_test"])[:, 1]
            fpr, tpr, _ = roc_curve(res["y_test"], y_proba)
            roc_auc = roc_auc_score(res["y_test"], y_proba)
            plt.plot(
                fpr,
                tpr,
                label=f"{label} - {res['best_name']} (AUC={roc_auc:.4f})",
                linewidth=2,
            )

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves - APPLICATION vs BEHAVIOR", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        BASE_OUTPUT_DIR / "roc_curve_application_vs_behavior.jpg",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    diff = res_app["best_roc_auc"] - res_beh["best_roc_auc"]
    with open(BASE_OUTPUT_DIR / "model_report_application_vs_behavior.md", "w") as f:
        f.write("# Comparación APPLICATION vs BEHAVIOR - Round 3\n\n")
        f.write("## Resumen\n\n")
        f.write("### APPLICATION\n\n")
        f.write(f"- **Mejor modelo**: {res_app['best_name']}\n")
        f.write(f"- **ROC AUC**: {res_app['best_roc_auc']:.4f}\n\n")
        f.write("### BEHAVIOR\n\n")
        f.write(f"- **Mejor modelo**: {res_beh['best_name']}\n")
        f.write(f"- **ROC AUC**: {res_beh['best_roc_auc']:.4f}\n\n")
        f.write("### Diferencia\n\n")
        f.write(f"- **Ventaja de APPLICATION**: {diff:.4f} puntos de AUC\n\n")
        f.write("## Notas sobre Round 3\n\n")
        f.write("En esta ronda se aplicó una separación estricta de variables:\n\n")
        f.write("- **APPLICATION**: Solo usa variables de solicitud (`app_*`), ")
        f.write("socioeconómicas y de buró disponibles en originación.\n")
        f.write("- **BEHAVIOR**: Usa todas las variables, incluyendo historial de pagos y morosidad.\n\n")
        f.write("Esto elimina el leakage que existía en rondas anteriores donde Application ")
        f.write("usaba variables de comportamiento histórico.\n")

    logger.info(
        "APPLICATION: %.4f | BEHAVIOR: %.4f | Diferencia: %.4f",
        res_app["best_roc_auc"],
        res_beh["best_roc_auc"],
        diff,
    )


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------


def main():
    logger.info("=" * 60)
    logger.info("Round 3 - Entrenamiento de Modelos de Riesgo Crediticio")
    logger.info("Datasets preprocesados (Application & Behavior)")
    logger.info("SEPARACIÓN ESTRICTA DE VARIABLES (sin leakage)")
    logger.info("=" * 60)
    logger.info("Dispositivo: %s", DEVICE)
    logger.info("GPU disponible: %s", USE_GPU)

    try:
        application, behavior = load_datasets_application_and_behavior()

        res_app = train_and_evaluate_view("application", application)
        res_beh = train_and_evaluate_view("behavior", behavior)

        compare_views(res_app, res_beh)

        logger.info("=" * 60)
        logger.info("Round 3 completado exitosamente")
        logger.info("=" * 60)

    except Exception as e:
        logger.error("Error durante Round 3: %s", e, exc_info=True)
        raise


if __name__ == "__main__":
    main()

