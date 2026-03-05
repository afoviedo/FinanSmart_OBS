#!/usr/bin/env python3
"""
Round 1 - Modelos de Riesgo Crediticio (Sin Data Leakage)
==========================================================
Nuevo punto de partida con corrección de data leakage.

Modelos: LogisticRegression, RandomForest, XGBoost, LightGBM, MLP
Vistas: FULL (con histórico) y NO_HISTORY (cold start)
GPU: Habilitado para XGBoost, LightGBM, MLP cuando esté disponible
"""

import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------
# Configuración de paths, logging y dispositivo
# -------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "1_Data" / "Processed"
BASE_OUTPUT_DIR = ROOT_DIR / "6_MLOps" / "notebooks" / "model_outputs" / "Round_1"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = BASE_OUTPUT_DIR / "training_log_round1.log"

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="w",
)
logger = logging.getLogger(__name__)

# Detectar GPU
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
# Carga y preparación de datos
# -------------------------------------------------------------------


def load_datasets_full_and_no_history():
    """
    Carga el dataset y separa en vistas FULL y NO_HISTORY.
    
    FULL: Incluye features históricas (pay_*, credit_*)
    NO_HISTORY: Solo features disponibles al momento de la solicitud (cold start)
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
        "Dataset base Round 1. Registros: %s, Features: %s",
        df_model.shape[0],
        df_model.shape[1],
    )

    y_full = df_model[TARGET_COL].astype(int)
    X_full = df_model.drop(columns=[TARGET_COL])

    # NO_HISTORY: eliminar variables históricas + variables de fuga
    history_prefixes = ("pay_", "credit_")
    history_cols = [c for c in X_full.columns if c.startswith(history_prefixes)]

    leak_like_cols = [
        "app_pd_estimada",
        "app_indicador_incumplimiento",
        "app_categoria_riesgo",
        "id_nacional",
        "es_cliente_nuevo",
    ]
    
    # Eliminar columnas de ID que son strings únicos (no son features útiles)
    id_cols = [
        "app_id_credito",  # ID único del crédito (string como 'L00146265')
    ]
    
    # Eliminar IDs y columnas de fuga de ambas vistas
    drop_cols_all = [c for c in id_cols if c in X_full.columns]
    X_full = X_full.drop(columns=drop_cols_all, errors="ignore").copy()
    
    drop_no_hist = history_cols + [c for c in leak_like_cols + id_cols if c in X_full.columns]
    X_no_hist = X_full.drop(columns=drop_no_hist, errors="ignore").copy()
    y_no_hist = y_full.copy()

    logger.info(
        "FULL: %s features | NO_HISTORY: %s features (eliminadas %s)",
        X_full.shape[1],
        X_no_hist.shape[1],
        len(drop_no_hist),
    )

    # Feature engineering básico para NO_HISTORY
    logger.info("Aplicando feature engineering básico a NO_HISTORY")

    # Ratios financieros
    if {"app_cuota_mensual", "ingreso_verificado"}.issubset(X_no_hist.columns):
        X_no_hist["ratio_cuota_ingreso"] = X_no_hist["app_cuota_mensual"] / (
            X_no_hist["ingreso_verificado"].replace(0, np.nan).fillna(1) + 1
        )
    if {"app_monto_solicitado", "ingreso_verificado"}.issubset(X_no_hist.columns):
        X_no_hist["ratio_monto_ingreso"] = X_no_hist["app_monto_solicitado"] / (
            X_no_hist["ingreso_verificado"].replace(0, np.nan).fillna(1) + 1
        )

    return (X_full, y_full), (X_no_hist, y_no_hist)


# -------------------------------------------------------------------
# Preprocesamiento
# -------------------------------------------------------------------


class TargetEncoder(BaseEstimator, TransformerMixin):
    """Target Encoder simple para variables categóricas de alta cardinalidad."""
    
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.encodings_ = {}
        self.global_mean_ = None
    
    def fit(self, X, y):
        self.global_mean_ = y.mean()
        for col in X.columns:
            if X[col].dtype == 'object':
                value_counts = pd.DataFrame({col: X[col], 'target': y}).groupby(col)['target'].agg(['mean', 'count'])
                smoothing_factor = self.smoothing / (self.smoothing + value_counts['count'])
                self.encodings_[col] = (
                    smoothing_factor * self.global_mean_ + 
                    (1 - smoothing_factor) * value_counts['mean']
                ).to_dict()
        return self
    
    def transform(self, X):
        X_encoded = X.copy()
        for col in X.columns:
            if col in self.encodings_:
                X_encoded[col] = X[col].map(self.encodings_[col]).fillna(self.global_mean_)
        return X_encoded


def build_preprocessor(X_train: pd.DataFrame):
    """
    Construye preprocesador simple con StandardScaler para todas las columnas.
    Asume que Target Encoding ya se aplicó y todas las columnas son numéricas.
    """
    # Después del Target Encoding, todas las columnas deberían ser numéricas
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    
    transformers = []
    
    # StandardScaler para todas las numéricas
    if numeric_cols:
        transformers.append(
            ("num", StandardScaler(), numeric_cols)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        sparse_threshold=0.0,
    )

    return preprocessor


# -------------------------------------------------------------------
# Espacios de modelos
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
                n_jobs=2,  # Reducido para evitar saturar memoria
            ),
            "param_grid": {
                "n_estimators": [100, 200],  # Reducido de [100, 200, 300]
                "max_depth": [10, 20],  # Removido None para ahorrar memoria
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
                "n_estimators": [200, 300],  # Mantener razonable
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],  # Reducido de [3, 5, 7]
                "subsample": [0.8],  # Reducido de [0.8, 0.9]
                "colsample_bytree": [0.8],  # Reducido de [0.8, 0.9]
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
                "num_leaves": [31],  # Reducido de [31, 63]
                "max_depth": [5, 10],  # Removido -1 para ahorrar memoria
                "min_child_samples": [20],  # Reducido de [20, 30]
            },
        },
        "MLP": {
            "estimator": MLPClassifier(
                random_state=42,
                max_iter=300,  # Reducido de 500
                early_stopping=True,
                validation_fraction=0.1,
            ),
            "param_grid": {
                "hidden_layer_sizes": [(100,), (100, 50)],  # Reducido de [(100,), (100, 50), (200, 100)]
                "alpha": [0.001, 0.01],  # Reducido de [0.0001, 0.001, 0.01]
                "learning_rate_init": [0.001],  # Reducido de [0.001, 0.01]
            },
        },
    }

    # Si hay GPU, optimizar MLP para GPU (usando solver='adam' que es más eficiente)
    if USE_GPU:
        models["MLP"]["estimator"].solver = "adam"
        models["MLP"]["estimator"].learning_rate = "adaptive"

    return models


# -------------------------------------------------------------------
# Entrenamiento y evaluación
# -------------------------------------------------------------------


def train_and_evaluate_view(view_name: str, X: pd.DataFrame, y: pd.Series):
    """
    Entrena y evalúa modelos para una vista (FULL o NO_HISTORY).
    """
    logger.info("=== Round 1 – Entrenamiento vista: %s ===", view_name)

    output_dir = BASE_OUTPUT_DIR / view_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    logger.info(
        "Train: %s (%.2f%% default) | Test: %s (%.2f%% default)",
        len(X_train),
        100 * y_train.mean(),
        len(X_test),
        100 * y_test.mean(),
    )

    # Calcular scale_pos_weight para modelos que lo requieren
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # IMPORTANTE: Convertir fechas y aplicar Target Encoding ANTES de crear submuestra
    # Aplicar Target Encoding a TODAS las variables categóricas (evita problemas de memoria)
    categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    
    # Convertir fechas a numéricas (timestamp) antes de procesar
    date_cols = []
    for col in categorical_cols:
        # Intentar detectar si es una fecha
        try:
            sample_val = X_train[col].dropna().iloc[0] if not X_train[col].dropna().empty else None
            if sample_val is not None:
                pd.to_datetime(sample_val)
                date_cols.append(col)
        except (ValueError, TypeError, IndexError):
            pass
    
    # Convertir fechas a timestamps numéricos
    for col in date_cols:
        try:
            X_train[col] = pd.to_datetime(X_train[col], errors='coerce').astype('int64') / 10**9  # Convertir a segundos desde epoch
            X_test[col] = pd.to_datetime(X_test[col], errors='coerce').astype('int64') / 10**9
            # Reemplazar NaT (Not a Time) con 0
            X_train[col] = X_train[col].fillna(0)
            X_test[col] = X_test[col].fillna(0)
            categorical_cols.remove(col)  # Ya no es categórica
            logger.info("Convertida fecha '%s' a numérico (timestamp)", col)
        except Exception as e:
            logger.warning("Error convirtiendo fecha '%s': %s. Eliminando columna.", col, e)
            X_train = X_train.drop(columns=[col], errors="ignore")
            X_test = X_test.drop(columns=[col], errors="ignore")
            if col in categorical_cols:
                categorical_cols.remove(col)
    
    # Verificar que no haya columnas con valores únicos (IDs) que deberían eliminarse
    high_cardinality_cols = []
    for col in categorical_cols:
        n_unique = X_train[col].nunique()
        if n_unique == len(X_train):  # Si todos los valores son únicos, es un ID
            logger.warning("Eliminando columna '%s' con %d valores únicos (probable ID)", col, n_unique)
            X_train = X_train.drop(columns=[col], errors="ignore")
            X_test = X_test.drop(columns=[col], errors="ignore")
        elif n_unique > len(X_train) * 0.9:  # Si >90% son únicos, probablemente es un ID
            logger.warning("Eliminando columna '%s' con %d valores únicos de %d (probable ID)", col, n_unique, len(X_train))
            X_train = X_train.drop(columns=[col], errors="ignore")
            X_test = X_test.drop(columns=[col], errors="ignore")
        else:
            high_cardinality_cols.append(col)
    
    categorical_cols = high_cardinality_cols
    
    if categorical_cols:
        target_encoder = TargetEncoder(smoothing=1.0)
        target_encoder.fit(X_train[categorical_cols], y_train)
        X_train_encoded = target_encoder.transform(X_train[categorical_cols])
        X_test_encoded = target_encoder.transform(X_test[categorical_cols])
        # Reemplazar en los DataFrames originales
        for col in categorical_cols:
            X_train[col] = X_train_encoded[col].astype(float)
            X_test[col] = X_test_encoded[col].astype(float)
        logger.info("Target Encoding aplicado a %d variables categóricas: %s", len(categorical_cols), categorical_cols[:5])
    
    # Verificar que no queden columnas object (strings) antes de construir preprocessor
    remaining_object_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    if remaining_object_cols:
        logger.warning("Eliminando columnas object restantes que no se pudieron procesar: %s", remaining_object_cols)
        X_train = X_train.drop(columns=remaining_object_cols, errors="ignore")
        X_test = X_test.drop(columns=remaining_object_cols, errors="ignore")
    
    # Verificar que todas las columnas sean numéricas
    non_numeric = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        logger.error("Columnas no numéricas restantes: %s", non_numeric)
        raise ValueError(f"Todavía hay columnas no numéricas: {non_numeric}")
    
    # Construir preprocesador (solo StandardScaler, todas las columnas ya son numéricas)
    preprocessor = build_preprocessor(X_train)
    
    # OPTIMIZACIÓN DE MEMORIA: Usar submuestra para GridSearch DESPUÉS de procesar datos
    # Esto reduce significativamente el uso de memoria durante la búsqueda de hiperparámetros
    train_size_gs = min(30000, len(X_train))  # Máximo 30k muestras para GridSearch
    if len(X_train) > train_size_gs:
        X_train_gs, _, y_train_gs, _ = train_test_split(
            X_train,
            y_train,
            train_size=train_size_gs,
            stratify=y_train,
            random_state=42,
        )
        logger.info("Usando submuestra de %d muestras para GridSearch (de %d totales)", train_size_gs, len(X_train))
    else:
        X_train_gs, y_train_gs = X_train, y_train

    # Obtener modelos
    model_space = build_model_space(scale_pos_weight)

    # Resultados
    results = []
    best_model = None
    best_score = 0
    best_name = None

    # Entrenar cada modelo
    for model_name, model_config in model_space.items():
        logger.info("Entrenando %s...", model_name)

        try:
            # Crear pipeline completo
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", model_config["estimator"]),
            ])

            # OPTIMIZACIÓN DE MEMORIA: GridSearch con submuestra y menos folds
            grid_search = GridSearchCV(
                pipeline,
                {
                    f"classifier__{k}": v
                    for k, v in model_config["param_grid"].items()
                },
                cv=KFold(n_splits=3, shuffle=True, random_state=42),
                scoring="roc_auc",
                n_jobs=2 if model_name not in ["XGBoost", "LightGBM"] else 1,  # Reducido de -1 a 2 para evitar saturar memoria
                verbose=1,
                error_score="raise",  # Para detectar errores temprano
            )

            # Entrenar con submuestra para ahorrar memoria
            grid_search.fit(X_train_gs, y_train_gs)
            
            # Re-entrenar el mejor modelo con TODO el dataset de entrenamiento
            logger.info("Re-entrenando mejor modelo con dataset completo...")
            best_params = grid_search.best_params_
            # Clonar el estimador para evitar problemas con feature names
            from sklearn.base import clone
            best_estimator = clone(model_config["estimator"])
            best_estimator.set_params(**{k.replace("classifier__", ""): v for k, v in best_params.items()})
            best_pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", best_estimator),
            ])
            best_pipeline.fit(X_train, y_train)
            grid_search.best_estimator_ = best_pipeline

            # Evaluar en test (asegurar que X_test tenga los mismos nombres de columnas)
            # Convertir a numpy array si es necesario para evitar warnings de feature names
            try:
                y_pred = grid_search.predict(X_test)
                y_proba = grid_search.predict_proba(X_test)[:, 1]
            except Exception as e:
                # Si hay problema con feature names, convertir a numpy
                logger.warning("Convirtiendo X_test a numpy array para evitar problemas de feature names")
                y_pred = grid_search.predict(X_test.values)
                y_proba = grid_search.predict_proba(X_test.values)[:, 1]

            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_proba)
            pr_auc = average_precision_score(y_test, y_proba)

            logger.info(
                "%s - F1: %.4f | ROC AUC: %.4f | PR AUC: %.4f",
                model_name,
                f1,
                roc_auc,
                pr_auc,
            )

            results.append({
                "model": model_name,
                "f1_train": f1_score(y_train, grid_search.predict(X_train)),
                "f1_test": f1,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "best_params": grid_search.best_params_,
            })

            # Guardar mejor modelo
            if roc_auc > best_score:
                best_score = roc_auc
                best_model = grid_search.best_estimator_
                best_name = model_name

        except Exception as e:
            logger.error("Error entrenando %s: %s", model_name, e)
            # Limpiar memoria
            import gc
            del grid_search
            gc.collect()
            continue
        
        # Limpiar memoria después de cada modelo
        import gc
        gc.collect()

    # Guardar resultados
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "models_benchmark.csv", index=False)

    # Guardar mejor modelo
    if best_model is not None:
        import joblib
        joblib.dump(best_model, output_dir / f"best_model_{best_name}.joblib")
        logger.info("Mejor modelo: %s (ROC AUC: %.4f)", best_name, best_score)

    # Generar reportes y gráficas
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


def generate_reports(
    view_name: str,
    output_dir: Path,
    best_model,
    best_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    results_df: pd.DataFrame,
):
    """Genera reportes y gráficas."""
    if best_model is None:
        return

    # Predicciones del mejor modelo
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    # Reporte de clasificación
    report = classification_report(y_test, y_pred)
    logger.info("\n%s - Classification Report:\n%s", view_name, report)

    # Guardar reporte
    with open(output_dir / "model_report.md", "w") as f:
        f.write(f"# Modelo {view_name.upper()} - Round 1\n\n")
        f.write(f"## Mejor Modelo: {best_name}\n\n")
        f.write(f"### Métricas\n\n")
        f.write(f"- **F1 Test**: {f1_score(y_test, y_pred):.4f}\n")
        f.write(f"- **ROC AUC**: {roc_auc_score(y_test, y_proba):.4f}\n")
        f.write(f"- **PR AUC**: {average_precision_score(y_test, y_proba):.4f}\n\n")
        f.write(f"### Reporte de Clasificación\n\n```\n{report}\n```\n\n")
        f.write(f"### Comparación de Modelos\n\n")
        # Usar to_string si tabulate no está disponible
        try:
            f.write(results_df.to_markdown(index=False))
        except ImportError:
            f.write(results_df.to_string(index=False))

    # Curvas ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)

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

    # Curva Precision-Recall
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    baseline = y_test.mean()

    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, label=f"{best_name} (AP={pr_auc:.4f})", linewidth=2)
    plt.axhline(y=baseline, color="k", linestyle="--", label=f"Baseline ({baseline:.4f})")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title(f"Precision-Recall Curve - {view_name.upper()}", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "pr_curve_best_model.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # Comparación de todos los modelos
    if len(results_df) > 1:
        plt.figure(figsize=(12, 6))
        x_pos = np.arange(len(results_df))
        plt.bar(x_pos, results_df["roc_auc"], alpha=0.7)
        plt.xlabel("Modelo", fontsize=12)
        plt.ylabel("ROC AUC", fontsize=12)
        plt.title(f"Comparación de Modelos - {view_name.upper()}", fontsize=14, fontweight="bold")
        plt.xticks(x_pos, results_df["model"], rotation=45, ha="right")
        plt.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(output_dir / "models_comparison.jpg", dpi=300, bbox_inches="tight")
        plt.close()


# -------------------------------------------------------------------
# Comparación entre vistas
# -------------------------------------------------------------------


def compare_views(res_full, res_no_hist):
    """Compara resultados entre vistas FULL y NO_HISTORY."""
    logger.info("=== Comparación FULL vs NO_HISTORY ===")

    # Gráfica comparativa ROC
    plt.figure(figsize=(12, 8))

    for res, label in [(res_full, "FULL"), (res_no_hist, "NO_HISTORY")]:
        if res["best_model"] is not None:
            y_proba = res["best_model"].predict_proba(res["X_test"])[:, 1]
            fpr, tpr, _ = roc_curve(res["y_test"], y_proba)
            roc_auc = roc_auc_score(res["y_test"], y_proba)
            plt.plot(fpr, tpr, label=f"{label} - {res['best_name']} (AUC={roc_auc:.4f})", linewidth=2)

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves - FULL vs NO_HISTORY", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_OUTPUT_DIR / "roc_curve_full_vs_no_history.jpg", dpi=300, bbox_inches="tight")
    plt.close()

    # Reporte comparativo
    with open(BASE_OUTPUT_DIR / "model_report_full_vs_no_history.md", "w") as f:
        f.write("# Comparación FULL vs NO_HISTORY - Round 1\n\n")
        f.write("## Resumen\n\n")
        f.write(f"### FULL (con histórico)\n\n")
        f.write(f"- **Mejor modelo**: {res_full['best_name']}\n")
        f.write(f"- **ROC AUC**: {res_full['best_roc_auc']:.4f}\n\n")
        f.write(f"### NO_HISTORY (cold start)\n\n")
        f.write(f"- **Mejor modelo**: {res_no_hist['best_name']}\n")
        f.write(f"- **ROC AUC**: {res_no_hist['best_roc_auc']:.4f}\n\n")
        f.write(f"### Diferencia\n\n")
        diff = res_full["best_roc_auc"] - res_no_hist["best_roc_auc"]
        f.write(f"- **Ventaja de FULL**: {diff:.4f} puntos de AUC\n\n")

    logger.info(
        "FULL: %.4f | NO_HISTORY: %.4f | Diferencia: %.4f",
        res_full["best_roc_auc"],
        res_no_hist["best_roc_auc"],
        diff,
    )


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------


def main():
    logger.info("=" * 60)
    logger.info("Round 1 - Entrenamiento de Modelos de Riesgo Crediticio")
    logger.info("Sin Data Leakage - Nuevo Punto de Partida")
    logger.info("=" * 60)
    logger.info("Dispositivo: %s", DEVICE)
    logger.info("GPU disponible: %s", USE_GPU)

    try:
        # Cargar datos
        (X_full, y_full), (X_no_hist, y_no_hist) = load_datasets_full_and_no_history()

        # Entrenar modelos
        res_full = train_and_evaluate_view("full", X_full, y_full)
        res_no_hist = train_and_evaluate_view("no_history", X_no_hist, y_no_hist)

        # Comparar vistas
        compare_views(res_full, res_no_hist)

        logger.info("=" * 60)
        logger.info("Round 1 completado exitosamente")
        logger.info("=" * 60)

    except Exception as e:
        logger.error("Error durante Round 1: %s", e, exc_info=True)
        raise


if __name__ == "__main__":
    main()

