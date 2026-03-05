import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from tqdm_joblib import tqdm_joblib


# -------------------------------------------------------------------
# Configuración de paths, logging y dispositivo
# -------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "1_Data" / "Processed"
OUTPUT_DIR = ROOT_DIR / "6_MLOps" / "notebooks" / "model_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUTPUT_DIR / "training_log.log"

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


# -------------------------------------------------------------------
# Target Mean Encoding para columnas categóricas de alta cardinalidad
# -------------------------------------------------------------------


class TargetMeanEncoder(BaseEstimator, TransformerMixin):
    """
    Codificador simple de media de la target por categoría.
    Se aplica a columnas categóricas de alta cardinalidad.
    """

    def __init__(self):
        self.target_means_ = {}
        self.global_mean_ = None
        self.feature_names_out_ = None

    def fit(self, X, y):
        X_df = pd.DataFrame(X).copy()
        self.global_mean_ = float(np.mean(y))
        self.target_means_ = {}

        for col in X_df.columns:
            means = (
                pd.DataFrame({col: X_df[col], "y": y})
                .groupby(col)["y"]
                .mean()
                .to_dict()
            )
            self.target_means_[col] = means

        self.feature_names_out_ = [f"{col}_te" for col in X_df.columns]
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        encoded_cols = []

        for col in X_df.columns:
            mapping = self.target_means_.get(col, {})
            encoded = X_df[col].map(mapping).fillna(self.global_mean_).astype(float)
            encoded_cols.append(encoded.values.reshape(-1, 1))

        encoded_array = np.hstack(encoded_cols)
        return encoded_array

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


# -------------------------------------------------------------------
# Carga de datos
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


def load_data() -> tuple[pd.DataFrame, pd.Series]:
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

    # Eliminamos columnas identificadoras / auxiliares
    drop_cols = [c for c in IDENTIFIER_COLS + AUX_TARGET_COLS if c in df.columns]
    df_model = df.drop(columns=drop_cols, errors="ignore").copy()

    # Aplicar lógica de Cold Start (clientes nuevos)
    df_model = apply_cold_start_features(df_model)

    y = df_model[TARGET_COL].astype(int)
    X = df_model.drop(columns=[TARGET_COL])

    logger.info("Dataset cargado. Registros: %s, Features: %s", X.shape[0], X.shape[1])
    logger.info("Tasa de default: %.2f%%", y.mean() * 100)
    return X, y


# -------------------------------------------------------------------
# Cold Start: imputación diferenciada y flag de cliente nuevo
# -------------------------------------------------------------------


def apply_cold_start_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica la lógica de manejo de clientes nuevos (Cold Start):
    - Imputación diferenciada (-1) para variables históricas sin información.
    - Creación de la columna binaria 'es_cliente_nuevo'.
    """
    # 1) Identificar y rellenar variables históricas con -1
    # Consideramos como históricas las derivadas de pagos y crédito.
    vars_historicas_prefijos = ("pay_", "credit_")
    vars_historicas = [
        c
        for c in df.columns
        if c.startswith(vars_historicas_prefijos) and pd.api.types.is_numeric_dtype(df[c])
    ]

    # Añadimos manualmente algunas columnas históricas relevantes si existen
    extras_historicas = [
        "monto_facturado_6m",
        "monto_pagado_6m",
        "ratio_pago_6m",
    ]
    for col in extras_historicas:
        if col in df.columns and col not in vars_historicas:
            vars_historicas.append(col)

    for col in vars_historicas:
        df[col] = df[col].fillna(-1)

    # 2) Crear la variable 'es_cliente_nuevo' usando un proxy de antigüedad
    # Preferimos 'credit_num_creditos' como indicador de historial crediticio.
    if "credit_num_creditos" in df.columns:
        df["es_cliente_nuevo"] = df["credit_num_creditos"].fillna(0).eq(0).astype(int)
        # Usamos 'credit_num_creditos' como proxy de antigüedad del historial crediticio
    elif "antiguedad_laboral" in df.columns:
        df["es_cliente_nuevo"] = df["antiguedad_laboral"].fillna(0).eq(0).astype(int)
        # Usamos 'antiguedad_laboral' como proxy de antigüedad del cliente
    else:
        df["es_cliente_nuevo"] = 0  # placeholder si no hay un proxy claro
        # TODO: ajustar la lógica de 'es_cliente_nuevo' cuando se disponga de la columna adecuada

    return df


# -------------------------------------------------------------------
# Definición de modelos
# -------------------------------------------------------------------

def build_model_space(scale_pos_weight: float) -> dict:
    """Devuelve el diccionario de modelos e hiperparámetros."""
    model_space = {
        "LogisticRegression": {
            "estimator": LogisticRegression(
                random_state=42,
                class_weight="balanced",
                max_iter=500,
                n_jobs=-1,
            ),
            "param_grid": {
                "C": [0.1, 1.0, 10.0],
                "penalty": ["l2"],
                "solver": ["lbfgs", "saga"],
            },
        },
        "RandomForest": {
            "estimator": RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            ),
            "param_grid": {
                "n_estimators": [100, 300],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            },
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                random_state=42,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                # Usamos 'hist' siempre para evitar errores cuando XGBoost no está compilado con soporte GPU
                tree_method="hist",
            ),
            "param_grid": {
                "n_estimators": [200, 400],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            },
        },
        "LightGBM": {
            "estimator": LGBMClassifier(
                random_state=42,
                class_weight="balanced",
                objective="binary",
                device="gpu" if USE_GPU else "cpu",
            ),
            "param_grid": {
                "n_estimators": [200, 400],
                "learning_rate": [0.05, 0.1],
                "num_leaves": [31, 63],
                "max_depth": [-1, 10],
                "min_child_samples": [20, 40],
            },
        },
        # CatBoost se desactiva en Round 2 por problemas de memoria al convertir
        # la matriz dispersa a densa (toarray() ~ decenas de GB).
        # Si se reintroduce en el futuro, convendrá usarlo sin OneHotEncoder,
        # alimentando directamente variables categóricas crudas.
    }
    return model_space


# -------------------------------------------------------------------
# Entrenamiento y evaluación
# -------------------------------------------------------------------

def train_and_evaluate():
    X, y = load_data()

    # División train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Subconjunto para GridSearch (reduce carga de memoria/tiempo)
    train_size_gs = min(50000, len(X_train))
    X_train_gs, _, y_train_gs, _ = train_test_split(
        X_train,
        y_train,
        train_size=train_size_gs,
        stratify=y_train,
        random_state=42,
    )

    # Preprocesador:
    # - Target encoding para categóricas de alta cardinalidad
    # - One-hot para categóricas de baja cardinalidad
    # - Passthrough para numéricas
    categorical_all = X_train.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X_train.columns.difference(categorical_all).tolist()

    HIGH_CARD_THRESHOLD = 50
    high_card_cats = [
        c for c in categorical_all if X_train[c].nunique(dropna=False) > HIGH_CARD_THRESHOLD
    ]
    low_card_cats = [c for c in categorical_all if c not in high_card_cats]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat_high_te",
                TargetMeanEncoder(),
                high_card_cats,
            ),
            (
                "cat_low_oh",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                low_card_cats,
            ),
            ("num", "passthrough", numeric_cols),
        ]
    )

    # Ajuste de pesos para clase minoritaria
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)
    logger.info("scale_pos_weight: %.2f", scale_pos_weight)

    model_space = build_model_space(scale_pos_weight)

    results = []
    trained_models = {}
    proba_per_model = {}

    for model_name in tqdm(model_space.keys(), desc="Modelos", unit="modelo"):
        cfg = model_space[model_name]
        estimator = cfg["estimator"]
        param_grid = cfg["param_grid"]

        logger.info("Entrenando modelo: %s", model_name)

        # Cada modelo envuelto con el mismo preprocesador
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )

        # Ajustar nombres de hiperparámetros al pipeline
        grid = {f"model__{k}": v for k, v in param_grid.items()}

        clf = GridSearchCV(
            pipe,
            param_grid=grid,
            cv=3,
            scoring="f1",
            # n_jobs=1 para evitar explosión de procesos y consumo de RAM
            n_jobs=1,
            refit=True,
        )

        with tqdm_joblib(tqdm(desc=f"Grid {model_name}", total=None)):
            clf.fit(X_train_gs, y_train_gs)

        best_model = clf.best_estimator_
        trained_models[model_name] = best_model

        y_pred_train = best_model.predict(X_train)
        y_pred_test = best_model.predict(X_test)

        if hasattr(best_model, "predict_proba"):
            proba_per_model[model_name] = best_model.predict_proba(X_test)[:, 1]
        else:
            decision = best_model.decision_function(X_test)
            proba_per_model[model_name] = (decision - decision.min()) / (
                decision.max() - decision.min()
            )

        f1_train = f1_score(y_train, y_pred_train)
        f1_test = f1_score(y_test, y_pred_test)

        results.append(
            {
                "Model": model_name,
                "F1_Train": f1_train,
                "F1_Test": f1_test,
                "Best_Params": clf.best_params_,
            }
        )

        logger.info(
            "Modelo %s entrenado. F1 Train: %.4f | F1 Test: %.4f",
            model_name,
            f1_train,
            f1_test,
        )

    results_df = pd.DataFrame(results).set_index("Model")
    results_path = OUTPUT_DIR / "models_benchmark.csv"
    results_df.to_csv(results_path)
    logger.info("Benchmark guardado en %s", results_path)

    # Seleccionar mejor modelo según F1_Test
    best_model_name = results_df["F1_Test"].idxmax()
    best_model = trained_models[best_model_name]
    logger.info("Mejor modelo: %s", best_model_name)

    # Probabilidades para curvas (mejor modelo)
    proba_test = proba_per_model[best_model_name]

    # ROC / PR
    fpr, tpr, _ = roc_curve(y_test, proba_test)
    precision, recall, _ = precision_recall_curve(y_test, proba_test)
    roc_auc = roc_auc_score(y_test, proba_test)
    pr_auc = average_precision_score(y_test, proba_test)

    # ------------------------------------------------------------------
    # Gráficos
    # ------------------------------------------------------------------

    # 1) Benchmark de modelos
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=results_df.reset_index(),
        x="F1_Train",
        y="F1_Test",
        hue="Model",
        s=120,
    )
    min_val = min(results_df["F1_Train"].min(), results_df["F1_Test"].min()) - 0.02
    max_val = max(results_df["F1_Train"].max(), results_df["F1_Test"].max()) + 0.02
    plt.plot([min_val, max_val], [min_val, max_val], "k--", lw=2)
    plt.title("F1 Train vs Test por modelo")
    plt.xlabel("F1 Train")
    plt.ylabel("F1 Test")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.axis([min_val, max_val, min_val, max_val])
    bench_img = OUTPUT_DIR / "benchmark_f1_train_test.jpg"
    plt.savefig(bench_img, dpi=200)
    plt.close()

    # 2) Curva ROC - mejor modelo
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{best_model_name} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    plt.title("Curva ROC - mejor modelo")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_img = OUTPUT_DIR / "roc_curve_best_model.jpg"
    plt.savefig(roc_img, dpi=200)
    plt.close()

    # 3) Curva Precision-Recall - mejor modelo
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"{best_model_name} (AP={pr_auc:.3f})")
    baseline = y_test.mean()
    plt.hlines(
        baseline,
        0,
        1,
        colors="k",
        linestyles="--",
        label=f"Baseline (pos={baseline:.2f})",
    )
    plt.title("Curva Precision-Recall - mejor modelo")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_img = OUTPUT_DIR / "pr_curve_best_model.jpg"
    plt.savefig(pr_img, dpi=200)
    plt.close()

    # 3b) Curvas ROC comparativas (todos los modelos)
    plt.figure(figsize=(7, 6))
    for name, proba in proba_per_model.items():
        fpr_m, tpr_m, _ = roc_curve(y_test, proba)
        auc_m = roc_auc_score(y_test, proba)
        plt.plot(fpr_m, tpr_m, label=f"{name} (AUC={auc_m:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    plt.title("Curvas ROC comparativas")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_all_img = OUTPUT_DIR / "roc_curve_all_models.jpg"
    plt.savefig(roc_all_img, dpi=200)
    plt.close()

    # 3c) Curvas Precision-Recall comparativas (todos los modelos)
    plt.figure(figsize=(7, 6))
    for name, proba in proba_per_model.items():
        precision_m, recall_m, _ = precision_recall_curve(y_test, proba)
        ap_m = average_precision_score(y_test, proba)
        plt.plot(recall_m, precision_m, label=f"{name} (AP={ap_m:.3f})")
    baseline = y_test.mean()
    plt.hlines(
        baseline,
        0,
        1,
        colors="k",
        linestyles="--",
        label=f"Baseline (pos={baseline:.2f})",
    )
    plt.title("Curvas Precision-Recall comparativas")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_all_img = OUTPUT_DIR / "pr_curve_all_models.jpg"
    plt.savefig(pr_all_img, dpi=200)
    plt.close()

    # 4) Permutation importance sobre un subconjunto para no explotar memoria
    logger.info("Calculando permutation importance para el mejor modelo")
    sample_frac = min(0.3, 5000 / len(X_test))
    X_perm = X_test.sample(frac=sample_frac, random_state=42)
    y_perm = y_test.loc[X_perm.index]

    perm_result = permutation_importance(
        best_model,
        X_perm,
        y_perm,
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
        scoring="f1",
    )

    importances = pd.DataFrame(
        {
            "Feature": X.columns,
            "Importance": perm_result.importances_mean,
            "Std": perm_result.importances_std,
        }
    ).sort_values("Importance", ascending=False)

    imp_path = OUTPUT_DIR / "feature_importance_permutation.csv"
    importances.to_csv(imp_path, index=False)

    top_imp = importances.head(20)
    plt.figure(figsize=(8, 6))
    sns.barplot(data=top_imp, x="Importance", y="Feature", palette="crest")
    plt.title(f"Top 20 variables según permutation importance\nModelo: {best_model_name}")
    plt.xlabel("Impacto medio en F1 al permutar")
    plt.ylabel("Feature")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    imp_img = OUTPUT_DIR / "feature_importance_permutation.jpg"
    plt.savefig(imp_img, dpi=200)
    plt.close()

    # Reporte de clasificación
    y_pred_best = best_model.predict(X_test)
    report = classification_report(y_test, y_pred_best)
    logger.info("Reporte clasificación mejor modelo:\n%s", report)

    # ------------------------------------------------------------------
    # Informe en Markdown
    # ------------------------------------------------------------------
    report_path = OUTPUT_DIR / "model_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Informe de entrenamiento de modelos de riesgo de crédito\n\n")

        # Resumen ejecutivo
        f.write("## Resumen\n\n")
        f.write(f"- Mejor modelo: **{best_model_name}**\n")
        f.write(f"- F1 en test: **{results_df.loc[best_model_name, 'F1_Test']:.4f}**\n")
        f.write(f"- ROC AUC: **{roc_auc:.4f}**\n")
        f.write(f"- PR AUC: **{pr_auc:.4f}**\n\n")

        # Tabla de benchmark
        f.write("## Benchmark de modelos\n\n")
        f.write(
            "Resultados de F1 en train y test para cada modelo "
            "(ver también `models_benchmark.csv`):\n\n"
        )
        try:
            f.write(results_df.to_markdown() + "\n\n")
        except Exception:
            # fallback sencillo en caso de que tabulate no esté disponible
            f.write(results_df.to_string() + "\n\n")

        # Gráficas
        f.write("## Gráficas generadas\n\n")
        f.write("### F1 Train vs Test por modelo\n\n")
        f.write("![Benchmark F1](benchmark_f1_train_test.jpg)\n\n")

        f.write("### Curva ROC del mejor modelo\n\n")
        f.write("![ROC curve](roc_curve_best_model.jpg)\n\n")

        f.write("### Curva Precision-Recall del mejor modelo\n\n")
        f.write("![PR curve](pr_curve_best_model.jpg)\n\n")

        # Importancia de variables
        f.write("## Importancia de variables (Permutation Importance)\n\n")
        f.write(
            "Top 20 variables más influyentes según permutation importance "
            "sobre un subconjunto de test.\n\n"
        )
        f.write("![Feature importance](feature_importance_permutation.jpg)\n\n")
        f.write(
            "Ver también el detalle completo en "
            "`feature_importance_permutation.csv`.\n"
        )

    logger.info("Informe Markdown guardado en: %s", report_path)

    print("Entrenamiento completado.")
    print(f"Mejor modelo: {best_model_name}")
    print(f"F1 Test: {results_df.loc[best_model_name, 'F1_Test']:.4f}")
    print(f"ROC AUC: {roc_auc:.4f} | PR AUC: {pr_auc:.4f}")
    print(f"Gráficos, CSVs e informe Markdown guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    start = datetime.now()
    logger.info("==== Inicio de entrenamiento %s ====", start.isoformat())
    try:
        train_and_evaluate()
    except Exception as e:
        logger.exception("Error durante el entrenamiento: %s", e)
        raise
    finally:
        end = datetime.now()
        logger.info("==== Fin de entrenamiento %s (duración: %s) ====", end.isoformat(), end - start)


