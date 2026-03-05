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
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm_joblib import tqdm_joblib


# -------------------------------------------------------------------
# Configuración de paths, logging y dispositivo
# -------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "1_Data" / "Processed"
BASE_OUTPUT_DIR = ROOT_DIR / "6_MLOps" / "notebooks" / "model_outputs" / "Round_4"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = BASE_OUTPUT_DIR / "training_log_round4.log"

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
# Carga de datos y construcción de dos vistas: full vs no_history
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


def load_datasets_full_and_no_history():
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
        "Dataset base para Round 4. Registros: %s, Features: %s",
        df_model.shape[0],
        df_model.shape[1],
    )

    # FULL: todas las columnas disponibles
    y_full = df_model[TARGET_COL].astype(int)
    X_full = df_model.drop(columns=[TARGET_COL])

    # NO_HISTORY: eliminar variables históricas y variables derivadas de motores previos
    # que no estarán disponibles (o serían fuga de información) para clientes nuevos.
    history_prefixes = ("pay_", "credit_")
    history_cols = [c for c in X_full.columns if c.startswith(history_prefixes)]

    # Variables derivadas de un motor previo de riesgo o etiquetas internas
    leak_like_cols = [
        "app_pd_estimada",
        "app_indicador_incumplimiento",
        "app_categoria_riesgo",
        "id_nacional",
        "es_cliente_nuevo",
    ]

    drop_no_hist = history_cols + [c for c in leak_like_cols if c in X_full.columns]

    X_no_hist = X_full.drop(columns=drop_no_hist, errors="ignore").copy()
    y_no_hist = y_full.copy()  # mismas filas

    logger.info(
        "FULL dataset: Registros=%s, Features=%s",
        X_full.shape[0],
        X_full.shape[1],
    )
    logger.info(
        "NO_HISTORY dataset: Registros=%s, Features=%s",
        X_no_hist.shape[0],
        X_no_hist.shape[1],
    )

    return (X_full, y_full), (X_no_hist, y_no_hist)


# -------------------------------------------------------------------
# Preprocesador (One-Hot + numéricas passthrough)
# -------------------------------------------------------------------


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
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
        ]
    )
    return preprocessor


# -------------------------------------------------------------------
# Espacio de modelos (LogReg, XGBoost, LightGBM)
# -------------------------------------------------------------------


def build_model_space(scale_pos_weight: float) -> dict:
    return {
        "LogisticRegression": {
            "estimator": LogisticRegression(
                random_state=42,
                class_weight="balanced",
                max_iter=500,
                n_jobs=-1,
            ),
            "param_grid": {
                "C": [0.1, 1.0],
                "penalty": ["l2"],
                "solver": ["lbfgs"],
            },
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                random_state=42,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                tree_method="hist",
            ),
            "param_grid": {
                "n_estimators": [200],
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
            ),
            "param_grid": {
                "n_estimators": [200],
                "learning_rate": [0.05, 0.1],
                "num_leaves": [31],
                "max_depth": [-1, 10],
                "min_child_samples": [20],
            },
        },
    }


# -------------------------------------------------------------------
# Entrenamiento y evaluación para un dataset (full o no_history)
# -------------------------------------------------------------------


def train_and_evaluate_dataset(dataset_name: str, X: pd.DataFrame, y: pd.Series):
    logger.info("=== Round 4 – Entrenamiento dataset: %s ===", dataset_name)

    output_dir = BASE_OUTPUT_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Submuestra para grid (control memoria/tiempo)
    train_size_gs = min(50000, len(X_train))
    X_train_gs, _, y_train_gs, _ = train_test_split(
        X_train,
        y_train,
        train_size=train_size_gs,
        stratify=y_train,
        random_state=42,
    )

    # Preprocesador
    preprocessor = build_preprocessor(X_train)

    # scale_pos_weight
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)
    logger.info("[%s] scale_pos_weight: %.2f", dataset_name, scale_pos_weight)

    model_space = build_model_space(scale_pos_weight)

    results = []
    trained_models = {}
    proba_per_model = {}

    for model_name in tqdm(model_space.keys(), desc=f"Modelos_{dataset_name}", unit="modelo"):
        cfg = model_space[model_name]
        estimator = cfg["estimator"]
        param_grid = cfg["param_grid"]

        logger.info("[%s] Entrenando modelo: %s", dataset_name, model_name)

        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )

        grid = {f"model__{k}": v for k, v in param_grid.items()}

        clf = GridSearchCV(
            pipe,
            param_grid=grid,
            cv=3,
            scoring="f1",
            n_jobs=1,
            refit=True,
        )

        with tqdm_joblib(tqdm(desc=f"Grid {dataset_name}-{model_name}", total=None)):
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
            "[%s] Modelo %s entrenado. F1 Train: %.4f | F1 Test: %.4f",
            dataset_name,
            model_name,
            f1_train,
            f1_test,
        )

    results_df = pd.DataFrame(results).set_index("Model")
    results_path = output_dir / f"models_benchmark_{dataset_name}.csv"
    results_df.to_csv(results_path)
    logger.info("[%s] Benchmark guardado en %s", dataset_name, results_path)

    # Mejor modelo
    best_model_name = results_df["F1_Test"].idxmax()
    best_model = trained_models[best_model_name]
    logger.info("[%s] Mejor modelo: %s", dataset_name, best_model_name)

    proba_test = proba_per_model[best_model_name]

    # ROC / PR mejor modelo
    fpr, tpr, _ = roc_curve(y_test, proba_test)
    precision, recall, _ = precision_recall_curve(y_test, proba_test)
    roc_auc = roc_auc_score(y_test, proba_test)
    pr_auc = average_precision_score(y_test, proba_test)

    # Gráfico F1 Train vs Test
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
    plt.title(f"F1 Train vs Test por modelo ({dataset_name})")
    plt.xlabel("F1 Train")
    plt.ylabel("F1 Test")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.axis([min_val, max_val, min_val, max_val])
    bench_img = output_dir / f"benchmark_f1_train_test_{dataset_name}.jpg"
    plt.savefig(bench_img, dpi=200)
    plt.close()

    # ROC mejor modelo
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{best_model_name} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    plt.title(f"Curva ROC - mejor modelo ({dataset_name})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_img = output_dir / f"roc_curve_best_model_{dataset_name}.jpg"
    plt.savefig(roc_img, dpi=200)
    plt.close()

    # PR mejor modelo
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
    plt.title(f"Curva Precision-Recall - mejor modelo ({dataset_name})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_img = output_dir / f"pr_curve_best_model_{dataset_name}.jpg"
    plt.savefig(pr_img, dpi=200)
    plt.close()

    # Curvas ROC comparativas
    plt.figure(figsize=(7, 6))
    for name, proba in proba_per_model.items():
        fpr_m, tpr_m, _ = roc_curve(y_test, proba)
        auc_m = roc_auc_score(y_test, proba)
        plt.plot(fpr_m, tpr_m, label=f"{name} (AUC={auc_m:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    plt.title(f"Curvas ROC comparativas ({dataset_name})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_all_img = output_dir / f"roc_curve_all_models_{dataset_name}.jpg"
    plt.savefig(roc_all_img, dpi=200)
    plt.close()

    # Curvas PR comparativas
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
    plt.title(f"Curvas Precision-Recall comparativas ({dataset_name})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_all_img = output_dir / f"pr_curve_all_models_{dataset_name}.jpg"
    plt.savefig(pr_all_img, dpi=200)
    plt.close()

    # Permutation importance
    logger.info("[%s] Calculando permutation importance", dataset_name)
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

    imp_path = output_dir / f"feature_importance_permutation_{dataset_name}.csv"
    importances.to_csv(imp_path, index=False)

    top_imp = importances.head(20)
    plt.figure(figsize=(8, 6))
    sns.barplot(data=top_imp, x="Importance", y="Feature", palette="crest")
    plt.title(
        f"Top 20 variables según permutation importance\nModelo: {best_model_name} ({dataset_name})"
    )
    plt.xlabel("Impacto medio en F1 al permutar")
    plt.ylabel("Feature")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    imp_img = output_dir / f"feature_importance_permutation_{dataset_name}.jpg"
    plt.savefig(imp_img, dpi=200)
    plt.close()

    # Reporte clasificación
    y_pred_best = best_model.predict(X_test)
    report = classification_report(y_test, y_pred_best)
    logger.info("[%s] Reporte clasificación mejor modelo:\n%s", dataset_name, report)

    # Informe Markdown
    report_path = output_dir / f"model_report_{dataset_name}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Informe de modelos ({dataset_name})\n\n")
        f.write("## Resumen\n\n")
        f.write(f"- Mejor modelo: **{best_model_name}**\n")
        f.write(f"- F1 en test: **{results_df.loc[best_model_name, 'F1_Test']:.4f}**\n")
        f.write(f"- ROC AUC: **{roc_auc:.4f}**\n")
        f.write(f"- PR AUC: **{pr_auc:.4f}**\n\n")

        f.write("## Benchmark de modelos\n\n")
        try:
            f.write(results_df.to_markdown() + "\n\n")
        except Exception:
            f.write(results_df.to_string() + "\n\n")

        f.write("## Gráficas generadas\n\n")
        f.write("### F1 Train vs Test\n\n")
        f.write(f"![Benchmark F1]({bench_img.name})\n\n")
        f.write("### ROC del mejor modelo\n\n")
        f.write(f"![ROC best]({roc_img.name})\n\n")
        f.write("### Precision-Recall del mejor modelo\n\n")
        f.write(f"![PR best]({pr_img.name})\n\n")
        f.write("### ROC comparativo\n\n")
        f.write(f"![ROC all]({roc_all_img.name})\n\n")
        f.write("### Precision-Recall comparativo\n\n")
        f.write(f"![PR all]({pr_all_img.name})\n\n")
        f.write("### Importancia de variables (permutation importance)\n\n")
        f.write(f"![Feature importance]({imp_img.name})\n\n")
        f.write(
            f"Ver también los CSV `models_benchmark_{dataset_name}.csv` "
            f"y `feature_importance_permutation_{dataset_name}.csv`.\n"
        )

    logger.info("[%s] Informe Markdown guardado en: %s", dataset_name, report_path)

    print(f"[{dataset_name}] Entrenamiento completado.")
    print(f"[{dataset_name}] Mejor modelo: {best_model_name}")
    print(f"[{dataset_name}] F1 Test: {results_df.loc[best_model_name, 'F1_Test']:.4f}")
    print(f"[{dataset_name}] ROC AUC: {roc_auc:.4f} | PR AUC: {pr_auc:.4f}")
    print(f"[{dataset_name}] Resultados en: {output_dir}")


# -------------------------------------------------------------------
# main
# -------------------------------------------------------------------


def main():
    start = datetime.now()
    logger.info("==== Round 4 - Inicio %s ====", start.isoformat())
    try:
        (X_full, y_full), (X_no_hist, y_no_hist) = load_datasets_full_and_no_history()

        # Dataset completo (con histórico) -> modelo para clientes con historial
        train_and_evaluate_dataset("full", X_full, y_full)

        # Dataset sin histórico -> modelo para clientes nuevos
        train_and_evaluate_dataset("no_history", X_no_hist, y_no_hist)
    except Exception as e:
        logger.exception("Error durante Round 4: %s", e)
        raise
    finally:
        end = datetime.now()
        logger.info("==== Round 4 - Fin %s (duración: %s) ====", end.isoformat(), end - start)


if __name__ == "__main__":
    main()


