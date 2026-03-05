import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.model_selection import train_test_split, GridSearchCV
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.base import clone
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
BASE_OUTPUT_DIR = ROOT_DIR / "6_MLOps" / "notebooks" / "model_outputs" / "Round_7"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = BASE_OUTPUT_DIR / "training_log_round7.log"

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
        "Dataset base Round 7. Registros: %s, Features: %s",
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

    # Feature engineering avanzado SOLO para NO_HISTORY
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
# Espacios de modelos para FULL y NO_HISTORY
# -------------------------------------------------------------------


def build_model_space_full(scale_pos_weight: float) -> dict:
    """Modelos para vista FULL (igual que Round 5)."""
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


def build_model_space_no_hist(scale_pos_weight: float) -> dict:
    """Modelos para vista NO_HISTORY con grids enriquecidos."""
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
                "n_estimators": [200, 300, 500],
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
                "n_estimators": [400, 600],
                "learning_rate": [0.03, 0.05],
                "num_leaves": [63, 95],
                "max_depth": [8, 10],
                "min_child_samples": [5, 10],
                "feature_fraction": [0.7, 0.9],
                "bagging_fraction": [0.7, 0.9],
            },
        },
    }


# -------------------------------------------------------------------
# Entrenamiento y evaluación por vista CON ENSEMBLE (sin LR)
# -------------------------------------------------------------------


def train_and_evaluate_view(view_name: str, X: pd.DataFrame, y: pd.Series, is_no_hist: bool):
    logger.info("=== Round 7 – Entrenamiento vista: %s (con Ensemble XGB+LGBM) ===", view_name)

    output_dir = BASE_OUTPUT_DIR / view_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Submuestra para grid
    train_size_gs = min(50000, len(X_train))
    X_train_gs, _, y_train_gs, _ = train_test_split(
        X_train,
        y_train,
        train_size=train_size_gs,
        stratify=y_train,
        random_state=42,
    )

    # Preprocesador (One-Hot + numéricas)
    preprocessor = build_preprocessor(X_train)

    # scale_pos_weight
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)
    logger.info("[%s] scale_pos_weight: %.2f", view_name, scale_pos_weight)

    model_space = (
        build_model_space_no_hist(scale_pos_weight)
        if is_no_hist
        else build_model_space_full(scale_pos_weight)
    )

    results = []
    trained_models = {}
    proba_per_model = {}

    # Entrenar modelos base individualmente
    for model_name in tqdm(model_space.keys(), desc=f"Modelos base {view_name}", unit="modelo"):
        cfg = model_space[model_name]
        estimator = cfg["estimator"]
        param_grid = cfg["param_grid"]

        logger.info("[%s] Entrenando modelo base: %s", view_name, model_name)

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

        with tqdm_joblib(tqdm(desc=f"Grid {view_name}-{model_name}", total=None)):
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
            "[%s] Modelo base %s entrenado. F1 Train: %.4f | F1 Test: %.4f",
            view_name,
            model_name,
            f1_train,
            f1_test,
        )

    # Crear Ensemble (Voting soft) SOLO con XGBoost + LightGBM (SIN LogisticRegression)
    logger.info("[%s] Creando Ensemble (Voting soft) con XGBoost + LightGBM (sin LR)", view_name)
    
    # Crear un preprocessor ajustado con train completo para el ensemble
    # (los modelos individuales usaron submuestra, pero el ensemble usará train completo)
    logger.info("[%s] Creando preprocessor para Ensemble (ajustado con train completo)", view_name)
    preprocessor_ensemble = build_preprocessor(X_train)
    X_train_preprocessed = preprocessor_ensemble.fit_transform(X_train)
    X_test_preprocessed = preprocessor_ensemble.transform(X_test)
    
    # Extraer los modelos finales de los pipelines y clonarlos para el ensemble
    # (necesitamos clonar porque VotingClassifier puede re-entrenar)
    xgb_final = clone(trained_models["XGBoost"].named_steps["model"])
    lgbm_final = clone(trained_models["LightGBM"].named_steps["model"])

    # Crear ensemble usando SOLO XGB y LGBM (sin LR)
    ensemble_base = VotingClassifier(
        estimators=[
            ("xgb", xgb_final),
            ("lgbm", lgbm_final),
        ],
        voting="soft",  # Usa predict_proba
        weights=[0.5, 0.5],  # Pesos iguales entre XGB y LGBM
    )

    # Entrenar ensemble en datos preprocesados (re-entrenará los modelos base)
    logger.info("[%s] Entrenando Ensemble (XGB+LGBM) en train completo (preprocesado)", view_name)
    with tqdm_joblib(tqdm(desc=f"Ensemble {view_name}", total=1)):
        ensemble_base.fit(X_train_preprocessed, y_train)
    
    # Crear pipeline completo para el ensemble (preprocessor + ensemble)
    ensemble = Pipeline(
        steps=[
            ("preprocess", preprocessor_ensemble),
            ("ensemble", ensemble_base),
        ]
    )

    trained_models["Ensemble"] = ensemble

    # Evaluar ensemble (el pipeline completo puede predecir directamente)
    y_pred_train_ens = ensemble.predict(X_train)
    y_pred_test_ens = ensemble.predict(X_test)
    proba_ens = ensemble.predict_proba(X_test)[:, 1]

    f1_train_ens = f1_score(y_train, y_pred_train_ens)
    f1_test_ens = f1_score(y_test, y_pred_test_ens)

    results.append(
        {
            "Model": "Ensemble",
            "F1_Train": f1_train_ens,
            "F1_Test": f1_test_ens,
            "Best_Params": "Voting(soft): XGB+LGBM (pesos 0.5/0.5)",
        }
    )

    proba_per_model["Ensemble"] = proba_ens

    logger.info(
        "[%s] Ensemble (XGB+LGBM) entrenado. F1 Train: %.4f | F1 Test: %.4f",
        view_name,
        f1_train_ens,
        f1_test_ens,
    )

    results_df = pd.DataFrame(results).set_index("Model")
    results_path = output_dir / f"models_benchmark_{view_name}.csv"
    results_df.to_csv(results_path)
    logger.info("[%s] Benchmark guardado en %s", view_name, results_path)

    # Mejor modelo (incluyendo ensemble)
    best_model_name = results_df["F1_Test"].idxmax()
    best_model = trained_models[best_model_name]
    logger.info("[%s] Mejor modelo: %s", view_name, best_model_name)

    proba_test = proba_per_model[best_model_name]

    # Métricas finales
    f1_best = results_df.loc[best_model_name, "F1_Test"]
    roc_auc = roc_auc_score(y_test, proba_test)
    pr_auc = average_precision_score(y_test, proba_test)

    # Permutation importance (del mejor modelo, que podría ser el ensemble)
    logger.info("[%s] Calculando permutation importance", view_name)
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

    imp_path = output_dir / f"feature_importance_permutation_{view_name}.csv"
    importances.to_csv(imp_path, index=False)

    # Gráficas y reportes
    # F1 Train vs Test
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
    plt.title(f"F1 Train vs Test por modelo ({view_name}) - Round 7 (Ensemble XGB+LGBM)")
    plt.xlabel("F1 Train")
    plt.ylabel("F1 Test")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.axis([min_val, max_val, min_val, max_val])
    bench_img = output_dir / f"benchmark_f1_train_test_{view_name}.jpg"
    plt.savefig(bench_img, dpi=200)
    plt.close()

    # ROC/PR comparativas y del mejor modelo
    # ROC comparativa
    plt.figure(figsize=(7, 6))
    for name, proba in proba_per_model.items():
        fpr_m, tpr_m, _ = roc_curve(y_test, proba)
        auc_m = roc_auc_score(y_test, proba)
        linestyle = "-" if name == "Ensemble" else "-"
        linewidth = 3 if name == "Ensemble" else 2
        plt.plot(fpr_m, tpr_m, label=f"{name} (AUC={auc_m:.3f})", linestyle=linestyle, linewidth=linewidth)
    plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    plt.title(f"Curvas ROC comparativas ({view_name}) - Round 7 (Ensemble XGB+LGBM)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_all_img = output_dir / f"roc_curve_all_models_{view_name}.jpg"
    plt.savefig(roc_all_img, dpi=200)
    plt.close()

    # PR comparativa
    plt.figure(figsize=(7, 6))
    for name, proba in proba_per_model.items():
        precision_m, recall_m, _ = precision_recall_curve(y_test, proba)
        ap_m = average_precision_score(y_test, proba)
        linestyle = "-" if name == "Ensemble" else "-"
        linewidth = 3 if name == "Ensemble" else 2
        plt.plot(recall_m, precision_m, label=f"{name} (AP={ap_m:.3f})", linestyle=linestyle, linewidth=linewidth)
    baseline = y_test.mean()
    plt.hlines(
        baseline,
        0,
        1,
        colors="k",
        linestyles="--",
        label=f"Baseline (pos={baseline:.2f})",
    )
    plt.title(f"Curvas Precision-Recall comparativas ({view_name}) - Round 7 (Ensemble XGB+LGBM)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_all_img = output_dir / f"pr_curve_all_models_{view_name}.jpg"
    plt.savefig(pr_all_img, dpi=200)
    plt.close()

    # PR y ROC solo del mejor modelo
    fpr_best, tpr_best, _ = roc_curve(y_test, proba_test)
    prec_best, rec_best, _ = precision_recall_curve(y_test, proba_test)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr_best, tpr_best, label=f"{best_model_name} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
    plt.title(f"Curva ROC - mejor modelo ({view_name}) - Round 7")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_best_img = output_dir / f"roc_curve_best_model_{view_name}.jpg"
    plt.savefig(roc_best_img, dpi=200)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(rec_best, prec_best, label=f"{best_model_name} (AP={pr_auc:.3f})")
    baseline = y_test.mean()
    plt.hlines(
        baseline,
        0,
        1,
        colors="k",
        linestyles="--",
        label=f"Baseline (pos={baseline:.2f})",
    )
    plt.title(f"Curva Precision-Recall - mejor modelo ({view_name}) - Round 7")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_best_img = output_dir / f"pr_curve_best_model_{view_name}.jpg"
    plt.savefig(pr_best_img, dpi=200)
    plt.close()

    # Top 20 features
    top_imp = importances.head(20)
    plt.figure(figsize=(8, 6))
    sns.barplot(data=top_imp, x="Importance", y="Feature", palette="crest")
    plt.title(
        f"Top 20 variables según permutation importance\nModelo: {best_model_name} ({view_name}) - Round 7"
    )
    plt.xlabel("Impacto medio en F1 al permutar")
    plt.ylabel("Feature")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    imp_img = output_dir / f"feature_importance_permutation_{view_name}.jpg"
    plt.savefig(imp_img, dpi=200)
    plt.close()

    # Reporte clasificación
    y_pred_best = best_model.predict(X_test)
    report = classification_report(y_test, y_pred_best)
    logger.info("[%s] Reporte clasificación mejor modelo:\n%s", view_name, report)

    # Reporte Markdown de vista
    report_path = output_dir / f"model_report_{view_name}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Informe de modelos ({view_name}) – Round 7 (Ensemble XGB+LGBM, sin LR)\n\n")
        f.write("## Resumen\n\n")
        f.write(f"- Mejor modelo: **{best_model_name}**\n")
        f.write(f"- F1 en test: **{f1_best:.4f}**\n")
        f.write(f"- ROC AUC: **{roc_auc:.4f}**\n")
        f.write(f"- PR AUC: **{pr_auc:.4f}**\n\n")
        f.write("## Benchmark de modelos (incluyendo Ensemble XGB+LGBM)\n\n")
        try:
            f.write(results_df.to_markdown() + "\n\n")
        except Exception:
            f.write(results_df.to_string() + "\n\n")
        f.write("## Gráficas generadas\n\n")
        f.write(f"- `benchmark_f1_train_test_{view_name}.jpg`\n")
        f.write(f"- `roc_curve_best_model_{view_name}.jpg`\n")
        f.write(f"- `pr_curve_best_model_{view_name}.jpg`\n")
        f.write(f"- `roc_curve_all_models_{view_name}.jpg` (incluye Ensemble XGB+LGBM)\n")
        f.write(f"- `pr_curve_all_models_{view_name}.jpg` (incluye Ensemble XGB+LGBM)\n")
        f.write(f"- `feature_importance_permutation_{view_name}.jpg`\n\n")
        f.write("## Reporte clasificación (test)\n\n")
        f.write("```\n")
        f.write(report)
        f.write("\n```\n")

    print(f"[{view_name}] Entrenamiento Round 7 completado.")
    print(f"[{view_name}] Mejor modelo: {best_model_name}")
    print(f"[{view_name}] F1 Test: {f1_best:.4f}, ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
    print(f"[{view_name}] Resultados en: {output_dir}")

    # Devolver resultados clave para comparativa global
    return {
        "view_name": view_name,
        "best_model_name": best_model_name,
        "f1_test": f1_best,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "y_test": y_test,
        "proba_test": proba_test,
        "results_df": results_df,  # Para comparación con Round 5 y 6
    }


# -------------------------------------------------------------------
# main – ejecutar FULL y NO_HISTORY y compararlos
# -------------------------------------------------------------------


def main():
    start = datetime.now()
    logger.info("==== Round 7 - Inicio %s ====", start.isoformat())
    try:
        (X_full, y_full), (X_no_hist, y_no_hist) = load_datasets_full_and_no_history()

        res_full = train_and_evaluate_view("full", X_full, y_full, is_no_hist=False)
        res_no = train_and_evaluate_view("no_history", X_no_hist, y_no_hist, is_no_hist=True)

        # Comparativa FULL vs NO_HISTORY (ROC y PR)
        # ROC comparativa
        plt.figure(figsize=(7, 6))
        fpr_full, tpr_full, _ = roc_curve(res_full["y_test"], res_full["proba_test"])
        fpr_no, tpr_no, _ = roc_curve(res_no["y_test"], res_no["proba_test"])
        plt.plot(fpr_full, tpr_full, label=f"FULL (AUC={res_full['roc_auc']:.3f})")
        plt.plot(fpr_no, tpr_no, label=f"NO_HISTORY (AUC={res_no['roc_auc']:.3f})")
        plt.plot([0, 1], [0, 1], "k--", label="Aleatorio")
        plt.title("Round 7 – Curvas ROC FULL vs NO_HISTORY (Ensemble XGB+LGBM)")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        roc_cmp_path = BASE_OUTPUT_DIR / "roc_curve_full_vs_no_history.jpg"
        plt.savefig(roc_cmp_path, dpi=200)
        plt.close()

        # PR comparativa
        plt.figure(figsize=(7, 6))
        prec_full, rec_full, _ = precision_recall_curve(
            res_full["y_test"], res_full["proba_test"]
        )
        prec_no, rec_no, _ = precision_recall_curve(res_no["y_test"], res_no["proba_test"])
        plt.plot(rec_full, prec_full, label=f"FULL (AP={res_full['pr_auc']:.3f})")
        plt.plot(rec_no, prec_no, label=f"NO_HISTORY (AP={res_no['pr_auc']:.3f})")
        baseline = res_full["y_test"].mean()
        plt.hlines(
            baseline,
            0,
            1,
            colors="k",
            linestyles="--",
            label=f"Baseline (pos={baseline:.2f})",
        )
        plt.title("Round 7 – Curvas Precision-Recall FULL vs NO_HISTORY (Ensemble XGB+LGBM)")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        pr_cmp_path = BASE_OUTPUT_DIR / "pr_curve_full_vs_no_history.jpg"
        plt.savefig(pr_cmp_path, dpi=200)
        plt.close()

        # Informe comparativo
        report_cmp_path = BASE_OUTPUT_DIR / "model_report_full_vs_no_history.md"
        with open(report_cmp_path, "w", encoding="utf-8") as f:
            f.write("# Round 7 – Comparativa FULL vs NO_HISTORY (Ensemble XGB+LGBM, sin LR)\n\n")
            f.write("## Resumen de métricas\n\n")
            f.write("- **FULL** (clientes con historial):\n")
            f.write(
                f"  - Mejor modelo: **{res_full['best_model_name']}** | "
                f"F1 Test: **{res_full['f1_test']:.4f}**, "
                f"ROC AUC: **{res_full['roc_auc']:.4f}**, "
                f"PR AUC: **{res_full['pr_auc']:.4f}**\n"
            )
            f.write("- **NO_HISTORY** (clientes nuevos):\n")
            f.write(
                f"  - Mejor modelo: **{res_no['best_model_name']}** | "
                f"F1 Test: **{res_no['f1_test']:.4f}**, "
                f"ROC AUC: **{res_no['roc_auc']:.4f}**, "
                f"PR AUC: **{res_no['pr_auc']:.4f}**\n\n"
            )
            f.write("## Benchmark por vista\n\n")
            f.write("### FULL\n\n")
            try:
                f.write(res_full["results_df"].to_markdown() + "\n\n")
            except Exception:
                f.write(res_full["results_df"].to_string() + "\n\n")
            f.write("### NO_HISTORY\n\n")
            try:
                f.write(res_no["results_df"].to_markdown() + "\n\n")
            except Exception:
                f.write(res_no["results_df"].to_string() + "\n\n")
            f.write("## Gráficas comparativas\n\n")
            f.write("### ROC FULL vs NO_HISTORY\n\n")
            f.write("![ROC FULL vs NO_HISTORY](roc_curve_full_vs_no_history.jpg)\n\n")
            f.write("### Precision-Recall FULL vs NO_HISTORY\n\n")
            f.write("![PR FULL vs NO_HISTORY](pr_curve_full_vs_no_history.jpg)\n\n")
            f.write("## Mejoras vs Round 6\n\n")
            f.write("Round 7 implementa **Ensemble (Voting soft)** solo con XGBoost + LightGBM, **excluyendo LogisticRegression**.\n")
            f.write("- **Motivación**: En Round 6, el Ensemble con LR+XGB+LGBM no mejoró porque LR tiene performance muy baja (F1=0.1349) y arrastraba el ensemble hacia abajo.\n")
            f.write("- **Estrategia**: Ensemble solo con XGB+LGBM (pesos iguales 0.5/0.5), ambos modelos tienen performance similar (F1 ~0.44-0.48).\n")
            f.write("- **Impacto esperado**: Mejora de +2-3% en F1 Test sobre LightGBM individual (~0.46-0.49).\n")

        logger.info("Informe comparativo FULL vs NO_HISTORY guardado en: %s", report_cmp_path)

    except Exception as e:
        logger.exception("Error durante Round 7: %s", e)
        raise
    finally:
        end = datetime.now()
        logger.info("==== Round 7 - Fin %s (duración: %s) ====", end.isoformat(), end - start)


if __name__ == "__main__":
    main()


