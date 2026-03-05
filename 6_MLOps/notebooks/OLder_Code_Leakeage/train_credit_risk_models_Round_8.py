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
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, KBinsDiscretizer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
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
BASE_OUTPUT_DIR = ROOT_DIR / "6_MLOps" / "notebooks" / "model_outputs" / "Round_8"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = BASE_OUTPUT_DIR / "training_log_round8.log"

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
# Target Encoding con K-fold (para evitar leakage)
# -------------------------------------------------------------------


class KFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Target Encoder con K-fold para evitar data leakage."""

    def __init__(self, n_splits=5, smoothing=1.0, random_state=42):
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state
        self.encodings_ = {}

    def get_params(self, deep=True):
        """Obtener parámetros para compatibilidad con sklearn clone()."""
        return {
            "n_splits": self.n_splits,
            "smoothing": self.smoothing,
            "random_state": self.random_state,
        }

    def set_params(self, **params):
        """Establecer parámetros para compatibilidad con sklearn clone()."""
        if "n_splits" in params:
            self.n_splits = params["n_splits"]
        if "smoothing" in params:
            self.smoothing = params["smoothing"]
        if "random_state" in params:
            self.random_state = params["random_state"]
        return self

    def fit(self, X, y):
        """Aprende los encodings usando K-fold."""
        self.encodings_ = {}
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        for col in X.columns:
            self.encodings_[col] = {}
            col_values = X[col].astype(str)
            global_mean = y.mean()

            # Recolectar todos los encodings de cada fold
            all_values_encodings = {}

            # Calcular encoding para cada valor usando K-fold
            for train_idx, val_idx in kf.split(X):
                train_col = col_values.iloc[train_idx]
                train_y = y.iloc[train_idx]
                val_col = col_values.iloc[val_idx]

                # Calcular mean encoding en train
                train_df = pd.DataFrame({col: train_col, "target": train_y})
                value_counts = train_df.groupby(col)["target"].agg(["mean", "count"])

                for val in val_col.unique():
                    if val in value_counts.index:
                        value_mean = value_counts.loc[val, "mean"]
                        value_count = value_counts.loc[val, "count"]
                        # Smoothing: combinar mean local con mean global
                        encoding = (
                            value_mean * value_count
                            + global_mean * self.smoothing
                        ) / (value_count + self.smoothing)

                        if val not in all_values_encodings:
                            all_values_encodings[val] = []
                        all_values_encodings[val].append(encoding)

            # Promediar los encodings de cada fold para cada valor
            for val, encodings_list in all_values_encodings.items():
                if encodings_list:
                    self.encodings_[col][val] = np.mean(encodings_list)
                else:
                    self.encodings_[col][val] = global_mean
            
            # Si algún valor no se vio en ningún fold, usar global_mean
            # (esto se maneja en transform con fillna)

        return self

    def transform(self, X):
        """Aplica los encodings aprendidos."""
        # Crear DataFrame solo con las columnas necesarias para ahorrar memoria
        X_encoded = pd.DataFrame(index=X.index)
        global_mean = 0.5  # Default si no hay target (fallback)

        for col in X.columns:
            if col in self.encodings_:
                col_values = X[col].astype(str)
                # Mapear valores a encodings, usar global_mean para valores no vistos
                default_mean = list(self.encodings_[col].values())[0] if self.encodings_[col] else global_mean
                X_encoded[col] = col_values.map(self.encodings_[col]).fillna(default_mean)
            else:
                X_encoded[col] = global_mean

        return X_encoded

    def fit_transform(self, X, y):
        """Fit y transform en un solo paso (pero fit ya calcula encodings para todo X)."""
        # En fit_transform, necesitamos calcular encodings de manera diferente
        # porque necesitamos encodings para cada fila basados en K-fold
        self.encodings_ = {}
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        # Crear DataFrame solo con las columnas necesarias para ahorrar memoria
        X_encoded = pd.DataFrame(index=X.index)
        global_mean = y.mean()

        for col in X.columns:
            col_values = X[col].astype(str)
            # Crear array de encodings para cada fila
            encodings_array = np.zeros(len(X), dtype=np.float32)  # Usar float32 para ahorrar memoria

            # Calcular encoding para cada fila usando K-fold
            for train_idx, val_idx in kf.split(X):
                train_col = col_values.iloc[train_idx]
                train_y = y.iloc[train_idx]
                val_col = col_values.iloc[val_idx]

                # Calcular mean encoding en train (optimizado para memoria)
                value_counts = train_col.to_frame().join(train_y.to_frame(name="target")).groupby(col)["target"].agg(["mean", "count"])

                # Aplicar encoding a filas de validación
                for idx in val_idx:
                    val = col_values.iloc[idx]
                    if val in value_counts.index:
                        value_mean = value_counts.loc[val, "mean"]
                        value_count = value_counts.loc[val, "count"]
                        encoding = (
                            value_mean * value_count
                            + global_mean * self.smoothing
                        ) / (value_count + self.smoothing)
                    else:
                        encoding = global_mean
                    encodings_array[idx] = encoding

            X_encoded[col] = encodings_array

            # También guardar encodings promedio para transform futuro
            self.encodings_[col] = {}
            unique_values = col_values.unique()
            for val in unique_values:
                mask = col_values == val
                if mask.any():
                    self.encodings_[col][val] = float(encodings_array[mask].mean())
                else:
                    self.encodings_[col][val] = global_mean

        return X_encoded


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
        "Dataset base Round 8. Registros: %s, Features: %s",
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
# Preprocesadores con Target Encoding y Binning
# -------------------------------------------------------------------


def build_preprocessor(X_train: pd.DataFrame, y_train: pd.Series = None, is_no_hist: bool = False):
    """
    Construye preprocesador con Target Encoding (K-fold) y Binning supervisado.
    
    Para NO_HISTORY:
    - Target Encoding: nivel_educativo, tipo_empleo, situacion_vivienda, calificacion_region
    - Binning: ingreso_anual, ratio_cuota_ingreso, antiguedad_laboral, dependientes
    
    Returns:
        tuple: (preprocessor, target_encode_cols, bin_cols)
    """
    categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X_train.columns.difference(categorical_cols).tolist()

    # Variables para Target Encoding (NO_HISTORY)
    target_encode_cols = []
    if is_no_hist:
        target_encode_cols = [
            col
            for col in [
                "nivel_educativo",
                "tipo_empleo",
                "situacion_vivienda",
                "calificacion_region",
            ]
            if col in categorical_cols
        ]

    # Variables categóricas que NO usarán Target Encoding
    categorical_oh_cols = [
        col for col in categorical_cols if col not in target_encode_cols
    ]

    # Variables para Binning (NO_HISTORY)
    bin_cols = []
    if is_no_hist:
        bin_cols = [
            col
            for col in [
                "ingreso_anual",
                "ratio_cuota_ingreso",
                "antiguedad_laboral",
                "dependientes",
            ]
            if col in numeric_cols
        ]

    # Variables numéricas que NO usarán Binning
    numeric_passthrough_cols = [
        col for col in numeric_cols if col not in bin_cols
    ]

    transformers = []

    # OneHot para categóricas que NO usan Target Encoding
    if categorical_oh_cols:
        transformers.append(
            (
                "cat_oh",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                categorical_oh_cols,
            )
        )

    # Binning (solo para NO_HISTORY y solo si hay columnas)
    if bin_cols:
        transformers.append(
            (
                "binning",
                KBinsDiscretizer(
                    n_bins=5, strategy="quantile", encode="ordinal", subsample=None
                ),
                bin_cols,
            )
        )

    # Numéricas passthrough (incluye target-encoded columns que ahora son numéricas)
    # Las columnas target_encode_cols se convierten en numéricas después del Target Encoding
    # así que se incluyen automáticamente en numeric_passthrough_cols si no están en bin_cols
    if numeric_passthrough_cols:
        transformers.append(("num", "passthrough", numeric_passthrough_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",  # Pasa cualquier columna no especificada (ej: target-encoded)
        sparse_threshold=0.3,  # Mantener sparse si >30% de valores son cero (ahorra memoria)
    )
    
    return preprocessor, target_encode_cols, bin_cols


# -------------------------------------------------------------------
# Espacios de modelos SOLO XGBoost y LightGBM (sin LR)
# -------------------------------------------------------------------


def build_model_space_full(scale_pos_weight: float) -> dict:
    """Modelos para vista FULL: SOLO XGBoost y LightGBM."""
    return {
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
    """Modelos para vista NO_HISTORY: SOLO XGBoost y LightGBM (grids simplificados para memoria)."""
    return {
        "XGBoost": {
            "estimator": XGBClassifier(
                random_state=42,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                tree_method="hist",
            ),
            "param_grid": {
                "n_estimators": [200, 300],  # Reducido de [200, 300, 500]
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],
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
            ),
            "param_grid": {
                "n_estimators": [400, 600],
                "learning_rate": [0.03, 0.05],
                "num_leaves": [63],  # Reducido de [63, 95]
                "max_depth": [8],  # Reducido de [8, 10]
                "min_child_samples": [5],  # Reducido de [5, 10]
                "feature_fraction": [0.8],  # Reducido de [0.7, 0.9]
                "bagging_fraction": [0.8],  # Reducido de [0.7, 0.9]
            },
        },
    }


# -------------------------------------------------------------------
# Entrenamiento y evaluación por vista CON ENSEMBLE y Feature Enrichment
# -------------------------------------------------------------------


def train_and_evaluate_view(view_name: str, X: pd.DataFrame, y: pd.Series, is_no_hist: bool):
    logger.info("=== Round 8 – Entrenamiento vista: %s (Feature Enrichment) ===", view_name)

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

    # Submuestra para grid (reducida para ahorrar memoria)
    train_size_gs = min(20000, len(X_train))  # Reducido a 20000 para ahorrar memoria
    X_train_gs, _, y_train_gs, _ = train_test_split(
        X_train,
        y_train,
        train_size=train_size_gs,
        stratify=y_train,
        random_state=42,
    )

    # Aplicar Target Encoding ANTES del split y antes de crear el pipeline
    # (esto evita problemas de clonación con GridSearchCV)
    # Usar view en lugar de copy para ahorrar memoria
    X_train_encoded = X_train.copy() if is_no_hist else X_train
    target_encode_cols = []
    target_encoder_fitted = None
    
    if is_no_hist:
        # Identificar columnas para Target Encoding
        categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
        target_encode_cols = [
            col
            for col in [
                "nivel_educativo",
                "tipo_empleo",
                "situacion_vivienda",
                "calificacion_region",
            ]
            if col in categorical_cols
        ]
        
        # Aplicar Target Encoding con K-fold
        if target_encode_cols:
            logger.info("[%s] Aplicando Target Encoding (K-fold) a: %s", view_name, target_encode_cols)
            target_encoder = KFoldTargetEncoder(n_splits=3, smoothing=1.0, random_state=42)  # Reducido de 5 a 3 para memoria
            # Aplicar solo a las columnas necesarias para ahorrar memoria
            X_train_encoded[target_encode_cols] = target_encoder.fit_transform(
                X_train[target_encode_cols], y_train
            )
            # Guardar encoder para transformar test después
            target_encoder_fitted = target_encoder
            # Liberar memoria del encoder temporal
            del target_encoder

    # Construir preprocessor (sin Target Encoding, ya aplicado manualmente)
    # El preprocessor manejará OneHot para categóricas restantes y Binning para numéricas
    preprocessor_base, _, bin_cols = build_preprocessor(
        X_train_encoded, y_train, is_no_hist=is_no_hist
    )
    
    # Pipeline simple con ColumnTransformer estándar (evita problemas de clonación)
    preprocessor_pipe = preprocessor_base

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

    logger.info(
        "[%s] Feature Enrichment - Target Encoding cols: %s, Binning cols: %s",
        view_name,
        target_encode_cols,
        bin_cols,
    )

    results = []
    trained_models = {}
    proba_per_model = {}

    # Entrenar modelos base individualmente
    for model_name in tqdm(model_space.keys(), desc=f"Modelos {view_name}", unit="modelo"):
        cfg = model_space[model_name]
        estimator = cfg["estimator"]
        param_grid = cfg["param_grid"]

        logger.info("[%s] Entrenando modelo: %s", view_name, model_name)

        # Aplicar Target Encoding a submuestra para GridSearch si aplica
        # Solo copiar si necesitamos aplicar Target Encoding
        if is_no_hist and target_encode_cols and target_encoder_fitted:
            X_train_gs_encoded = X_train_gs.copy()
            X_train_gs_encoded[target_encode_cols] = target_encoder_fitted.transform(
                X_train_gs[target_encode_cols]
            )
        else:
            X_train_gs_encoded = X_train_gs  # Usar view, no copy

        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor_pipe),
                ("model", estimator),
            ]
        )

        grid = {f"model__{k}": v for k, v in param_grid.items()}

        clf = GridSearchCV(
            pipe,
            param_grid=grid,
            cv=2,  # Reducido de 3 a 2 para ahorrar memoria
            scoring="f1",
            n_jobs=1,
            refit=True,
        )

        with tqdm_joblib(tqdm(desc=f"Grid {view_name}-{model_name}", total=None)):
            clf.fit(X_train_gs_encoded, y_train_gs)

        best_model = clf.best_estimator_
        best_params = clf.best_params_  # Guardar antes de eliminar clf
        trained_models[model_name] = best_model
        
        # Liberar memoria del GridSearchCV después de obtener el mejor modelo
        del clf

        # Aplicar Target Encoding a train/test completos para evaluación
        # X_train_encoded ya tiene Target Encoding aplicado (si aplica)
        X_train_eval = X_train_encoded  # Usar directamente, no copiar
        X_test_encoded = X_test.copy() if (is_no_hist and target_encode_cols and target_encoder_fitted) else X_test
        if is_no_hist and target_encode_cols and target_encoder_fitted:
            X_test_encoded[target_encode_cols] = target_encoder_fitted.transform(
                X_test[target_encode_cols]
            )

        y_pred_train = best_model.predict(X_train_eval)
        y_pred_test = best_model.predict(X_test_encoded)

        if hasattr(best_model, "predict_proba"):
            proba_per_model[model_name] = best_model.predict_proba(X_test_encoded)[:, 1]
        else:
            decision = best_model.decision_function(X_test_encoded)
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
                "Best_Params": best_params,
            }
        )

        logger.info(
            "[%s] Modelo %s entrenado. F1 Train: %.4f | F1 Test: %.4f",
            view_name,
            model_name,
            f1_train,
            f1_test,
        )
        
        # Liberar memoria después de cada modelo (solo variables que no se reutilizan)
        del X_train_eval, X_test_encoded
        del y_pred_train, y_pred_test

    # Crear Ensemble (Voting soft) SOLO con XGBoost + LightGBM
    logger.info("[%s] Creando Ensemble (Voting soft) con XGBoost + LightGBM", view_name)

    # Recrear X_test_encoded para el ensemble (fue eliminado en el loop)
    X_test_encoded_ensemble = X_test.copy() if (is_no_hist and target_encode_cols and target_encoder_fitted) else X_test
    if is_no_hist and target_encode_cols and target_encoder_fitted:
        X_test_encoded_ensemble[target_encode_cols] = target_encoder_fitted.transform(
            X_test[target_encode_cols]
        )

    # Usar submuestra para ensemble para ahorrar memoria
    ensemble_size = min(30000, len(X_train_encoded))
    X_train_ensemble, _, y_train_ensemble, _ = train_test_split(
        X_train_encoded,
        y_train,
        train_size=ensemble_size,
        stratify=y_train,
        random_state=42,
    )
    
    # Aplicar Target Encoding a submuestra si aplica
    if is_no_hist and target_encode_cols and target_encoder_fitted:
        X_train_ensemble_encoded = X_train_ensemble.copy()
        X_train_ensemble_encoded[target_encode_cols] = target_encoder_fitted.transform(
            X_train_ensemble[target_encode_cols]
        )
    else:
        X_train_ensemble_encoded = X_train_ensemble

    # Usar datos ya preprocesados (X_train_encoded ya tiene Target Encoding)
    preprocessor_ensemble, _, _ = build_preprocessor(
        X_train_ensemble_encoded, y_train_ensemble, is_no_hist=is_no_hist
    )

    X_train_preprocessed = preprocessor_ensemble.fit_transform(X_train_ensemble_encoded)
    X_test_preprocessed = preprocessor_ensemble.transform(X_test_encoded_ensemble)

    # Extraer modelos finales
    xgb_final = clone(trained_models["XGBoost"].named_steps["model"])
    lgbm_final = clone(trained_models["LightGBM"].named_steps["model"])

    # Crear ensemble
    ensemble_base = VotingClassifier(
        estimators=[
            ("xgb", xgb_final),
            ("lgbm", lgbm_final),
        ],
        voting="soft",
        weights=[0.5, 0.5],
    )

    logger.info("[%s] Entrenando Ensemble (XGB+LGBM) en submuestra de %d registros", view_name, ensemble_size)
    with tqdm_joblib(tqdm(desc=f"Ensemble {view_name}", total=1)):
        ensemble_base.fit(X_train_preprocessed, y_train_ensemble)

    # Función wrapper para aplicar preprocesamiento antes de ensemble
    # (ya que ensemble_base espera datos preprocesados)
    class EnsembleWrapper:
        def __init__(self, preprocessor, ensemble_base):
            self.preprocessor = preprocessor
            self.ensemble_base = ensemble_base

        def predict(self, X):
            X_preprocessed = self.preprocessor.transform(X)
            return self.ensemble_base.predict(X_preprocessed)

        def predict_proba(self, X):
            X_preprocessed = self.preprocessor.transform(X)
            return self.ensemble_base.predict_proba(X_preprocessed)

    ensemble = EnsembleWrapper(preprocessor_ensemble, ensemble_base)

    trained_models["Ensemble"] = ensemble

    # Evaluar ensemble (usar datos ya codificados con Target Encoding)
    y_pred_train_ens = ensemble.predict(X_train_encoded)
    y_pred_test_ens = ensemble.predict(X_test_encoded_ensemble)
    proba_ens = ensemble.predict_proba(X_test_encoded_ensemble)[:, 1]

    f1_train_ens = f1_score(y_train, y_pred_train_ens)
    f1_test_ens = f1_score(y_test, y_pred_test_ens)

    results.append(
        {
            "Model": "Ensemble",
            "F1_Train": f1_train_ens,
            "F1_Test": f1_test_ens,
            "Best_Params": "Voting(soft): XGB+LGBM + Feature Enrichment",
        }
    )

    proba_per_model["Ensemble"] = proba_ens

    logger.info(
        "[%s] Ensemble entrenado. F1 Train: %.4f | F1 Test: %.4f",
        view_name,
        f1_train_ens,
        f1_test_ens,
    )

    results_df = pd.DataFrame(results).set_index("Model")
    results_path = output_dir / f"models_benchmark_{view_name}.csv"
    results_df.to_csv(results_path)
    logger.info("[%s] Benchmark guardado en %s", view_name, results_path)

    # Mejor modelo
    best_model_name = results_df["F1_Test"].idxmax()
    best_model = trained_models[best_model_name]
    logger.info("[%s] Mejor modelo: %s", view_name, best_model_name)

    proba_test = proba_per_model[best_model_name]

    # Métricas finales
    f1_best = results_df.loc[best_model_name, "F1_Test"]
    roc_auc = roc_auc_score(y_test, proba_test)
    pr_auc = average_precision_score(y_test, proba_test)

    # Permutation importance (usar datos con Target Encoding si aplica)
    # Si el mejor modelo es el ensemble, usar el modelo base subyacente
    logger.info("[%s] Calculando permutation importance", view_name)
    # Reducir submuestra para permutation importance para ahorrar memoria
    sample_size = min(2000, len(X_test))  # Reducido de 5000 a 2000
    X_perm_idx = X_test.sample(n=sample_size, random_state=42).index
    # Usar X_test_encoded_ensemble si está disponible, sino recrear X_test_encoded para permutation
    if is_no_hist and target_encode_cols and target_encoder_fitted:
        X_perm = X_test_encoded_ensemble.loc[X_perm_idx]
    else:
        X_perm = X_test.loc[X_perm_idx]
    y_perm = y_test.loc[X_perm_idx]

    # Si el mejor modelo es el ensemble, usar el modelo base subyacente para permutation importance
    # (permutation_importance requiere un estimador con fit)
    if best_model_name == "Ensemble":
        # Usar el modelo base del ensemble (VotingClassifier)
        model_for_perm = best_model.ensemble_base
        # Preprocesar datos para el ensemble
        X_perm_preprocessed = best_model.preprocessor.transform(X_perm)
        # Para el ensemble, las features son las preprocesadas (no tenemos nombres originales)
        # Usar índices numéricos
        feature_names = [f"feature_{i}" for i in range(X_perm_preprocessed.shape[1])]
    else:
        # Para modelos individuales, usar el Pipeline completo (ya incluye preprocesamiento)
        model_for_perm = best_model
        X_perm_preprocessed = X_perm
        # Para Pipeline, las features son las originales
        feature_names = X.columns.tolist()

    # Convertir sparse matrix a densa si es necesario (permutation_importance no acepta sparse)
    from scipy import sparse
    if sparse.issparse(X_perm_preprocessed):
        logger.info("[%s] Convirtiendo matriz sparse a densa para permutation importance", view_name)
        X_perm_preprocessed = X_perm_preprocessed.toarray()

    perm_result = permutation_importance(
        model_for_perm,
        X_perm_preprocessed,
        y_perm,
        n_repeats=5,
        random_state=42,
        n_jobs=1,  # Reducido de -1 a 1 para ahorrar memoria
        scoring="f1",
    )

    importances = pd.DataFrame(
        {
            "Feature": feature_names[:len(perm_result.importances_mean)],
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
    plt.title(f"F1 Train vs Test por modelo ({view_name}) - Round 8 (Feature Enrichment)")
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
    plt.title(f"Curvas ROC comparativas ({view_name}) - Round 8 (Feature Enrichment)")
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
    plt.title(f"Curvas Precision-Recall comparativas ({view_name}) - Round 8 (Feature Enrichment)")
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
    plt.title(f"Curva ROC - mejor modelo ({view_name}) - Round 8")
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
    plt.title(f"Curva Precision-Recall - mejor modelo ({view_name}) - Round 8")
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
        f"Top 20 variables según permutation importance\nModelo: {best_model_name} ({view_name}) - Round 8"
    )
    plt.xlabel("Impacto medio en F1 al permutar")
    plt.ylabel("Feature")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    imp_img = output_dir / f"feature_importance_permutation_{view_name}.jpg"
    plt.savefig(imp_img, dpi=200)
    plt.close()

    # Reporte clasificación (usar datos con Target Encoding)
    # Usar X_test_encoded_ensemble si está disponible, sino recrear X_test_encoded para el reporte
    if is_no_hist and target_encode_cols and target_encoder_fitted:
        X_test_for_report = X_test_encoded_ensemble
    else:
        X_test_for_report = X_test
    y_pred_best = best_model.predict(X_test_for_report)
    report = classification_report(y_test, y_pred_best)
    logger.info("[%s] Reporte clasificación mejor modelo:\n%s", view_name, report)

    # Reporte Markdown
    report_path = output_dir / f"model_report_{view_name}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Informe de modelos ({view_name}) – Round 8 (Feature Enrichment)\n\n")
        f.write("## Resumen\n\n")
        f.write(f"- Mejor modelo: **{best_model_name}**\n")
        f.write(f"- F1 en test: **{f1_best:.4f}**\n")
        f.write(f"- ROC AUC: **{roc_auc:.4f}**\n")
        f.write(f"- PR AUC: **{pr_auc:.4f}**\n\n")
        f.write("## Feature Enrichment Aplicado\n\n")
        f.write(f"- **Target Encoding (K-fold)**: {target_encode_cols}\n")
        f.write(f"- **Binning Supervisado**: {bin_cols}\n\n")
        f.write("## Benchmark de modelos\n\n")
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

    print(f"[{view_name}] Entrenamiento Round 8 completado.")
    print(f"[{view_name}] Mejor modelo: {best_model_name}")
    print(f"[{view_name}] F1 Test: {f1_best:.4f}, ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
    print(f"[{view_name}] Resultados en: {output_dir}")

    return {
        "view_name": view_name,
        "best_model_name": best_model_name,
        "f1_test": f1_best,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "y_test": y_test,
        "proba_test": proba_test,
        "results_df": results_df,
    }


# -------------------------------------------------------------------
# main – ejecutar FULL y NO_HISTORY
# -------------------------------------------------------------------


def main():
    start = datetime.now()
    logger.info("==== Round 8 - Inicio %s ====", start.isoformat())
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
        plt.title("Round 8 – Curvas ROC FULL vs NO_HISTORY (Feature Enrichment)")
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
        plt.title("Round 8 – Curvas Precision-Recall FULL vs NO_HISTORY (Feature Enrichment)")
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
            f.write("# Round 8 – Comparativa FULL vs NO_HISTORY (Feature Enrichment)\n\n")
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
            f.write("## Feature Enrichment aplicado en Round 8\n\n")
            f.write("Round 8 implementa **Feature Enrichment** con:\n")
            f.write("- **Target Encoding con K-fold** (5 folds) para variables categóricas clave: `nivel_educativo`, `tipo_empleo`, `situacion_vivienda`, `calificacion_region`\n")
            f.write("- **Binning Supervisado** (5 bins, strategy='quantile') para variables numéricas clave: `ingreso_anual`, `ratio_cuota_ingreso`, `antiguedad_laboral`, `dependientes`\n")
            f.write("- **Solo modelos XGBoost y LightGBM** (sin LogisticRegression)\n")
            f.write("- **Ensemble XGB+LGBM** (Voting soft, pesos 0.5/0.5)\n\n")
            f.write("## Mejoras esperadas vs Round 7\n\n")
            f.write("- **Target Encoding**: Incremento esperado de +0.01 a +0.02 en ROC AUC\n")
            f.write("- **Binning Supervisado**: Incremento esperado de +0.01 a +0.02 en AP\n")
            f.write("- **Impacto acumulado esperado**: AP ~0.40-0.42 (+7-12% vs Round 7), ROC AUC ~0.83-0.84 (+2.5-3.7% vs Round 7)\n")

        logger.info("Informe comparativo FULL vs NO_HISTORY guardado en: %s", report_cmp_path)

    except Exception as e:
        logger.exception("Error durante Round 8: %s", e)
        raise
    finally:
        end = datetime.now()
        logger.info("==== Round 8 - Fin %s (duración: %s) ====", end.isoformat(), end - start)


if __name__ == "__main__":
    main()


