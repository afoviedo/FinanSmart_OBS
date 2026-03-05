import argparse
import json
import math
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from difflib import SequenceMatcher


DOC_TYPES = [
    "IDENTIFICACION",
    "COMPROBANTE_DOMICILIO",
    "COMPROBANTE_INGRESOS",
    "ESTADO_CUENTA",
]


DOC_CONFIDENCE_MEAN = {
    "IDENTIFICACION": 0.95,
    "COMPROBANTE_DOMICILIO": 0.92,
    "COMPROBANTE_INGRESOS": 0.90,
    "ESTADO_CUENTA": 0.88,
}


DEFAULT_DOCS_PER_CLIENT = {doc_type: 1 for doc_type in DOC_TYPES}


@dataclass
class Config:
    seed: int
    clients_path: Path
    apps_path: Optional[Path]
    output_path: Path
    docs_per_client: Dict[str, int]
    duplicate_rate: float
    stale_days_warn: int


def parse_args() -> Config:
    script_dir = Path(__file__).resolve().parent
    default_clients_path = (script_dir / "../Synthetic_data/clients.csv").resolve()
    default_output_path = (script_dir / "../Synthetic_data/documents.csv").resolve()

    parser = argparse.ArgumentParser(
        description="Generate synthetic document and OCR dataset for FinanSmart S.A."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--clients",
        type=str,
        default=str(default_clients_path),
        help="Path to clients.csv (required)",
    )
    parser.add_argument(
        "--apps",
        type=str,
        default=None,
        help="Optional path to current_applications.csv",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(default_output_path),
        help="Output path for generated documents CSV",
    )
    parser.add_argument(
        "--docs_per_client",
        type=str,
        default=None,
        help=(
            "Cardinality per document type as JSON or comma-separated pairs "
            'e.g. \'{"ID":2,"BANK_STATEMENT":3}\' or "ID=2,BANK_STATEMENT=3"'
        ),
    )
    parser.add_argument(
        "--dup_rate",
        type=float,
        default=0.01,
        help="Probability of duplicate file_hash per client",
    )
    parser.add_argument(
        "--stale_days_warn",
        type=int,
        default=180,
        help='Threshold in days to add "stale_doc" flag',
    )

    args = parser.parse_args()

    docs_per_client = parse_docs_per_client(args.docs_per_client)

    config = Config(
        seed=args.seed,
        clients_path=Path(args.clients).expanduser().resolve(),
        apps_path=Path(args.apps).expanduser().resolve() if args.apps else None,
        output_path=Path(args.out).expanduser().resolve(),
        docs_per_client=docs_per_client,
        duplicate_rate=max(0.0, min(1.0, args.dup_rate)),
        stale_days_warn=max(1, args.stale_days_warn),
    )
    return config


def parse_docs_per_client(value: Optional[str]) -> Dict[str, int]:
    if not value:
        return DEFAULT_DOCS_PER_CLIENT.copy()

    try:
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("docs_per_client JSON must be an object.")
        normalized = {k.strip().upper(): int(v) for k, v in parsed.items()}
    except json.JSONDecodeError as exc:
        normalized = {}
        for part in value.split(","):
            if not part.strip():
                continue
            if "=" not in part:
                raise ValueError(
                    f'Invalid docs_per_client segment "{part}". Use KEY=VALUE format.'
                ) from exc
            key, val = part.split("=", 1)
            normalized[key.strip().upper()] = int(val.strip())

    for doc_type in DOC_TYPES:
        normalized.setdefault(doc_type, 1)
    # remove unknown doc types but warn silently by ignoring
    normalized = {k: max(0, int(v)) for k, v in normalized.items() if k in DOC_TYPES}
    return normalized


def load_clients(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"clients.csv not found at {path}")
    df = pd.read_csv(path)
    required_cols = [
        "id_cliente",
        "nombre_completo",
        "id_nacional",
        "codigo_pais",
        "ingreso_anual",
        "ingreso_verificado",
        "indice_estabilidad_ingreso",
        "edad",
        "tipo_empleo",
        "nivel_educativo",
        "calificacion_region",
        "dependientes",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in clients.csv: {missing}")
    df["id_cliente"] = df["id_cliente"].astype(str)
    return df


def load_applications(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"current_applications.csv not found at {path}")
    df = pd.read_csv(path)
    required_cols = {"id_solicitud", "id_cliente", "fecha_solicitud"}
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in current_applications.csv: {missing}")
    df["id_cliente"] = df["id_cliente"].astype(str)
    df["fecha_solicitud"] = pd.to_datetime(df["fecha_solicitud"], errors="coerce")
    df = df.dropna(subset=["fecha_solicitud"])
    return df


def normalize_string(value: str) -> str:
    normalized = (
        unicodedata.normalize("NFKD", value)
        .encode("ASCII", "ignore")
        .decode("ASCII", errors="ignore")
    )
    return normalized


def introduce_name_noise(name: str, rng: np.random.Generator) -> str:
    base = normalize_string(name)
    tokens = base.split()
    if not tokens:
        return base

    # Randomly drop a trailing token with small probability
    if len(tokens) > 1 and rng.random() < 0.1:
        tokens = tokens[:-1]
    name_str = " ".join(tokens)
    if not name_str:
        name_str = base

    name_chars = list(name_str)

    num_mutations = 1 if rng.random() < 0.6 else 0
    if rng.random() < 0.25:
        num_mutations += 1
    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ")

    for _ in range(num_mutations):
        if not name_chars:
            break
        pos = rng.integers(0, len(name_chars))
        if rng.random() < 0.5:
            # substitution
            name_chars[pos] = rng.choice(alphabet)
        else:
            # deletion (avoid removing spaces)
            if name_chars[pos] != " ":
                name_chars.pop(pos)

    noisy = "".join(name_chars).strip()
    return noisy if noisy else base


def introduce_id_noise(id_number: str, rng: np.random.Generator) -> str:
    digits = list(id_number)
    if not digits:
        return id_number

    num_changes = 1 if rng.random() < 0.15 else 0
    if rng.random() < 0.05:
        num_changes += 1

    for _ in range(num_changes):
        if not digits:
            break
        pos = rng.integers(0, len(digits))
        if digits[pos].isdigit():
            digits[pos] = str(rng.integers(0, 10))
        else:
            digits[pos] = rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))
    return "".join(digits)


def sequence_match_ratio(a: str, b: str) -> float:
    a_clean = (a or "").strip()
    b_clean = (b or "").strip()
    if not a_clean and not b_clean:
        return 1.0
    return float(SequenceMatcher(None, a_clean, b_clean).ratio())


def id_number_matches(reference: str, observed: str) -> int:
    ref = "".join(ch for ch in reference if ch.isalnum())
    obs = "".join(ch for ch in observed if ch.isalnum())
    if not ref or not obs:
        return 0

    max_len = max(len(ref), len(obs))
    mismatches = sum(
        1 for x, y in zip(ref, obs) if x != y
    ) + abs(len(ref) - len(obs))
    mismatch_ratio = mismatches / max_len if max_len else 0.0
    return int(mismatches <= 2 or mismatch_ratio <= 0.1)


def generate_income_amount(
    verified_income: float,
    doc_type: str,
    rng: np.random.Generator,
) -> Optional[float]:
    if doc_type not in {"COMPROBANTE_INGRESOS", "ESTADO_CUENTA"}:
        return None
    monthly_income = max(verified_income / 12.0, 0.0)
    noise_pct = rng.uniform(0.1, 0.25)
    perturbation = 1 + rng.normal(0.0, noise_pct / 3)
    amount = monthly_income * (1 + rng.uniform(-noise_pct, noise_pct)) * perturbation
    return float(max(amount, 0.0))


def compute_income_match(verified_income: float, extracted_amount: Optional[float]) -> float:
    if extracted_amount is None or verified_income is None or verified_income <= 0:
        return 0.0 if extracted_amount not in (None, np.nan) else 1.0
    monthly_income = verified_income / 12.0
    if monthly_income <= 0:
        return 0.0
    diff = abs(extracted_amount - monthly_income)
    rel_error = diff / max(monthly_income, 1.0)
    return max(0.0, 1.0 - rel_error)


def sample_confidence(doc_type: str, rng: np.random.Generator) -> float:
    mean = DOC_CONFIDENCE_MEAN.get(doc_type, 0.9)
    score = rng.normal(loc=mean, scale=0.03)
    return float(np.clip(score, 0.6, 0.99))


def choose_doc_country(client_country: str, rng: np.random.Generator, countries: List[str]) -> str:
    if rng.random() < 0.08 and len(countries) > 1:
        alternatives = [c for c in countries if c != client_country]
        if alternatives:
            return rng.choice(alternatives)
    return client_country


def pick_received_date(
    base_date: datetime,
    rng: np.random.Generator,
) -> datetime:
    offset_days = int(rng.integers(-3, 16))
    return base_date + timedelta(days=offset_days)


def pick_issue_date(received: datetime, rng: np.random.Generator, doc_type: str) -> datetime:
    max_days = 365 if doc_type != "ESTADO_CUENTA" else 120
    days_before = int(rng.integers(0, max_days + 1))
    return received - timedelta(days=days_before)


def pick_expiry_date(issue_date: datetime, rng: np.random.Generator, doc_type: str) -> Optional[datetime]:
    if doc_type != "IDENTIFICACION":
        return None
    if rng.random() < 0.7:
        validity_years = rng.integers(3, 11)
        return issue_date + timedelta(days=int(validity_years * 365))
    return None


def infer_docs_per_client(docs_per_client: Dict[str, int], _client_row: pd.Series) -> Dict[str, int]:
    # Hook for future personalization based on client attrs (currently direct mapping)
    return docs_per_client


def compute_tamper_score(
    ocr_confidence: float,
    id_match_score: float,
    id_number_match: int,
    income_match: float,
) -> float:
    score = 1.0 - ocr_confidence
    if id_number_match == 0:
        score += 0.2
    if id_match_score < 0.8:
        score += (0.8 - id_match_score) * 0.5
    if income_match < 0.7:
        score += (0.7 - income_match) * 0.3
    return float(np.clip(score, 0.0, 1.0))


def random_file_hash(
    rng: np.random.Generator,
    existing_hashes: List[str],
    duplicate_rate: float,
) -> Tuple[str, int]:
    duplicate_flag = 0
    if existing_hashes and rng.random() < duplicate_rate:
        duplicate_flag = 1
        return rng.choice(existing_hashes), duplicate_flag

    random_bytes = rng.integers(0, 256, size=12, dtype=np.uint8).tolist()
    hash_str = "".join(f"{b:02x}" for b in random_bytes)
    return hash_str, duplicate_flag


def format_doc_id(counter: int) -> str:
    return f"D{counter:08d}"


def generate_documents(
    clients_df: pd.DataFrame,
    apps_df: Optional[pd.DataFrame],
    config: Config,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    documents: List[Dict[str, object]] = []
    countries = sorted(set(clients_df["codigo_pais"].dropna().astype(str)))

    apps_by_client = {}
    if apps_df is not None:
        apps_df = apps_df.sort_values("fecha_solicitud")
        apps_by_client = {
            client_id: sub_df.reset_index(drop=True)
            for client_id, sub_df in apps_df.groupby("id_cliente")
        }

    doc_counter = 1
    hashes_by_client: Dict[str, List[str]] = defaultdict(list)

    today = datetime.today()

    for _, client in clients_df.iterrows():
        docs_per_type = infer_docs_per_client(config.docs_per_client, client)
        client_id = client["id_cliente"]
        client_apps = apps_by_client.get(client_id)
        client_country = str(client["codigo_pais"])
        base_name = str(client["nombre_completo"])
        national_id = str(client["id_nacional"])
        verified_income = float(client.get("ingreso_verificado", 0.0) or 0.0)

        for doc_type, count in docs_per_type.items():
            if count <= 0:
                continue
            for _ in range(count):
                application_id = None
                reference_date = today

                if client_apps is not None and not client_apps.empty:
                    selected_row = client_apps.iloc[rng.integers(0, len(client_apps))]
                    application_id = selected_row["id_solicitud"]
                    if pd.notnull(selected_row["fecha_solicitud"]):
                        reference_date = pd.to_datetime(selected_row["fecha_solicitud"]).to_pydatetime()

                received_date = pick_received_date(reference_date, rng)
                issue_date = pick_issue_date(received_date, rng, doc_type)
                expiry_date = pick_expiry_date(issue_date, rng, doc_type)

                doc_country = choose_doc_country(client_country, rng, countries)

                file_hash, duplicate_flag = random_file_hash(
                    rng, hashes_by_client[client_id], config.duplicate_rate
                )
                hashes_by_client[client_id].append(file_hash)

                ocr_confidence = sample_confidence(doc_type, rng)
                extracted_name = introduce_name_noise(base_name, rng)
                extracted_id = introduce_id_noise(national_id, rng)
                extracted_income = generate_income_amount(verified_income, doc_type, rng)
                id_match_score = sequence_match_ratio(base_name, extracted_name)
                id_num_match = id_number_matches(national_id, extracted_id)
                income_match = compute_income_match(verified_income, extracted_income)

                doc_freshness_days = max(
                    0, (received_date.date() - issue_date.date()).days
                )
                proof_valid = (
                    int(doc_freshness_days <= 90 and doc_country == client_country)
                    if doc_type == "COMPROBANTE_DOMICILIO"
                    else 1
                )

                tamper_score = compute_tamper_score(
                    ocr_confidence, id_match_score, id_num_match, income_match
                )

                inconsistent_fields = []
                if id_match_score < 0.8:
                    inconsistent_fields.append("nombre")
                if id_num_match == 0:
                    inconsistent_fields.append("numero_id")
                if doc_type in {"COMPROBANTE_INGRESOS", "ESTADO_CUENTA"} and income_match < 0.7:
                    inconsistent_fields.append("monto")
                if doc_country != client_country:
                    inconsistent_fields.append("pais")

                quality_flags = []
                if ocr_confidence < 0.75:
                    quality_flags.append("baja_confianza")
                if doc_freshness_days > config.stale_days_warn:
                    quality_flags.append("documento_antiguo")
                if id_num_match == 0:
                    quality_flags.append("id_no_coincide")
                if doc_country != client_country:
                    quality_flags.append("pais_no_coincide")
                if duplicate_flag == 1:
                    quality_flags.append("duplicado")
                if tamper_score > 0.6:
                    quality_flags.append("riesgo_alteracion")

                documents.append(
                    {
                        "id_documento": format_doc_id(doc_counter),
                        "id_cliente": client_id,
                        "id_solicitud": application_id if pd.notnull(application_id) else None,
                        "tipo_documento": doc_type,
                        "fecha_emision": issue_date.date(),
                        "fecha_expiracion": expiry_date.date() if expiry_date else None,
                        "fecha_recepcion": received_date.date(),
                        "pais_documento": doc_country,
                        "hash_archivo": file_hash,
                        "ocr_confianza": round(float(ocr_confidence), 4),
                        "nombre_extraido": extracted_name,
                        "id_extraido": extracted_id,
                        "ingreso_extraido": (
                            round(float(extracted_income), 2) if extracted_income is not None else None
                        ),
                        "puntaje_coincidencia_nombre": round(float(id_match_score), 4),
                        "coincidencia_id": int(id_num_match),
                        "coincidencia_ingreso": round(float(income_match), 4),
                        "comprobante_domicilio_valido": int(proof_valid),
                        "dias_desde_emision": int(doc_freshness_days),
                        "puntaje_alteracion": round(float(tamper_score), 4),
                        "duplicado_detectado": int(duplicate_flag),
                        "campos_inconsistentes": ",".join(inconsistent_fields),
                        "banderas_calidad": ";".join(quality_flags),
                        "version": "v1.0",
                    }
                )
                doc_counter += 1

    documents_df = pd.DataFrame(documents)
    # Enforce ranges
    documents_df["ocr_confianza"] = documents_df["ocr_confianza"].clip(0.6, 0.99)
    documents_df["puntaje_coincidencia_nombre"] = documents_df["puntaje_coincidencia_nombre"].clip(0.0, 1.0)
    documents_df["coincidencia_ingreso"] = documents_df["coincidencia_ingreso"].clip(0.0, 1.0)
    documents_df["puntaje_alteracion"] = documents_df["puntaje_alteracion"].clip(0.0, 1.0)
    documents_df["dias_desde_emision"] = documents_df["dias_desde_emision"].clip(lower=0)

    return documents_df


def ensure_output_directory(path: Path) -> None:
    if not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)


def save_documents(df: pd.DataFrame, path: Path) -> None:
    ensure_output_directory(path)
    df.to_csv(path, index=False)


def summarize(df: pd.DataFrame) -> str:
    total = len(df)
    if total == 0:
        return "[WARN] No documents generated."
    doc_counts = df["tipo_documento"].value_counts(normalize=True).to_dict()
    ocr_mean = df["ocr_confianza"].mean()
    id_match_mean = df["puntaje_coincidencia_nombre"].mean()
    proof_valid_mean = df.loc[df["tipo_documento"] == "COMPROBANTE_DOMICILIO", "comprobante_domicilio_valido"].mean()
    proof_valid_pct = proof_valid_mean * 100 if not math.isnan(proof_valid_mean) else 0.0
    quality_non_empty = (df["banderas_calidad"].fillna("") != "").mean() * 100

    doc_pct_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in doc_counts.items())
    return (
        f"[OK] documents.csv generado (registros={total}) | "
        f"doc_mix[{doc_pct_str}] | "
        f"ocr_conf(mean)={ocr_mean:.2f} | "
        f"coinc_nombre(mean)={id_match_mean:.2f} | "
        f"comp_dom_valido={proof_valid_pct:.1f}% | "
        f"banderas_calidad(non_empty)={quality_non_empty:.1f}%"
    )


def main() -> None:
    config = parse_args()
    clients_df = load_clients(config.clients_path)
    apps_df = load_applications(config.apps_path) if config.apps_path else None

    documents_df = generate_documents(clients_df, apps_df, config)

    save_documents(documents_df, config.output_path)
    summary = summarize(documents_df)
    print(summary)


if __name__ == "__main__":
    main()

