        #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinanSmart S.A. – Synthetic Data Generator (Clients)
Genera un CSV con variables Sociodemográficas y Laborales/Ingreso para riesgo crediticio.

Variables generadas:
- client_id
- age (18–75)
- gender {M, F, Otro}
- marital_status {Single, Married, Divorced, Widowed}
- education_level {Primary, Secondary, University, Postgraduate}
- dependents (0–10)
- residence_duration (0–50 años)
- housing_status {Owned, Rented, Family}
- region_rating (1–5)
- employment_length (0–40 años)
- employment_type {Permanent, Temporary, Self-employed}
- occupation (texto corto)
- annual_income (USD)
- verified_income (USD)
- income_stability_index (0–1)

Uso:
    python generate_clients.py --n 5000 --seed 42 --out ./synthetic_data/clients.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
from faker import Faker

# -------------------------
# Helpers de distribución
# -------------------------

GENDERS = ["M", "F", "Otro"]
MARITAL = ["Single", "Married", "Divorced", "Widowed"]
EDU = ["Primary", "Secondary", "University", "Postgraduate"]
HOUSING = ["Owned", "Rented", "Family"]
EMP_TYPE = ["Permanent", "Temporary", "Self-employed"]

# Algunas ocupaciones comunes para variedad (se puede ampliar)
OCCUPS = [
    "Administrative Assistant", "Sales Representative", "Teacher", "Nurse",
    "Software Developer", "Driver", "Electrician", "Accountant", "Cashier",
    "Customer Support", "Marketing Analyst", "Warehouse Operator",
    "Restaurant Staff", "Security Guard", "Project Manager", "UX Designer",
    "Data Analyst", "Small Business Owner", "Freelancer", "Construction Worker"
]

def clipped_normal(mean, std, lower, upper, size):
    x = np.random.normal(mean, std, size)
    return np.clip(x, lower, upper)

def categorical(choices, probs=None, size=1):
    if probs is None:
        probs = np.ones(len(choices)) / len(choices)
    return np.random.choice(choices, p=probs, size=size)

def income_by_profile(edu, emp_type, base_noise=0.20):
    """
    Devuelve ingreso anual esperado según educación y tipo de empleo,
    con ruido multiplicativo.
    Rangos generales (USD/anual) ajustados de forma realista:
      - Primary:      8k–18k
      - Secondary:   12k–28k
      - University:  20k–60k
      - Postgraduate:35k–120k
    Empleo permanente tiende > temporal; self-employed con varianza alta.
    """
    edu_base = {
        "Primary":      (12000, 3000),
        "Secondary":    (20000, 6000),
        "University":   (35000, 15000),
        "Postgraduate": (60000, 30000),
    }
    mu, sigma = edu_base.get(edu, (22000, 8000))

    # Ajuste por tipo de empleo
    if emp_type == "Permanent":
        mu *= 1.10
    elif emp_type == "Temporary":
        mu *= 0.90
    elif emp_type == "Self-employed":
        mu *= 1.00
        sigma *= 1.25  # más dispersión

    inc = np.random.normal(mu, sigma)
    # Ruido multiplicativo adicional
    inc *= np.random.normal(1.0, base_noise)
    # Cotas duras para evitar valores negativos o absurdos
    inc = float(np.clip(inc, 6000, 200000))
    return inc

def stability_index(employment_length, emp_type, dependents):
    """
    Índice de estabilidad 0–1:
    - crece con los años de empleo
    - penaliza si hay muchos dependientes
    - Permanent > Self-employed > Temporary
    """
    base = min(employment_length / 20.0, 1.0)  # a 20 años tiende a 1.0
    if emp_type == "Permanent":
        base += 0.10
    elif emp_type == "Temporary":
        base -= 0.10
    elif emp_type == "Self-employed":
        base += 0.00

    base -= min(dependents, 6) * 0.02  # penalización moderada
    base += np.random.normal(0, 0.05)  # ruido pequeño
    return float(np.clip(base, 0.0, 1.0))

def verify_income(annual_income):
    """
    Ingreso verificado por documento: introduce pequeñas discrepancias realistas.
    """
    # ±5% con ocasionales desvíos de hasta 10%
    factor = np.random.normal(1.0, 0.05)
    if np.random.rand() < 0.10:
        factor = np.random.normal(1.0, 0.10)
    ver = annual_income * factor
    return float(np.clip(ver, 5000, 220000))

def make_client_ids(n, prefix="C"):
    return [f"{prefix}{i:07d}" for i in range(1, n + 1)]

# -------------------------
# Generación principal
# -------------------------

def generate_clients(n=5000, seed=42):
    np.random.seed(seed)
    fake = Faker()
    Faker.seed(seed)

    # Distribuciones aproximadas
    ages = clipped_normal(mean=38, std=11, lower=18, upper=75, size=n).astype(int)
    genders = categorical(GENDERS, probs=[0.48, 0.48, 0.04], size=n)
    marital = categorical(MARITAL, probs=[0.45, 0.45, 0.07, 0.03], size=n)
    edu = categorical(EDU, probs=[0.10, 0.45, 0.35, 0.10], size=n)
    dependents = np.maximum(0, (np.random.poisson(lam=1.2, size=n))).astype(int)
    residence = clipped_normal(mean=6.5, std=6.0, lower=0, upper=50, size=n).astype(int)
    housing = categorical(HOUSING, probs=[0.45, 0.40, 0.15], size=n)
    region = np.random.choice([1, 2, 3, 4, 5], p=[0.15, 0.25, 0.30, 0.20, 0.10], size=n)

    emp_type = categorical(EMP_TYPE, probs=[0.62, 0.18, 0.20], size=n)
    emp_len = clipped_normal(mean=6.0, std=5.5, lower=0, upper=40, size=n).astype(int)

    # Ocupación: si es self-employed, más prob de "Small Business Owner" o "Freelancer"
    occupations = []
    for et in emp_type:
        if et == "Self-employed" and np.random.rand() < 0.55:
            occupations.append(np.random.choice(["Small Business Owner", "Freelancer"]))
        else:
            occupations.append(np.random.choice(OCCUPS))

    # Ingresos según perfil
    annual_inc = np.array([income_by_profile(e, t) for e, t in zip(edu, emp_type)])
    verified_inc = np.array([verify_income(x) for x in annual_inc])

    # Índice de estabilidad
    stability = np.array([stability_index(l, t, d) for l, t, d in zip(emp_len, emp_type, dependents)])

    # IDs
    client_ids = make_client_ids(n)

    df = pd.DataFrame({
        "client_id": client_ids,
        "age": ages,
        "gender": genders,
        "marital_status": marital,
        "education_level": edu,
        "dependents": dependents,
        "residence_duration": residence,
        "housing_status": housing,
        "region_rating": region,
        "employment_length": emp_len,
        "employment_type": emp_type,
        "occupation": occupations,
        "annual_income": np.round(annual_inc, 2),
        "verified_income": np.round(verified_inc, 2),
        "income_stability_index": np.round(stability, 4),
    })

    # Validaciones básicas
    assert df["age"].between(18, 75).all()
    assert df["residence_duration"].between(0, 50).all()
    assert df["employment_length"].between(0, 40).all()
    assert df["income_stability_index"].between(0, 1).all()

    return df

# -------------------------
# CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser(description="Genera CSV sintético de clientes (Sociodemográfica + Laboral/Ingreso).")
    parser.add_argument("--n", type=int, default=5000, help="Número de clientes a generar (default: 5000)")
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria para reproducibilidad (default: 42)")
    parser.add_argument("--out", type=str, default="./synthetic_data/clients.csv", help="Ruta de salida del CSV")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = generate_clients(n=args.n, seed=args.seed)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[OK] Generado: {args.out}  (filas={len(df)})")

if __name__ == "__main__":
    main()
