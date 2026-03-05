#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinanSmart S.A. – Synthetic Data Generator (Clients) v2
Genera un CSV con variables Sociodemográficas y Laborales/Ingreso para riesgo crediticio.

Variables generadas:
- id_cliente
- edad (18–75)
- genero {Masculino, Femenino, Otro}
- estado_civil {Soltero, Casado, Divorciado, Viudo}
- nivel_educativo {Primaria, Secundaria, Universidad, Posgrado}
- dependientes (0–10)
- duracion_residencia (0–50 años)
- situacion_vivienda {Propia, Alquilada, Familiar}
- calificacion_region (1–5)
- antiguedad_laboral (0–40 años)
- tipo_empleo {Permanente, Temporal, Independiente}
- ocupacion (texto libre)
- ingreso_anual (USD)
- ingreso_verificado (USD)
- indice_estabilidad_ingreso (0–1)

Uso:
    python generate_clients_2.py --n 5000 --seed 42 --out ./synthetic_data/clients.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
from faker import Faker

# -------------------------
# Helpers de distribución
# -------------------------

GENDERS = ["Masculino", "Femenino", "Otro"]
MARITAL = ["Soltero", "Casado", "Divorciado", "Viudo"]
EDU = ["Primaria", "Secundaria", "Universidad", "Posgrado"]
HOUSING = ["Propia", "Alquilada", "Familiar"]
EMP_TYPE = ["Permanente", "Temporal", "Independiente"]

TITLE_GENDER_MAP = {
    "Dr.": {"Masculino": "Dr.", "Femenino": "Dra."},
    "Dra.": {"Masculino": "Dr.", "Femenino": "Dra."},
    "Sr.": {"Masculino": "Sr.", "Femenino": "Sra."},
    "Sra.": {"Masculino": "Sr.", "Femenino": "Sra."},
    "Srta.": {"Masculino": "Sr.", "Femenino": "Srta."},
}
COUNTRY_CODES = ["PAN", "GUT", "ESV", "HON", "CRC", "NIC"]

def clipped_normal(mean, std, lower, upper, size):
    """Genera valores de una distribución normal recortada dentro de [lower, upper]."""
    x = np.random.normal(mean, std, size)
    return np.clip(x, lower, upper)

def categorical(choices, probs=None, size=1):
    """Genera categorías aleatorias con probabilidades opcionales."""
    if probs is None:
        probs = np.ones(len(choices)) / len(choices)
    return np.random.choice(choices, p=probs, size=size)

def income_by_profile(edu, emp_type, base_noise=0.20):
    """
    Devuelve ingreso anual esperado según educación y tipo de empleo,
    con ruido multiplicativo.
    Rangos generales (USD/anual) ajustados de forma realista:
      - Primaria:      8k–18k
      - Secundaria:   12k–28k
      - Universidad:  20k–60k
      - Posgrado:     35k–120k
    Empleo permanente tiende > temporal; independiente con varianza alta.
    """
    edu_base = {
        "Primaria":      (12000, 3000),
        "Secundaria":    (20000, 6000),
        "Universidad":   (35000, 15000),
        "Posgrado":      (60000, 30000),
    }
    mu, sigma = edu_base.get(edu, (22000, 8000))

    # Ajuste por tipo de empleo
    if emp_type == "Permanente":
        mu *= 1.10
    elif emp_type == "Temporal":
        mu *= 0.90
    elif emp_type == "Independiente":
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
    if emp_type == "Permanente":
        base += 0.10
    elif emp_type == "Temporal":
        base -= 0.10
    elif emp_type == "Independiente":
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

def generate_occupation(fake, emp_type):
    """
    Genera ocupación como texto libre usando Faker.
    Ajusta el tipo de ocupación según el tipo de empleo.
    """
    if emp_type == "Independiente":
        # Para independientes, usa ocupaciones más variadas
        occupations = [
            fake.job(),
            f"Independiente {fake.job()}",
            f"Freelance {fake.job()}",
            "Propietario de pequeño negocio",
            "Emprendedor",
            "Servidor público",
            f"Consultor en {fake.catch_phrase()}",
        ]
        return np.random.choice(occupations)
    else:
        # Para empleados permanentes/temporales, usa trabajos estándar
        return fake.job()


def align_title_with_gender(name, gender):
    """
    Asegura que títulos como Dr./Dra. o Sr./Sra. coincidan con el género.
    """
    parts = name.split(" ", 1)
    if len(parts) != 2:
        return name
    prefix, rest = parts
    gender_map = TITLE_GENDER_MAP.get(prefix)
    if not gender_map:
        return name
    replacement = gender_map.get(gender)
    if not replacement:
        return name
    return f"{replacement} {rest}"


def generate_name_by_gender(fake, gender):
    """
    Genera nombres coherentes con el género sin alterar su distribución.
    """
    if gender == "Masculino":
        name = getattr(fake, "name_male", fake.name)()
    elif gender == "Femenino":
        name = getattr(fake, "name_female", fake.name)()
    else:
        name = fake.name()
    return align_title_with_gender(name, gender)

def make_client_ids(n, prefix="C"):
    """Genera IDs únicos para clientes."""
    return [f"{prefix}{i:07d}" for i in range(1, n + 1)]

def generate_unique_national_ids(n):
    """Genera identificaciones nacionales únicas con longitud 8-12 dígitos."""
    ids = []
    seen = set()
    digits = list("0123456789")
    for _ in range(n):
        while True:
            length = np.random.randint(8, 13)
            new_id = "".join(np.random.choice(digits, size=length))
            if new_id not in seen:
                seen.add(new_id)
                ids.append(new_id)
                break
    return ids

# -------------------------
# Generación principal
# -------------------------

def generate_clients(n=5000, seed=42):
    """
    Genera un DataFrame con datos sintéticos de clientes.
    
    Args:
        n: Número de clientes a generar (default: 5000)
        seed: Semilla aleatoria para reproducibilidad (default: 42)
    
    Returns:
        DataFrame con las columnas especificadas
    """
    np.random.seed(seed)
    fake = Faker("es_MX")
    Faker.seed(seed)

    # Distribuciones aproximadas
    # Edad: distribución normal entre 18 y 75 años
    ages = clipped_normal(mean=38, std=11, lower=18, upper=75, size=n).astype(int)
    
    # Género: distribución aproximada
    genders = categorical(GENDERS, probs=[0.48, 0.48, 0.04], size=n)
    
    # Estado civil
    marital = categorical(MARITAL, probs=[0.45, 0.45, 0.07, 0.03], size=n)
    
    # Nivel educativo
    edu = categorical(EDU, probs=[0.10, 0.45, 0.35, 0.10], size=n)
    
    # Dependientes: distribución de Poisson recortada a 0-10
    dependents = np.clip(np.random.poisson(lam=1.2, size=n), 0, 10).astype(int)
    
    # Duración de residencia: distribución normal entre 0 y 50 años
    residence = clipped_normal(mean=6.5, std=6.0, lower=0, upper=50, size=n).astype(int)
    
    # Estado de vivienda
    housing = categorical(HOUSING, probs=[0.45, 0.40, 0.15], size=n)
    
    # Calificación de región (1-5)
    region = np.random.choice([1, 2, 3, 4, 5], p=[0.15, 0.25, 0.30, 0.20, 0.10], size=n)

    # Tipo de empleo
    emp_type = categorical(EMP_TYPE, probs=[0.62, 0.18, 0.20], size=n)
    
    # Duración de empleo: distribución normal entre 0 y 40 años
    emp_len = clipped_normal(mean=6.0, std=5.5, lower=0, upper=40, size=n).astype(int)

    # Ocupación: texto libre generado con Faker
    occupations = [generate_occupation(fake, et) for et in emp_type]

    # Datos personales adicionales
    full_names = [generate_name_by_gender(fake, g) for g in genders]
    national_ids = generate_unique_national_ids(n)
    country_codes = np.random.choice(COUNTRY_CODES, size=n)

    # Ingresos según perfil (dependiente de educación y tipo de empleo)
    annual_inc = np.array([income_by_profile(e, t) for e, t in zip(edu, emp_type)])
    verified_inc = np.array([verify_income(x) for x in annual_inc])

    # Índice de estabilidad (creciente con antigüedad laboral y tipo de empleo)
    stability = np.array([stability_index(l, t, d) for l, t, d in zip(emp_len, emp_type, dependents)])

    # IDs de clientes
    client_ids = make_client_ids(n)

    # Crear DataFrame
    df = pd.DataFrame({
        "id_cliente": client_ids,
        "nombre_completo": full_names,
        "id_nacional": national_ids,
        "codigo_pais": country_codes,
        "edad": ages,
        "genero": genders,
        "estado_civil": marital,
        "nivel_educativo": edu,
        "dependientes": dependents,
        "duracion_residencia": residence,
        "situacion_vivienda": housing,
        "calificacion_region": region,
        "antiguedad_laboral": emp_len,
        "tipo_empleo": emp_type,
        "ocupacion": occupations,
        "ingreso_anual": np.round(annual_inc, 2),
        "ingreso_verificado": np.round(verified_inc, 2),
        "indice_estabilidad_ingreso": np.round(stability, 4),
    })

    # Validaciones básicas
    assert df["edad"].between(18, 75).all(), "Edades fuera del rango permitido"
    assert df["dependientes"].between(0, 10).all(), "Dependientes fuera del rango permitido"
    assert df["duracion_residencia"].between(0, 50).all(), "Duración de residencia fuera del rango permitido"
    assert df["antiguedad_laboral"].between(0, 40).all(), "Duración de empleo fuera del rango permitido"
    assert df["indice_estabilidad_ingreso"].between(0, 1).all(), "Índice de estabilidad fuera del rango permitido"
    assert df["calificacion_region"].between(1, 5).all(), "Calificación de región fuera del rango permitido"
    assert df["id_cliente"].is_unique, "IDs de cliente duplicados"
    assert df["id_nacional"].is_unique, "IDs nacionales duplicados"

    return df

# -------------------------
# CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Genera CSV sintético de clientes (Sociodemográfica + Laboral/Ingreso).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python generate_clients_2.py --n 5000 --seed 42 --out ./synthetic_data/clients.csv
  python generate_clients_2.py --n 10000 --seed 123 --out ./data/clients_10k.csv
        """
    )
    parser.add_argument(
        "--n", 
        type=int, 
        default=100000, 
        help="Número de clientes a generar (default: 100000)"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42, 
        help="Semilla aleatoria para reproducibilidad (default: 42)"
    )
    parser.add_argument(
        "--out", 
        type=str, 
        default="./synthetic_data/clients.csv", 
        help="Ruta de salida del CSV (default: ./synthetic_data/clients.csv)"
    )
    args = parser.parse_args()

    # Crear directorio de salida si no existe
    output_dir = os.path.dirname(args.out)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Generar datos
    print(f"[INFO] Generando {args.n} clientes con semilla {args.seed}...")
    df = generate_clients(n=args.n, seed=args.seed)
    
    # Guardar CSV
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[OK] Generado: {args.out}  (filas={len(df)})")
    print(f"[INFO] Columnas: {', '.join(df.columns.tolist())}")
    print("[INFO] Ejemplo nuevas columnas:")
    print(df.loc[:2, ["nombre_completo", "id_nacional", "codigo_pais"]])

if __name__ == "__main__":
    main()

