#!/usr/bin/env python3
"""
Seed utility to populate FinanSmart users from clients.csv plus a specific admin.
"""

import argparse
import csv
import random
from pathlib import Path

from app.core.security import get_password_hash
from app.db.models.user import User, UserRole
from app.db.session import SessionLocal

DEFAULT_CLIENT_PASSWORD = "Cliente123!"
CLIENT_EMAIL_DOMAIN = "clients.finansmart.ai"


def slugify(value: str) -> str:
    return (
        "".join(ch for ch in value.lower() if ch.isalnum())
        or "client"
    )


def create_or_update_user(session, email: str, name: str, password: str, role: UserRole):
    user = session.query(User).filter(User.email == email).first()
    hashed_password = get_password_hash(password)
    if user:
        user.name = name
        user.hashed_password = hashed_password
        user.role = role
        print(f"[UPDATE] {email}")
    else:
        user = User(
            name=name,
            email=email,
            hashed_password=hashed_password,
            role=role,
        )
        session.add(user)
        print(f"[CREATE] {email}")


def seed_clients(session, csv_path: Path, limit: int):
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            if idx >= limit:
                break
            full_name = row.get("nombre_completo") or row.get("nombre") or f"Cliente {idx+1}"
            slug = slugify(full_name)
            email = f"{slug}@{CLIENT_EMAIL_DOMAIN}"
            # ensure uniqueness by appending index if necessary
            if session.query(User).filter(User.email == email).first():
                email = f"{slug}-{idx}@{CLIENT_EMAIL_DOMAIN}"
            role = random.choice([UserRole.agent, UserRole.analyst])
            create_or_update_user(
                session,
                email=email,
                name=full_name,
                password=DEFAULT_CLIENT_PASSWORD,
                role=role,
            )


def seed_specific_user(session, username: str, password: str):
    email = f"{username}@finansmart.ai"
    create_or_update_user(
        session,
        email=email,
        name=username.title(),
        password=password,
        role=UserRole.admin,
    )


def main():
    parser = argparse.ArgumentParser(description="Seed FinanSmart users.")
    parser.add_argument(
        "--clients-csv",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "1_Data" / "Synthetic_data" / "clients.csv",
        help="Ruta al archivo clients.csv",
    )
    parser.add_argument("--limit", type=int, default=50, help="Número de clientes a convertir en usuarios")
    parser.add_argument("--username", default="williampeck", help="Usuario admin a crear")
    parser.add_argument("--password", default="$$Test", help="Password para el usuario admin")
    args = parser.parse_args()

    if not args.clients_csv.exists():
        raise SystemExit(f"No se encontró el CSV: {args.clients_csv}")

    with SessionLocal() as session:
        seed_clients(session, args.clients_csv, args.limit)
        seed_specific_user(session, args.username, args.password)
        session.commit()
        print("[OK] Seed finalizado")


if __name__ == "__main__":
    main()

