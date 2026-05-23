"""Authentication helpers for the local portfolio deployment."""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Literal

from sqlalchemy.orm import Session

from app.models import User

try:
    from passlib.context import CryptContext
except ImportError:  # pragma: no cover - exercised only when optional dep is absent.
    CryptContext = None  # type: ignore[assignment]


Role = Literal["admin", "user"]
_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto") if CryptContext else None


def hash_password(password: str) -> str:
    """Hash a password with passlib/bcrypt, falling back to PBKDF2 if unavailable."""
    if _pwd_context:
        try:
            return _pwd_context.hash(password)
        except Exception:
            pass
    salt = os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${digest.hex()}"


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored hash."""
    if password_hash.startswith("pbkdf2_sha256$"):
        _, salt, digest = password_hash.split("$", 2)
        candidate = hashlib.pbkdf2_hmac(
            "sha256",
            plain_password.encode("utf-8"),
            salt.encode("utf-8"),
            120_000,
        ).hex()
        return hmac.compare_digest(candidate, digest)
    if not _pwd_context:
        return False
    try:
        return bool(_pwd_context.verify(plain_password, password_hash))
    except Exception:
        return False


def create_user(db: Session, username: str, password: str, role: Role = "user") -> User:
    """Create a user if the username does not already exist."""
    existing = db.query(User).filter(User.username == username).first()
    if existing:
        return existing
    user = User(username=username, password_hash=hash_password(password), role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate_user(db: Session, username: str, password: str) -> User | None:
    """Return the matching user when credentials are valid."""
    user = db.query(User).filter(User.username == username).first()
    if not user or not verify_password(password, user.password_hash):
        return None
    return user


def ensure_demo_admin(db: Session, username: str, password: str) -> User:
    """Ensure a demo admin user exists for local demos."""
    return create_user(db=db, username=username, password=password, role="admin")
