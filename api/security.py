"""Ролевая авторизация PyJWT RBAC (роли: engineer, manager, admin)."""

from __future__ import annotations

import datetime as dt
import os
from typing import Any, Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.config import get_settings

bearer_scheme = HTTPBearer(auto_error=False)


def get_demo_password() -> str:
    return os.getenv("GIDROKONTUR_DEMO_PASSWORD", "gidrokontur-demo-2026")


def create_access_token(email: str, role: str, tenant_id: str, expires_minutes: int = 240) -> str:
    settings = get_settings()
    now = dt.datetime.now(dt.timezone.utc)
    payload = {
        "sub": email,
        "role": role,
        "tenant_id": tenant_id,
        "iat": int(now.timestamp()),
        "exp": int((now + dt.timedelta(minutes=expires_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_token(token: str) -> dict[str, Any]:
    settings = get_settings()
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired JWT token: {exc}",
        ) from exc


def require_roles(*allowed_roles: str) -> Callable[..., dict[str, Any]]:
    """Фабрика зависимостей FastAPI для проверки RBAC-доступа к эндпоинтам."""

    def _checker(creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme)) -> dict[str, Any]:
        if creds is None or not creds.credentials:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer authorization token",
            )
        claims = decode_token(creds.credentials)
        user_role = str(claims.get("role", ""))
        if user_role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user_role}' is forbidden for this endpoint; required one of {allowed_roles}",
            )
        return claims

    return _checker
