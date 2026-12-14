"""Encrypt face templates (embeddings) before they are stored.

The key lives in the .env file (SHR_TEMPLATE_KEY), never in the database.
Someone who copies the database alone cannot read the templates.
If the key is lost, the templates cannot be recovered: students must re-enrol.
"""

from __future__ import annotations

import os

import numpy as np
from cryptography.fernet import Fernet, InvalidToken
from dotenv import load_dotenv

from shr.config import PROJECT_ROOT

ENV_KEY = "SHR_TEMPLATE_KEY"


class MissingKeyError(RuntimeError):
    pass


class TemplateCipher:
    def __init__(self, key: str | bytes) -> None:
        self._fernet = Fernet(key)

    def encrypt(self, embedding: np.ndarray) -> bytes:
        return self._fernet.encrypt(np.asarray(embedding, dtype=np.float32).tobytes())

    def decrypt(self, token: bytes) -> np.ndarray:
        try:
            return np.frombuffer(self._fernet.decrypt(token), dtype=np.float32).copy()
        except InvalidToken as exc:
            raise ValueError("Face template could not be decrypted. Was SHR_TEMPLATE_KEY changed?") from exc


def generate_key() -> str:
    return Fernet.generate_key().decode()


def get_cipher() -> TemplateCipher:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    key = os.getenv(ENV_KEY, "").strip()
    if not key:
        raise MissingKeyError(
            "No face-template encryption key found (SHR_TEMPLATE_KEY). Run: python scripts/setup_project.py")
    try:
        return TemplateCipher(key)
    except ValueError as exc:
        raise MissingKeyError("SHR_TEMPLATE_KEY in .env is not a valid key. Generate a new one with "
                              "scripts/setup_project.py (existing templates will need re-enrolment).") from exc
