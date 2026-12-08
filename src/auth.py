"""API key checks. Only SHA-256 hashes are stored; failures look the same."""

import hashlib
import hmac
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from config import KEYS_PATH


@dataclass(frozen=True)
class Principal:
    team: str
    key_id: str


@dataclass(frozen=True)
class Unauthorized:
    status_code: int = 401
    detail: str = "Unauthorized"


DENIED = Unauthorized()


@dataclass(frozen=True)
class _KeyRecord:
    sha256: str
    team: str
    revoked: bool


def _hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def _load_keys(path: str) -> tuple[_KeyRecord, ...]:
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    entries = loaded.get("keys") if isinstance(loaded, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"{path} must contain a keys list")
    records: list[_KeyRecord] = []
    for entry in entries:
        digest = str(entry["sha256"]).strip().lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"{path} has a sha256 value that is not 64 hex characters")
        records.append(
            _KeyRecord(
                sha256=digest,
                team=str(entry["team"]).strip(),
                revoked=bool(entry["revoked"]),
            )
        )
    return tuple(records)


def authenticate(api_key: str | None, keys_path: Path | None = None) -> Principal | Unauthorized:
    """Return the team for a live key, or one shared 401 for every failure."""
    if not isinstance(api_key, str) or api_key == "":
        return DENIED
    digest = _hash_key(api_key)
    for record in _load_keys(str(keys_path or KEYS_PATH)):
        if len(record.sha256) != len(digest):
            continue
        if not hmac.compare_digest(record.sha256, digest):
            continue
        if record.revoked:
            return DENIED
        return Principal(team=record.team, key_id=record.sha256[:8])
    return DENIED
