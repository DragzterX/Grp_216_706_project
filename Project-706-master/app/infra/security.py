from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlsplit, urlunsplit

from cryptography.fernet import Fernet, InvalidToken

from app.infra.paths import DATA_DIR

log = logging.getLogger(__name__)

DEFAULT_KEY_PATH = DATA_DIR / "secret.key"
VALID_TRANSPORTS = ("tcp", "udp")
VALID_RTSP_SCHEMES = ("rtsp", "rtsps")


def _resolve_key_path(key_path: Optional[Path | str] = None) -> Path:
    if key_path is not None:
        return Path(key_path)
    return DEFAULT_KEY_PATH


def get_or_create_key(key_path: Optional[Path | str] = None) -> bytes:
    """Load the Fernet key from disk, generating and saving a new one if absent."""
    path = _resolve_key_path(key_path)
    if path.exists():
        key = path.read_bytes().strip()
        if key:
            return key
    path.parent.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    path.write_bytes(key)
    try:
        os.chmod(path, 0o600)
    except OSError:
        # Windows ACLs don't support POSIX 0600 reliably; ignore best-effort chmod.
        pass
    return key


def encrypt_secret(
    plaintext: Optional[str], key_path: Optional[Path | str] = None
) -> Optional[bytes]:
    """Encrypt a plaintext secret (e.g. RTSP password) using Fernet."""
    if not plaintext:
        return None
    fernet = Fernet(get_or_create_key(key_path))
    return fernet.encrypt(plaintext.encode("utf-8"))


def decrypt_secret(
    ciphertext: Optional[bytes], key_path: Optional[Path | str] = None
) -> str:
    """Decrypt a Fernet-encrypted secret. Returns empty string if unset/invalid."""
    if not ciphertext:
        return ""
    path = _resolve_key_path(key_path)
    if not path.exists():
        log.warning("Encryption key file not found at %s; cannot decrypt secret", path)
        return ""
    try:
        fernet = Fernet(path.read_bytes().strip())
        return fernet.decrypt(bytes(ciphertext)).decode("utf-8")
    except (InvalidToken, ValueError, OSError):
        log.warning("Failed to decrypt stored credential with key %s", path)
        return ""


def normalize_transport(transport: Optional[str]) -> str:
    value = str(transport or "tcp").strip().lower()
    return value if value in VALID_TRANSPORTS else "tcp"


def validate_rtsp_url(url: str) -> tuple[bool, str]:
    """Validate that a string is a well-formed rtsp:// or rtsps:// URL."""
    raw = str(url or "").strip()
    if not raw:
        return False, "RTSP URL cannot be empty."
    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        return False, f"Invalid URL: {exc}"
    if parts.scheme.lower() not in VALID_RTSP_SCHEMES:
        return False, "URL must start with rtsp:// or rtsps://."
    if not parts.hostname:
        return False, "URL must include a hostname or IP address."
    try:
        _ = parts.port
    except ValueError:
        return False, "URL contains an invalid port number."
    return True, ""


def build_rtsp_url(url: str, username: str = "", password: str = "") -> str:
    """Inject URL-encoded username/password into an RTSP URL when provided."""
    raw = str(url or "").strip()
    user = str(username or "")
    pwd = str(password or "")
    if not user and not pwd:
        return raw
    parts = urlsplit(raw)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parts.port}" if parts.port is not None else ""
    if pwd:
        auth = f"{quote(user, safe='')}:{quote(pwd, safe='')}@"
    else:
        auth = f"{quote(user, safe='')}@"
    netloc = f"{auth}{host}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def redact_rtsp_url(url: str) -> str:
    """Mask any password in an RTSP URL for safe logging and UI display."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw
    if parts.password is None:
        return raw
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parts.port}" if parts.port is not None else ""
    user = parts.username or ""
    auth = f"{user}:***@" if user else "***@"
    netloc = f"{auth}{host}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def opencv_rtsp_options(transport: str = "tcp", timeout_us: int = 5_000_000) -> str:
    """Build OPENCV_FFMPEG_CAPTURE_OPTIONS string for RTSP capture."""
    mode = normalize_transport(transport)
    return f"rtsp_transport;{mode}|stimeout;{int(timeout_us)}"
