from __future__ import annotations

import queue
from pathlib import Path

from app.core.models.types import ModelInfo
from app.core.runtime.protocol import config_to_payload, model_to_payload
from app.core.runtime.stream_process import StreamRuntime
from app.infra.config import AppConfig
from app.infra.db.connection import Database
from app.infra.db.repos import SourcesRepo
from app.infra.security import (
    build_rtsp_url,
    decrypt_secret,
    encrypt_secret,
    get_or_create_key,
    normalize_transport,
    opencv_rtsp_options,
    redact_rtsp_url,
    validate_rtsp_url,
)


def test_fernet_roundtrip_and_key_persistence(tmp_path: Path) -> None:
    key_path = tmp_path / "secret.key"
    k1 = get_or_create_key(key_path)
    k2 = get_or_create_key(key_path)
    assert k1 == k2
    assert key_path.exists()

    ciphertext = encrypt_secret("p@ss:w0rd/123", key_path=key_path)
    assert ciphertext is not None
    assert b"p@ss" not in ciphertext
    assert decrypt_secret(ciphertext, key_path=key_path) == "p@ss:w0rd/123"

    assert encrypt_secret("", key_path=key_path) is None
    assert encrypt_secret(None, key_path=key_path) is None
    assert decrypt_secret(None, key_path=key_path) == ""


def test_decrypt_with_wrong_key_returns_empty(tmp_path: Path) -> None:
    key1 = tmp_path / "k1.key"
    key2 = tmp_path / "k2.key"
    ciphertext = encrypt_secret("secret", key_path=key1)
    get_or_create_key(key2)
    assert decrypt_secret(ciphertext, key_path=key2) == ""
    assert decrypt_secret(ciphertext, key_path=tmp_path / "missing.key") == ""


def test_validate_rtsp_url() -> None:
    assert validate_rtsp_url("rtsp://192.168.1.10:554/stream1")[0] is True
    assert validate_rtsp_url("rtsps://cam.local/live")[0] is True
    assert validate_rtsp_url("")[0] is False
    assert validate_rtsp_url("http://192.168.1.10/video")[0] is False
    assert validate_rtsp_url("rtsp:///nohost")[0] is False
    assert validate_rtsp_url("rtsp://host:notaport/s")[0] is False


def test_build_and_redact_rtsp_url() -> None:
    url = "rtsp://192.168.1.10:554/live/ch0?main=1"
    authed = build_rtsp_url(url, "admin", "p@ss:1/2")
    assert authed == "rtsp://admin:p%40ss%3A1%2F2@192.168.1.10:554/live/ch0?main=1"
    assert redact_rtsp_url(authed) == "rtsp://admin:***@192.168.1.10:554/live/ch0?main=1"
    assert redact_rtsp_url(url) == url
    assert build_rtsp_url(url, "", "") == url


def test_transport_and_opencv_options() -> None:
    assert normalize_transport("UDP") == "udp"
    assert normalize_transport("tcp") == "tcp"
    assert normalize_transport("invalid") == "tcp"
    assert opencv_rtsp_options("udp", timeout_us=3_000_000) == "rtsp_transport;udp|stimeout;3000000"


def test_sources_repo_stores_encrypted_rtsp_password(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db")
    try:
        repo = SourcesRepo(db)
        key_path = tmp_path / "secret.key"
        enc = encrypt_secret("hunter2!", key_path=key_path)
        source_id = repo.add_rtsp(
            name="Gate Cam",
            url="rtsp://10.0.0.5:554/stream",
            username="operator",
            password_enc=enc,
            transport="UDP",
        )
        source = repo.get(source_id)
        assert source is not None
        assert source.kind == "rtsp"
        assert source.name == "Gate Cam"
        assert source.url == "rtsp://10.0.0.5:554/stream"
        assert source.username == "operator"
        assert source.transport == "udp"
        assert source.location == "rtsp://10.0.0.5:554/stream"

        raw_blob = repo.get_password_enc(source_id)
        assert raw_blob is not None
        assert b"hunter2!" not in raw_blob
        assert decrypt_secret(raw_blob, key_path=key_path) == "hunter2!"
    finally:
        db.close()


class _FakeCapture:
    def __init__(self, opened: bool) -> None:
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop, value) -> bool:
        return True

    def release(self) -> None:
        self.released = True


class _FakeCV2:
    CAP_FFMPEG = 1900
    CAP_PROP_BUFFERSIZE = 38

    def __init__(self, outcomes: list[bool]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    def VideoCapture(self, *args):
        idx = min(self.calls, len(self._outcomes) - 1)
        self.calls += 1
        return _FakeCapture(self._outcomes[idx])


def test_stream_runtime_reconnect_rtsp_succeeds() -> None:
    ctrl_q: queue.Queue = queue.Queue()
    res_q: queue.Queue = queue.Queue()
    model = ModelInfo(
        id=1,
        name="dummy",
        path="dummy.pt",
        format="pt",
        arch="yolo",
        task="detect",
        nc=1,
        names={0: "car"},
        imgsz=(640, 640),
    )
    runtime = StreamRuntime(
        ctrl_q,
        res_q,
        {
            "id": 7,
            "name": "Front Cam",
            "kind": "rtsp",
            "url": "rtsp://admin:secret@127.0.0.1:8554/live",
            "transport": "tcp",
            "max_reconnect_attempts": 3,
            "reconnect_backoff_s": 0.01,
        },
        model_to_payload(model),
        config_to_payload(AppConfig()),
        start_frame=0,
        mode="isolated",
        cores=[0],
        pool_workers=1,
        slot_id=1,
    )
    # Verify display URL redacts credentials
    assert "secret" not in runtime.display_url
    assert "***" in runtime.display_url

    # First open attempt fails (primary+fallback), second succeeds
    runtime.cv2 = _FakeCV2([False, False, True])
    assert runtime._reconnect_rtsp() is True
    assert runtime.capture is not None

    messages = []
    while not res_q.empty():
        messages.append(res_q.get_nowait())
    assert any("Reconnected" in m.get("message", "") for m in messages)
    assert all("secret" not in str(m) for m in messages)
