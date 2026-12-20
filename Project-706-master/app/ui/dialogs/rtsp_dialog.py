from __future__ import annotations

from urllib.parse import urlsplit

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from app.infra.security import validate_rtsp_url


class RtspDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add RTSP Camera")
        self.setMinimumWidth(460)

        self._name = QLineEdit()
        self._name.setPlaceholderText("e.g. Front Gate Camera (optional)")

        self._url = QLineEdit()
        self._url.setPlaceholderText("rtsp://192.168.1.10:554/stream1")

        self._username = QLineEdit()
        self._username.setPlaceholderText("Optional")

        self._password = QLineEdit()
        self._password.setEchoMode(QLineEdit.Password)
        self._password.setPlaceholderText("Optional (stored encrypted)")

        self._show_password = QCheckBox("Show password")
        self._show_password.toggled.connect(self._toggle_password_echo)

        self._transport = QComboBox()
        self._transport.addItem("TCP (recommended)", "tcp")
        self._transport.addItem("UDP (lower latency)", "udp")

        form = QFormLayout()
        form.addRow("Camera name", self._name)
        form.addRow("RTSP URL", self._url)
        form.addRow("Username", self._username)
        form.addRow("Password", self._password)
        form.addRow("", self._show_password)
        form.addRow("Transport", self._transport)

        hint = QLabel(
            "Credentials are encrypted locally with Fernet (data/secret.key) "
            "before saving to SQLite."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#5c7291;")

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Add Camera")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(buttons)

        self._url.setFocus()

    def _toggle_password_echo(self, checked: bool) -> None:
        self._password.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password)

    def _on_accept(self) -> None:
        ok, error = validate_rtsp_url(self._url.text())
        if not ok:
            QMessageBox.warning(self, "Invalid RTSP URL", error)
            self._url.setFocus()
            return
        self.accept()

    def value(self) -> dict[str, str]:
        url = self._url.text().strip()
        name = self._name.text().strip()
        if not name:
            parts = urlsplit(url)
            name = parts.hostname or url
        return {
            "name": name,
            "url": url,
            "username": self._username.text().strip(),
            "password": self._password.text(),
            "transport": str(self._transport.currentData() or "tcp"),
        }
