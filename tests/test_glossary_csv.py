from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from babeldoc.glossary import Glossary
from babeldoc.glossary import GlossaryEntry
from babeldoc.rust_writer_service import WriterFileService

_real_path_open = Path.open


class _WindowsTextWriter:
    """Mimics Windows text-mode newline translation on any platform."""

    def __init__(self, file):
        self._file = file

    def write(self, text: str) -> int:
        return self._file.write(text.replace("\n", "\r\n"))

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._file.close()


@contextlib.contextmanager
def _windows_like_open(
    self, mode="r", buffering=-1, encoding=None, errors=None, newline=None
):
    if "w" in mode and newline is None:
        file = _real_path_open(self, "w", encoding=encoding, newline="")
        try:
            yield _WindowsTextWriter(file)
        finally:
            file.close()
    else:
        with _real_path_open(self, mode, buffering, encoding, errors, newline) as file:
            yield file


@pytest.fixture(autouse=True)
def _windows_text_mode(monkeypatch):
    monkeypatch.setattr(Path, "open", _windows_like_open)


def _sample_glossary() -> Glossary:
    return Glossary(
        "auto",
        [
            GlossaryEntry("Jacobian", "雅可比矩阵", "zh-CN"),
            GlossaryEntry("admittance control", "导纳控制", "zh-CN"),
        ],
    )


def test_write_csv_keeps_crlf_records_in_windows_text_mode(tmp_path):
    path = tmp_path / "terms.csv"
    _sample_glossary().write_csv(path)

    data = path.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert data.count(b"\r\n") == 3
    assert b"\r\r\n" not in data
    assert data.decode("utf-8-sig").splitlines() == [
        "source,target,tgt_lng",
        "Jacobian,雅可比矩阵,zh-CN",
        "admittance control,导纳控制,zh-CN",
    ]


def test_writer_service_glossary_hook_has_no_blank_lines_in_windows_text_mode(tmp_path):
    path = tmp_path / "auto.csv"
    glossary = _sample_glossary()
    service = object.__new__(WriterFileService)
    service.glossary_path = path
    service.config = SimpleNamespace(
        shared_context_cross_split_part=SimpleNamespace(
            auto_extracted_glossary=glossary
        )
    )

    assert service.glossary_hook() == str(path)
    data = path.read_bytes()
    assert b"\r\r\n" not in data
    assert data.decode("utf-8-sig").splitlines() == [
        "source,target,tgt_lng",
        "Jacobian,雅可比矩阵,zh-CN",
        "admittance control,导纳控制,zh-CN",
    ]
