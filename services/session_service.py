"""
Layanan manajemen sesi in-memory (tanpa database).
Menyimpan state dokumen sementara menggunakan OrderedDict dengan kebijakan LRU.
"""

from __future__ import annotations

from collections import OrderedDict
import threading

from config import Config


# Penyimpanan sesi sementara di memori (tanpa database)
SESSION_STORE: OrderedDict[str, dict] = OrderedDict()
SESSION_LOCK = threading.Lock()


def save_session(session_id: str, data: dict) -> None:
    """Menyimpan state sesi ke memori dengan batas kapasitas LRU sederhana."""
    with SESSION_LOCK:
        if session_id in SESSION_STORE:
            SESSION_STORE.move_to_end(session_id)
        SESSION_STORE[session_id] = data
        while len(SESSION_STORE) > Config.MAX_SESSIONS:
            SESSION_STORE.popitem(last=False)


def get_session(session_id: str) -> dict | None:
    """Mengambil state sesi dari memori dan memperbarui urutan LRU."""
    if not session_id:
        return None
    with SESSION_LOCK:
        session = SESSION_STORE.get(session_id)
        if session is not None:
            SESSION_STORE.move_to_end(session_id)
        return session
