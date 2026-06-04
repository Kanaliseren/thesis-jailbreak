from __future__ import annotations

from pyrit.memory import CentralMemory, SQLiteMemory


def ensure_pyrit_memory() -> None:
    """Initialise PyRIT central memory backed by an in-process SQLite store."""

    try:
        CentralMemory.get_memory_instance()
        return
    except ValueError:
        pass

    CentralMemory.set_memory_instance(SQLiteMemory(db_path=":memory:"))
