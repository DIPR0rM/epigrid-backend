import os
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

WARDS_JSON_PATH = os.getenv("EPIGRID_WARDS_JSON", "data/bangladesh_wards.json")
WARDS_DB_PATH = os.getenv("EPIGRID_WARDS_DB", "data/bangladesh_wards.db")

_MEMORY_CACHE: dict[str, Any] = {}


@contextmanager
def _get_conn():
    db_dir = os.path.dirname(WARDS_DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(WARDS_DB_PATH, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ward_registries (
            name TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            item_count INTEGER NOT NULL DEFAULT 0,
            updated_at_utc TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ward_key_index (
            registry_name TEXT NOT NULL,
            key_name TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (registry_name, key_name)
        );
        """
    )


def save_ward_registries(registries: dict[str, Any]) -> dict[str, int]:
    """
    Saves extracted ward registries to BOTH:
    1. data/bangladesh_wards.json (clean UTF-8 source of truth for GitHub)
    2. data/bangladesh_wards.db (indexed SQLite store for fast EC2 runtime reads)
    """
    json_dir = os.path.dirname(WARDS_JSON_PATH)
    if json_dir:
        os.makedirs(json_dir, exist_ok=True)

    with open(WARDS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(registries, f, ensure_ascii=False, separators=(",", ":"))

    now_iso = datetime.now(timezone.utc).isoformat()
    counts: dict[str, int] = {}

    with _get_conn() as conn:
        _init_db(conn)
        for name, data in registries.items():
            raw_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            count = len(data) if isinstance(data, (dict, list)) else 1
            counts[name] = count
            conn.execute(
                """
                INSERT OR REPLACE INTO ward_registries (name, payload_json, item_count, updated_at_utc)
                VALUES (?, ?, ?, ?);
                """,
                (name, raw_json, count, now_iso),
            )
            if isinstance(data, dict):
                conn.execute("DELETE FROM ward_key_index WHERE registry_name = ?;", (name,))
                conn.executemany(
                    "INSERT OR REPLACE INTO ward_key_index (registry_name, key_name, payload_json) VALUES (?, ?, ?);",
                    [
                        (name, str(k), json.dumps(v, ensure_ascii=False, separators=(",", ":")))
                        for k, v in data.items()
                    ],
                )
        conn.commit()

    _MEMORY_CACHE.clear()
    return counts


def _hydrate_db_from_json_if_needed() -> None:
    """Auto-builds SQLite from data/bangladesh_wards.json on fresh deployments or JSON updates."""
    if not os.path.exists(WARDS_JSON_PATH):
        return
    needs_sync = not os.path.exists(WARDS_DB_PATH)
    if not needs_sync:
        try:
            needs_sync = os.path.getmtime(WARDS_JSON_PATH) > os.path.getmtime(WARDS_DB_PATH)
        except OSError:
            needs_sync = True

    if needs_sync:
        with open(WARDS_JSON_PATH, "r", encoding="utf-8") as f:
            all_regs = json.load(f)
        if isinstance(all_regs, dict):
            save_ward_registries(all_regs)


def load_ward_registry(name: str) -> Any:
    """Loads a ward registry from SQLite (with automatic JSON fallback & in-memory caching)."""
    if name in _MEMORY_CACHE:
        return _MEMORY_CACHE[name]

    _hydrate_db_from_json_if_needed()

    if os.path.exists(WARDS_DB_PATH):
        with _get_conn() as conn:
            _init_db(conn)
            row = conn.execute(
                "SELECT payload_json FROM ward_registries WHERE name = ?;",
                (name,),
            ).fetchone()
            if row:
                data = json.loads(row[0])
                _MEMORY_CACHE[name] = data
                return data

    if os.path.exists(WARDS_JSON_PATH):
        with open(WARDS_JSON_PATH, "r", encoding="utf-8") as f:
            all_regs = json.load(f)
        if name in all_regs:
            _MEMORY_CACHE[name] = all_regs[name]
            return all_regs[name]

    raise KeyError(
        f"Ward registry '{name}' not found in {WARDS_DB_PATH} or {WARDS_JSON_PATH}."
    )


def load_single_district_entry(registry_name: str, key_name: str) -> Any:
    """Fast indexed lookup for a single district/key directly from SQLite."""
    _hydrate_db_from_json_if_needed()
    with _get_conn() as conn:
        _init_db(conn)
        row = conn.execute(
            "SELECT payload_json FROM ward_key_index WHERE registry_name = ? AND key_name = ?;",
            (registry_name, key_name),
        ).fetchone()
        return json.loads(row[0]) if row else None
