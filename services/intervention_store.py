import os
import math
import hmac
import hashlib
import sqlite3
from contextlib import contextmanager
import secrets
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

load_dotenv()

INTERVENTION_DB_PATH = os.getenv("EPIGRID_INTERVENTION_DB", "data/epigrid_interventions.db")

# WHO-aligned vector suppression windows (days) & initial risk attenuation
TREATMENT_PROFILES = {
    "fogging_only": {
        "label_en": "ULV Thermal Fogging (Deltamethrin)",
        "label_bn": "ইউএলভি থার্মাল ফগিং (ডেল্টামেথ্রিন)",
        "base_protection_days": 7,
        "initial_risk_multiplier": 0.35,   # Adult knockdown; eggs/larvae hatch in ~6-8d
        "expiry_risk_multiplier": 0.84,
    },
    "fogging_and_larvicide": {
        "label_en": "Combined Fogging + Larvicide (Deltamethrin + Temephos 50EC)",
        "label_bn": "যৌথ ফগিং ও লার্ভিসাইড (ডেল্টামেথ্রিন + টেমেফস ৫০ইসি)",
        "base_protection_days": 14,
        "initial_risk_multiplier": 0.22,   # Kills flying adults AND aquatic larvae
        "expiry_risk_multiplier": 0.78,
    },
    "larvicide_only": {
        "label_en": "Larvicide Source Dosing (Temephos 50EC)",
        "label_bn": "লার্ভিসাইড প্রয়োগ (টেমেফস ৫০ইসি)",
        "base_protection_days": 10,
        "initial_risk_multiplier": 0.42,   # Stops new cohorts; existing adults persist ~5d
        "expiry_risk_multiplier": 0.85,
    },
}


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Returns geodesic distance in meters between two WGS84 points."""
    r_m = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_m * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def compute_zone_uid(lat: float, lon: float, ward_sector_id: str | None = None) -> str:
    """
    Assigns a permanent, deterministic Zone Identity Number:
    - Municipal wards keep their official ID (e.g., DNCC-W19, DSCC-W50, RCC-W01).
    - Custom GPS areas receive a clean coordinate ID (e.g., GPS-23810-90413).
    """
    if ward_sector_id:
        wid = str(ward_sector_id).strip().upper()
        if wid and not wid.startswith("GPS-"):
            return wid
    lat_code = int(round(abs(float(lat)) * 1000.0))
    lon_code = int(round(abs(float(lon)) * 1000.0))
    return f"GPS-{lat_code:05d}-{lon_code:05d}"


def is_admin_key_configured() -> bool:
    key = (os.getenv("EPIGRID_ADMIN_KEY") or "").strip()
    return len(key) >= 4


def verify_admin_key(provided_key: str | None) -> bool:
    """Constant-time verification against EPIGRID_ADMIN_KEY in .env."""
    expected = (os.getenv("EPIGRID_ADMIN_KEY") or "").strip()
    if not expected or not provided_key:
        return False
    return secrets.compare_digest(str(provided_key).strip(), expected)


@contextmanager
def _get_conn():
    db_dir = os.path.dirname(INTERVENTION_DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(INTERVENTION_DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_intervention_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interventions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                zone_id TEXT NOT NULL,
                zone_name TEXT NOT NULL,
                district_name TEXT DEFAULT 'Bangladesh',
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                radius_m REAL NOT NULL DEFAULT 650.0,
                treatment_type TEXT NOT NULL DEFAULT 'fogging_and_larvicide',
                protection_days INTEGER NOT NULL DEFAULT 14,
                fogged_at_utc TEXT NOT NULL,
                notes TEXT DEFAULT '',
                operator_label TEXT DEFAULT 'Admin_Verified',
                sha256_receipt TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at_utc TEXT NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interv_zone_active ON interventions(zone_id, active);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interv_active_time ON interventions(active, fogged_at_utc);")


def _normalize_treatment_type(raw_type: str | None) -> str:
    t = (raw_type or "fogging_and_larvicide").strip().lower()
    if t in TREATMENT_PROFILES:
        return t
    if "larv" in t and ("fog" in t or "comb" in t or "both" in t):
        return "fogging_and_larvicide"
    if "larv" in t or "temephos" in t:
        return "larvicide_only"
    if "fog" in t or "ulv" in t or "delta" in t:
        return "fogging_only"
    return "fogging_and_larvicide"


def record_zone_intervention(
    zone_id: str,
    zone_name: str,
    lat: float,
    lon: float,
    district_name: str = "Bangladesh",
    radius_m: float = 650.0,
    treatment_type: str = "fogging_and_larvicide",
    protection_days_override: int | None = None,
    days_ago: float = 0.0,
    notes: str = "",
    operator_label: str = "Admin_Verified",
) -> dict:
    """
    Persists an Admin-verified fogging/larvicide record to SQLite, superseding any
    prior active record for the same zone_id and generating a SHA-256 receipt.
    """
    init_intervention_db()
    clean_zone_id = compute_zone_uid(lat, lon, zone_id)
    clean_type = _normalize_treatment_type(treatment_type)
    profile = TREATMENT_PROFILES[clean_type]

    prot_days = (
        max(1, min(30, int(protection_days_override)))
        if protection_days_override is not None
        else int(profile["base_protection_days"])
    )
    now_utc = datetime.now(timezone.utc)
    fogged_dt = now_utc - timedelta(days=max(0.0, float(days_ago)))
    fogged_iso = fogged_dt.isoformat()
    created_iso = now_utc.isoformat()

    seed = f"{clean_zone_id}|{lat:.6f}|{lon:.6f}|{clean_type}|{prot_days}|{fogged_iso}|{operator_label}"
    receipt = hashlib.sha256(seed.encode("utf-8")).hexdigest()

    with _get_conn() as conn:
        # Deactivate older entries for the same zone_id so latest treatment governs
        conn.execute(
            "UPDATE interventions SET active = 0 WHERE zone_id = ? AND active = 1;",
            (clean_zone_id,),
        )
        cur = conn.execute(
            """
            INSERT INTO interventions (
                zone_id, zone_name, district_name, lat, lon, radius_m,
                treatment_type, protection_days, fogged_at_utc, notes,
                operator_label, sha256_receipt, active, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?);
            """,
            (
                clean_zone_id,
                str(zone_name or clean_zone_id).strip(),
                str(district_name or "Bangladesh").strip(),
                round(float(lat), 6),
                round(float(lon), 6),
                round(max(100.0, min(3000.0, float(radius_m))), 1),
                clean_type,
                prot_days,
                fogged_iso,
                str(notes or "").strip()[:300],
                str(operator_label or "Admin_Verified").strip()[:64],
                receipt,
                created_iso,
            ),
        )
        row_id = cur.lastrowid

    return {
        "record_id": row_id,
        "zone_id": clean_zone_id,
        "zone_name": str(zone_name or clean_zone_id).strip(),
        "district_name": str(district_name or "Bangladesh").strip(),
        "coordinates": {"latitude": round(float(lat), 6), "longitude": round(float(lon), 6)},
        "radius_m": round(max(100.0, min(3000.0, float(radius_m))), 1),
        "treatment_type": clean_type,
        "treatment_label_en": profile["label_en"],
        "treatment_label_bn": profile["label_bn"],
        "protection_days": prot_days,
        "fogged_at_utc": fogged_iso,
        "notes": str(notes or "").strip()[:300],
        "operator_label": operator_label,
        "sha256_receipt": receipt,
        "status": "PINK_PROTECTED_ACTIVE",
    }


def clear_zone_intervention(zone_id: str) -> dict:
    """Deactivates a Pink fogging record for a zone_id (Admin undo)."""
    init_intervention_db()
    clean_id = str(zone_id or "").strip().upper()
    with _get_conn() as conn:
        cur = conn.execute(
            "UPDATE interventions SET active = 0 WHERE UPPER(zone_id) = ? AND active = 1;",
            (clean_id,),
        )
        affected = cur.rowcount
    return {
        "zone_id": clean_id,
        "cleared_records": affected,
        "status": "CLEARED_REVERTED_TO_LIVE_SATELLITE" if affected > 0 else "NOT_FOUND",
    }


def clear_all_interventions() -> dict:
    """Admin helper to clear all active Pink fogging records at once."""
    init_intervention_db()
    with _get_conn() as conn:
        cur = conn.execute("UPDATE interventions SET active = 0 WHERE active = 1;")
        affected = cur.rowcount
    return {
        "zone_id": "ALL_ZONES",
        "cleared_records": affected,
        "status": "ALL_CLEARED_REVERTED_TO_LIVE_SATELLITE",
    }


def _evaluate_record_decay(row: sqlite3.Row, post_treatment_rain_mm: float = 0.0) -> dict:
    now_utc = datetime.now(timezone.utc)
    try:
        fogged_dt = datetime.fromisoformat(str(row["fogged_at_utc"]))
        if fogged_dt.tzinfo is None:
            fogged_dt = fogged_dt.replace(tzinfo=timezone.utc)
    except Exception:
        fogged_dt = now_utc

    days_elapsed = max(0.0, (now_utc - fogged_dt).total_seconds() / 86400.0)
    base_days = max(1, int(row["protection_days"]))
    clean_type = _normalize_treatment_type(row["treatment_type"])
    profile = TREATMENT_PROFILES[clean_type]

    # Heavy monsoon rain (>=50mm after treatment) accelerates washout of larvicide/residual barrier
    rain_washout = bool(post_treatment_rain_mm >= 50.0)
    effective_days = max(3.0, base_days * 0.65) if rain_washout else float(base_days)

    is_pink_active = days_elapsed < effective_days
    remaining_days = max(0.0, effective_days - days_elapsed)
    progress = min(1.0, days_elapsed / max(effective_days, 1.0))
    protection_strength_pct = round(max(0.0, (1.0 - progress) * 100.0), 1)

    if is_pink_active:
        r0 = float(profile["initial_risk_multiplier"])
        r1 = float(profile["expiry_risk_multiplier"])
        # Smooth nonlinear recovery curve (strongest protection in first half of window)
        attenuation_factor = round(r0 + (r1 - r0) * (progress ** 1.35), 3)
    else:
        attenuation_factor = 1.0

    days_int = int(round(days_elapsed))
    rem_round = round(remaining_days, 1)
    if is_pink_active:
        day_phrase_en = "today" if days_int == 0 else f"{days_int}d ago"
        day_phrase_bn = "আজ" if days_int == 0 else f"{days_int} দিন আগে"
        status_en = f"FOGGED ({day_phrase_en}) — {rem_round}d protection left"
        status_bn = f"ফগিং সম্পন্ন ({day_phrase_bn}) — আরও {rem_round} দিন সুরক্ষা আছে"
        if rain_washout:
            status_en += " [Heavy Rain Washout Alert]"
            status_bn += " [ভারী বৃষ্টিতে সুরক্ষা কমেছে]"
    else:
        status_en = f"Last fogged {days_int}d ago — protection expired (re-evaluated live)"
        status_bn = f"{days_int} দিন আগে ফগিং হয়েছিল — মেয়াদ শেষ (বর্তমান ঝুঁকি দেখানো হচ্ছে)"

    return {
        "record_id": int(row["id"]),
        "zone_id": row["zone_id"],
        "zone_name": row["zone_name"],
        "district_name": row["district_name"],
        "coordinates": {"latitude": float(row["lat"]), "longitude": float(row["lon"])},
        "radius_m": float(row["radius_m"]),
        "treatment_type": clean_type,
        "treatment_label_en": profile["label_en"],
        "treatment_label_bn": profile["label_bn"],
        "fogged_at_utc": row["fogged_at_utc"],
        "days_since_fogging": round(days_elapsed, 1),
        "base_protection_days": base_days,
        "effective_protection_days": round(effective_days, 1),
        "protection_remaining_days": rem_round,
        "protection_strength_pct": protection_strength_pct,
        "rain_washout_warning": rain_washout,
        "post_treatment_rain_mm": round(float(post_treatment_rain_mm), 1),
        "is_pink_active": is_pink_active,
        "was_previously_fogged": True,
        "risk_attenuation_factor": attenuation_factor,
        "status_label_en": status_en,
        "status_label_bn": status_bn,
        "notes": row["notes"] or "",
        "operator_label": row["operator_label"] or "Admin_Verified",
        "sha256_receipt": row["sha256_receipt"],
    }


def list_active_interventions(include_expired: bool = False, recent_rain_mm: float = 0.0) -> list[dict]:
    """Lists all recorded interventions with live decay & Pink status evaluated."""
    init_intervention_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM interventions WHERE active = 1 ORDER BY fogged_at_utc DESC LIMIT 200;"
        ).fetchall()

    results = []
    for r in rows:
        evaluated = _evaluate_record_decay(r, post_treatment_rain_mm=recent_rain_mm)
        if include_expired or evaluated["is_pink_active"]:
            results.append(evaluated)
    return results


def lookup_zone_intervention(
    lat: float,
    lon: float,
    ward_sector_id: str | None = None,
    post_treatment_rain_mm: float = 0.0,
) -> dict:
    """
    Checks whether a ward or custom GPS coordinate is covered by an active (or recently
    expired) Admin-verified fogging intervention, matching by exact zone_id OR geodesic
    radius (default 650m).
    """
    init_intervention_db()
    zone_uid = compute_zone_uid(lat, lon, ward_sector_id)
    wid_upper = str(ward_sector_id or "").strip().upper()
    # Parent ward ID for single-ward 5-subsector mesh (e.g., DNCC-W19-CORE -> DNCC-W19)
    parent_wid = wid_upper.rsplit("-", 1)[0] if any(wid_upper.endswith(f"-{s}") for s in ("CORE", "NE", "NW", "SE", "SW")) else ""

    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM interventions WHERE active = 1 ORDER BY fogged_at_utc DESC LIMIT 200;"
        ).fetchall()

    best_match = None
    best_dist_m = float("inf")

    is_named_ward = bool(wid_upper) and not wid_upper.startswith("GPS-")
    for r in rows:
        r_zid = str(r["zone_id"]).upper()
        if r_zid in {zone_uid, wid_upper} or (parent_wid and r_zid == parent_wid):
            best_match = r
            best_dist_m = 0.0
            break
        # Prevent one municipal ward's fogging record from bleeding onto a different municipal ward
        if is_named_ward and not r_zid.startswith("GPS-"):
            continue
        dist_m = _haversine_m(lat, lon, float(r["lat"]), float(r["lon"]))
        if dist_m <= float(r["radius_m"]) and dist_m < best_dist_m:
            best_match = r
            best_dist_m = dist_m

    if best_match is None:
        return {
            "zone_uid": zone_uid,
            "is_pink_active": False,
            "was_previously_fogged": False,
            "risk_attenuation_factor": 1.0,
            "days_since_fogging": None,
            "protection_remaining_days": 0.0,
            "protection_strength_pct": 0.0,
            "rain_washout_warning": False,
            "status_label_en": "No active fogging treatment recorded",
            "status_label_bn": "কোনো সাম্প্রতিক ফগিং রেকর্ড নেই",
        }

    evaluated = _evaluate_record_decay(best_match, post_treatment_rain_mm=post_treatment_rain_mm)
    evaluated["zone_uid"] = zone_uid
    evaluated["matched_distance_m"] = round(best_dist_m, 1)
    return evaluated


# Ensure database & tables exist immediately on module import
init_intervention_db()
