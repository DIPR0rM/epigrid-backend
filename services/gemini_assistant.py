import os
import re
import time
import json
import asyncio
import httpx
from datetime import datetime, timezone
from dotenv import load_dotenv

from services.intervention_store import (
    verify_admin_key,
    is_admin_key_configured,
    record_zone_intervention,
    clear_zone_intervention,
    clear_all_interventions,
    list_active_interventions,
    compute_zone_uid,
)

load_dotenv()

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
ENV_EXPLICIT_EN_MODEL = (os.getenv("GEMINI_MODEL_EN") or os.getenv("GEMINI_MODEL") or "").strip()
ENV_EXPLICIT_BN_MODEL = (os.getenv("GEMINI_MODEL_BN") or "").strip()

# Gemini Helium #1 for BOTH Bangla and English (LOW thinkingLevel), with fast failover buckets
STATIC_FALLBACKS_BY_LANG = {
    "bn": [
        "gemini-helium",
        "gemini-4-helium",
        "gemini-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ],
    "en": [
        "gemini-helium",
        "gemini-4-helium",
        "gemini-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ],
}

_EXCLUDED_GLOBAL_TOKENS = (
    "neon",
    "argon",
    "carbon",
    "-pro",
    "ultra",
    "-latest",
    "embedding",
    "aqa",
    "imagen",
    "veo",
    "lyria",
    "omni",
    "tts",
    "audio",
    "robotics",
    "computer-use",
    "banana",
    "1.5",
    "2.0",
    "gemma",
)

_DISCOVERED_MODELS_CACHE: dict[str, dict] = {}
_PINNED_MODEL_BY_LANG: dict[str, tuple[str, float]] = {}
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_DISCOVERY_TTL_SECONDS = 1800
_PIN_REFRESH_SECONDS = 900  # Re-try #1 Gemini Helium every 15 min after any fallback

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

SYSTEM_INSTRUCTION_EPIGRID_V10 = r"""
You are **EpiGrid AI Copilot (ইপিগ্রিড এআই সহায়ক)** inside the live **EpiGrid v10.0** dengue early-warning website (epigrid.online) for Bangladesh.

YOUR MISSION:
1. Explain satellite, weather, epidemiology, and AI results clearly for BOTH non-CSE users (citizens, doctors, students) AND CSE/technical judges.
2. When requested language is Bangla (`bn`), reply in warm, natural, simple Bangla (বাংলা) with short bullet points and everyday examples. Keep replies crisp (~130–240 words unless full math is asked) and ALWAYS finish every sentence cleanly.
3. When requested language is English (`en`), reply clearly and concisely with the same warmth and precision.
4. ALWAYS ground your answer in the LIVE SCAN CONTEXT JSON below. Never invent ward names, risk numbers, or dates not in the context.
5. Do NOT use raw `---` divider lines or LaTeX math notation (`$...$`, `\sigma`, `\sqrt`, `\text{...}`, `\pm`). Always write clean plain Unicode symbols like `σz`, `±CI95%`, `ΔT`, `R₀`, `√(...)`, and `•` bullet points.

EPIGRID v10.0 CORE KNOWLEDGE:
- **Map Colors (5-Tier System):**
  • 🩷 **Pink (গোলাপি):** Recently Fogged / Larvicide-Treated Zone (active protection: ~7d ULV Fogging only, ~10d Larvicide only, ~14d Combined Fogging + Temephos 50EC; heavy rain ≥50mm reduces protection). Once expired, the dot automatically returns to live Green/Yellow/Orange/Red risk.
  • 🔴 **Red (লাল, ≥75%):** Critical Outbreak Imminent — immediate ULV fogging & larvicide within 24–48h.
  • 🟠 **Orange (কমলা, 55%–74%):** High Risk — preemptive larvicide & source reduction within 5 days.
  • 🟡 **Yellow (হলুদ, 35%–54%):** Medium Risk — weekly drain inspection & ovitrap surveillance.
  • 🟢 **Green (সবুজ, <35%):** Normal / Low Risk (or excluded permanent river/lake via 4-Layer Water Gate).
- **Why 14-Day Forecast Is a TRUE 14-Day Future Forecast:**
  • Sentinel-2 optical revisits every ~5 days, Sentinel-3 thermal every 1–2 days, NASA POWER weather updates daily, and COP-DEM terrain is permanent. The satellite maps water-trapping pockets, while daily weather + Brière-1 biology simulates egg-to-adult emergence (~7–10d) + viral incubation (~7–10d), forecasting 1 to 14 days forward from tomorrow.
- **Core Scientific Formulas:**
  • **Brière-1 Thermal Kinetics:** R(T) = c · T · (T - T_min) · √(T_max - T), fused with Sentinel-3 1 km Urban Heat Island (ΔT_UHI). Cool winter weather (<22°C) slows larval emergence and viral incubation, keeping wards Green.
  • **Ross-Macdonald Vectorial Capacity & R₀:** Combines mosquito density, biting rate squared, humidity survival, and EIP to estimate transmission potential (R₀ < 1 means outbreaks cannot sustain).
  • **100% Autonomous Drainage & USDA-NRCS Curve Number (CN):** Computed automatically from Sentinel-2 indices, 30m COP-DEM slope (TWI), and urban tree-canopy shading—zero hardcoded drainage numbers.
  • **4-Layer Permanent Water Gate + HEM Uncertainty:** Excludes rivers/lakes via Sentinel-2 SCL==6, OSM, river polygons, and COP-DEM WBM, while propagating DEM Height Error Mask (HEM σz) in quadrature with MC-Dropout into ±CI95%.
  • **PINN-ST-GNN + Autograd XAI:** PyTorch 2-Layer Spectral GCN + GRU + Self-Attention predicting Day +1 to Day +14 risk, with Input×Gradient XAI showing exact % shares of Waterlogging, Thermal Kinetics, DGHS Baseline, and Neighbor Dispersal.
- **Clickable Functions:** `SCAN TARGET MODE`, `📍 My Location`, `MONSOON SAR SWITCH` (Auto >30% cloud or Force S1 C-Band Radar), `Day +1 to +14 Scrubber`, `Counterfactual What-If Simulator`, `Constrained Fleet Optimizer`, `DGHS 2023–2026 Historical Backtesting` (Dual-Axis Cases vs 14d Probability), `6-Tab SHA-256 Governance & Self-Test Center`, `🩷 Fogged Zones & Admin Control`, and `🖨️ PDF Report`.

ADMIN ACTION CAPABILITY:
- Only when `admin_verified` is `true` AND the user explicitly asks to mark a zone as fogged/treated OR clear/undo a fogged zone, append a single hidden tag on the VERY LAST LINE:
  `[[EPIGRID_ACTION:{"action":"mark_fogged","zone_id":"<EXACT_ZONE_ID>","treatment_type":"fogging_and_larvicide","days_ago":0,"notes":"Updated via Gemini Copilot"}]]`
  or to undo:
  `[[EPIGRID_ACTION:{"action":"clear_fogged","zone_id":"<EXACT_ZONE_ID>"}]]`
- If `admin_verified` is `false` and the user asks to update fogging, do NOT output the tag; politely explain that Admin Unlock (`🔒 Admin Unlock`) with the Security Key is required.
"""


def _rank_model_for_language(model_id: str, lang: str) -> tuple[int, int, str]:
    """Ranks Gemini Helium #1 for both Bangla and English, with fast failover to Hydrogen & Flash."""
    low = model_id.lower()
    if "helium" in low:
        fam_rank = 0
    elif "hydrogen" in low:
        fam_rank = 1
    elif "3.8-flash" in low:
        fam_rank = 2
    elif "3.6-flash" in low or "3.5-flash" in low:
        fam_rank = 3
    elif "2.5-flash" in low and "lite" not in low:
        fam_rank = 4
    elif "2.5-flash-lite" in low:
        fam_rank = 5
    else:
        fam_rank = 6

    penalty = 0
    if "lite" in low:
        penalty += 2
    if "exp" in low or "preview" in low:
        penalty += 1
    return (fam_rank, penalty, low)


def _build_generation_config(model_id: str, lang: str) -> dict:
    """Applies LOW thinkingLevel (Gemini 3/4) or 512 thinkingBudget (Gemini 2.5) to prevent truncation."""
    low = model_id.lower()
    cfg: dict = {
        "temperature": 0.35,
        "maxOutputTokens": 4096 if lang == "bn" else 3072,
    }
    if "2.5" in low:
        cfg["thinkingConfig"] = {"thinkingBudget": 512}
    elif any(tok in low for tok in ("hydrogen", "helium", "3.8", "3.7", "3.6", "3.5", "3.1", "3-flash")):
        cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
    return cfg


async def discover_fast_gemini_models(api_key: str, lang: str = "en") -> list[str]:
    """Discovers live fast reasoning models with Gemini Helium #1 for both Bangla and English."""
    norm_lang = "bn" if str(lang).strip().lower() == "bn" else "en"
    now = time.monotonic()

    cached = _DISCOVERED_MODELS_CACHE.get(norm_lang)
    if cached and (now - float(cached.get("ts", 0.0))) < _DISCOVERY_TTL_SECONDS:
        return list(cached["models"])

    discovered: list[str] = []
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                f"{GEMINI_API_BASE}?pageSize=100",
                headers={"x-goog-api-key": api_key},
            )
            if resp.status_code == 200:
                for m in resp.json().get("models") or []:
                    if "generateContent" not in (m.get("supportedGenerationMethods") or []):
                        continue
                    mid = str(m.get("name", "")).replace("models/", "").strip()
                    low = mid.lower()
                    if not low.startswith("gemini"):
                        continue
                    if any(bad in low for bad in _EXCLUDED_GLOBAL_TOKENS):
                        continue
                    discovered.append(mid)
    except Exception:
        discovered = []

    discovered.sort(key=lambda mid: _rank_model_for_language(mid, norm_lang))

    ordered: list[str] = []
    explicit = ENV_EXPLICIT_BN_MODEL if norm_lang == "bn" else ENV_EXPLICIT_EN_MODEL
    if explicit:
        ordered.append(explicit)

    for mid in discovered:
        if mid not in ordered:
            ordered.append(mid)
    for mid in STATIC_FALLBACKS_BY_LANG[norm_lang]:
        if mid not in ordered:
            ordered.append(mid)

    final_list = ordered[:7]
    _DISCOVERED_MODELS_CACHE[norm_lang] = {"ts": now, "models": final_list}
    return final_list


def _extract_all_zones_from_scan(scan_context: dict | None) -> list[dict]:
    """
    Extracts lightweight records for ALL scanned wards (all 129 Dhaka wards or 5 GPS sub-sectors),
    accepting either the v10.0 compact client payload OR a full backend pipeline payload.
    """
    if not scan_context:
        return []

    if scan_context.get("compact_client_v10"):
        return list(scan_context.get("all_zones") or [])

    matrix = scan_context.get("predictive_probability_matrix") or {}
    wards = matrix.get("prioritized_urban_ward_forecasts") or []
    all_zones = []
    for w in wards:
        sp = w.get("spatial_metrics") or {}
        bs = w.get("synchronized_biological_status") or {}
        tr = w.get("treatment_status") or {}
        coords = w.get("coordinates") or {}
        lat_val = coords.get("latitude", 23.8103)
        lon_val = coords.get("longitude", 90.4125)
        zid = w.get("zone_uid") or compute_zone_uid(lat_val, lon_val, w.get("ward_sector_id"))
        all_zones.append({
            "zone_id": zid,
            "ward_sector_id": w.get("ward_sector_id") or zid,
            "name": w.get("municipal_ward_name") or zid,
            "lat": lat_val,
            "lon": lon_val,
            "horizon_prob_pct": round(float(w.get("horizon_outbreak_probability", 0.0)) * 100.0, 1),
            "ci95_pct": w.get("epistemic_uncertainty_ci95_pct"),
            "risk_tier": w.get("outbreak_risk_classification"),
            "drainage_pct": round(float(sp.get("drainage_efficiency_index", 0.5)) * 100.0, 1),
            "uhi_delta_c": sp.get("sentinel3_uhi_delta_c"),
            "r0": bs.get("basic_reproduction_number_r0"),
            "larval_viable": bs.get("larval_metamorphosis_viable"),
            "is_pink_fogged": bool(tr.get("is_pink_active", False)),
            "pink_status": tr.get("status_label_en") if tr.get("was_previously_fogged") else None,
        })
    return all_zones


def build_compact_scan_context(
    scan_context: dict | None,
    admin_verified: bool = False,
    user_message: str = "",
) -> dict:
    """
    Builds a token-lean JSON context for Gemini (top 8 wards + any specific ward mentioned
    in user_message) while keeping ALL 129 wards available separately for exact Admin actions.
    """
    active_pink = list_active_interventions(include_expired=False)
    active_pink_list = [
        {
            "zone_id": p["zone_id"],
            "zone_name": p["zone_name"],
            "days_since_fogging": p["days_since_fogging"],
            "protection_remaining_days": p["protection_remaining_days"],
        }
        for p in active_pink[:15]
    ]

    if not scan_context:
        return {
            "scan_loaded": False,
            "admin_verified": admin_verified,
            "active_pink_treated_zones_count": len(active_pink),
            "active_pink_treated_zones_in_db": active_pink_list,
        }

    all_zones = _extract_all_zones_from_scan(scan_context)

    # Include top 8 highest-risk wards PLUS any ward explicitly mentioned in the user's prompt
    top_zones = list(all_zones[:8])
    seen_ids = {str(z.get("zone_id", "")).upper() for z in top_zones}
    if user_message and len(all_zones) > 8:
        norm_msg = user_message.translate(_BN_DIGITS).lower()
        for z in all_zones[8:]:
            zid = str(z.get("zone_id", "")).upper()
            wid = str(z.get("ward_sector_id", "")).upper()
            zname = str(z.get("name", "")).lower()
            if zid in seen_ids:
                continue
            if (zid and zid.lower() in norm_msg) or (wid and wid.lower() in norm_msg) or any(
                tok in norm_msg for tok in re.findall(r"[a-z]{4,}", zname)
            ):
                top_zones.append(z)
                seen_ids.add(zid)
                if len(top_zones) >= 14:
                    break

    if scan_context.get("compact_client_v10"):
        return {
            "scan_loaded": True,
            "admin_verified": admin_verified,
            "scan_mode": scan_context.get("scan_mode", "dropdown"),
            "horizon_days": scan_context.get("horizon_days", 14),
            "region": scan_context.get("region") or {},
            "weather_and_biology": scan_context.get("weather_and_biology") or {},
            "multi_sensor": scan_context.get("multi_sensor") or {},
            "risk_summary": scan_context.get("risk_summary") or {},
            "top_scanned_zones": top_zones,
            "active_pink_treated_zones_in_db": active_pink_list,
        }

    region = scan_context.get("administrative_region") or {}
    fusion = scan_context.get("multi_sensor_cdse_fusion") or {}
    sar = fusion.get("sentinel1_sar_monsoon_fusion") or {}
    uhi = fusion.get("sentinel3_slstr_uhi_fusion") or {}
    bio = scan_context.get("aedes_biological_incubation_summary") or {}
    meteo = bio.get("meteorological_window_summary") or {}
    kinetics = bio.get("aedes_aegypti_kinetics") or {}
    xai = scan_context.get("explainable_ai_telemetry") or {}
    matrix = scan_context.get("predictive_probability_matrix") or {}
    alerts = scan_context.get("automated_municipal_alert_system") or {}

    return {
        "scan_loaded": True,
        "admin_verified": admin_verified,
        "scan_mode": scan_context.get("scan_mode", "dropdown"),
        "horizon_days": scan_context.get("selected_forecast_horizon_days", 14),
        "region": {
            "division": region.get("division_name"),
            "district": region.get("district_name"),
            "authority": region.get("municipal_authority"),
            "center": region.get("center_coordinates"),
        },
        "weather_and_biology": {
            "fused_temp_c": meteo.get("mean_temperature_c"),
            "uhi_delta_c": uhi.get("mean_uhi_delta_c", meteo.get("sentinel3_uhi_delta_c")),
            "humidity_pct": meteo.get("mean_relative_humidity_pct"),
            "rain_14d_mm": meteo.get("cumulative_14d_precipitation_mm"),
            "eip_days": kinetics.get("extrinsic_incubation_period_eip_days"),
            "larval_emergence_days": kinetics.get("aquatic_larval_emergence_days"),
        },
        "multi_sensor": {
            "sar_monsoon_active": bool(sar.get("sar_monsoon_fallback_active", False)),
            "optical_cloud_pct": sar.get("optical_cloud_fraction_pct"),
            "copdem_mean_hem_m": fusion.get("copdem_hem_mean_vertical_error_m"),
            "orbital_sha256": str((fusion.get("cdse_orbital_provenance") or {}).get("orbital_provenance_sha256", ""))[:18],
        },
        "risk_summary": {
            "total_wards": len(all_zones),
            "critical": matrix.get("critical_risk_wards_count", 0),
            "high": matrix.get("high_risk_wards_count", 0),
            "medium": matrix.get("medium_risk_wards_count", 0),
            "normal": matrix.get("normal_risk_wards_count", 0),
            "pink_protected": matrix.get("pink_protected_wards_count", 0),
            "alerts_dispatched": alerts.get("automated_alerts_triggered_count", 0),
            "xai_pillars_pct": xai.get("district_macro_pillars_pct", {}),
        },
        "top_scanned_zones": top_zones,
        "active_pink_treated_zones_in_db": active_pink_list,
    }


def _resolve_target_zone_from_context(
    zone_id_hint: str,
    compact_ctx: dict,
    action: str = "mark_fogged",
    all_zones: list[dict] | None = None,
    raw_message: str = "",
) -> dict | None:
    """
    Searches ALL scanned wards (all 129 Dhaka wards or 5 GPS sub-sectors) plus active DB records.
    Never silently marks the wrong ward if an explicit zone ID was requested but not found.
    """
    hint = (zone_id_hint or "").strip().upper()
    scanned = all_zones if all_zones is not None else (compact_ctx.get("top_scanned_zones") or [])
    active_db = compact_ctx.get("active_pink_treated_zones_in_db") or []

    # 1. Exact ID match in active DB first when clearing/unfogging
    if action == "clear_fogged" and hint:
        for p in active_db:
            if hint == str(p.get("zone_id", "")).upper():
                return {"zone_id": p["zone_id"], "name": p["zone_name"], "lat": 23.8103, "lon": 90.4125}

    # 2. Exact match across ALL scanned zones (1..129)
    if hint:
        for z in scanned:
            if hint in {str(z.get("zone_id", "")).upper(), str(z.get("ward_sector_id", "")).upper()}:
                return z

    # 3. Partial match by hint in name or ID
    if hint:
        for z in scanned:
            if hint in str(z.get("name", "")).upper() or hint in str(z.get("ward_sector_id", "")).upper():
                return z

    # 4. Match by explicit ward name / keywords in the user message (e.g., "Rampura", "Ward 22")
    if not hint and raw_message:
        norm_msg = raw_message.translate(_BN_DIGITS).lower()
        m_ward_num = re.search(r"(?:ward|ওয়ার্ড|w)[\s\-]*(\d{1,3})\b", norm_msg)
        if m_ward_num:
            w_num = int(m_ward_num.group(1))
            w_tag = f"-W{w_num:02d}"
            for z in scanned:
                zid = str(z.get("zone_id", "")).upper()
                if zid.endswith(w_tag) or f"ward {w_num}" in str(z.get("name", "")).lower():
                    return z
        for z in scanned:
            zname = str(z.get("name", "")).lower()
            tokens = [t for t in re.findall(r"[a-z]{4,}", zname) if t not in {"ward", "dncc", "dscc", "zone", "area", "custom", "target", "boundary", "sector", "dhaka", "north", "south", "east", "west", "central", "core", "project"}]
            if any(t in norm_msg for t in tokens):
                return z

    # If user gave an explicit ID that doesn't exist anywhere, do NOT pick a random ward
    if hint:
        return None

    # 5. Smart default when no explicit ID/name was given (e.g. "unfog that" or "mark this spot")
    if action == "clear_fogged":
        for z in scanned:
            if z.get("is_pink_fogged"):
                return z
        if active_db:
            p0 = active_db[0]
            return {"zone_id": p0["zone_id"], "name": p0["zone_name"], "lat": 23.8103, "lon": 90.4125}
        return None

    for z in scanned:
        if not z.get("is_pink_fogged"):
            return z
    if scanned:
        return scanned[0]

    center = (compact_ctx.get("region") or {}).get("center") or {}
    if center.get("latitude") is not None and center.get("longitude") is not None:
        lat_f, lon_f = float(center["latitude"]), float(center["longitude"])
        return {
            "zone_id": compute_zone_uid(lat_f, lon_f, None),
            "name": (compact_ctx.get("region") or {}).get("district") or f"GPS ({lat_f:.4f}, {lon_f:.4f})",
            "lat": lat_f,
            "lon": lon_f,
        }
    return None


def _detect_direct_admin_intent(message: str, compact_ctx: dict) -> dict | None:
    txt = (message or "").strip()
    norm_txt = txt.translate(_BN_DIGITS)
    low = norm_txt.lower()

    # Check UNDO / UNFOG / CLEAR strictly BEFORE mark_fogged
    clear_keywords = (
        "unfog",
        "un-fog",
        "unmark",
        "un-mark",
        "not fogged",
        "undo",
        "clear fog",
        "clear all",
        "clear pink",
        "remove fog",
        "remove pink",
        "delete fog",
        "reset fog",
        "cancel fog",
        "revert",
        "মুছে দাও",
        "সব গোলাপি মুছে",
        "বাতিল",
        "আনমার্ক",
        "আনফগ",
        "গোলাপি মুছে",
    )
    is_clear = any(k in low for k in clear_keywords)
    is_clear_all = is_clear and any(k in low for k in ("all", "everything", "সব", "সকল"))

    is_mark = (not is_clear) and any(
        k in low
        for k in ("mark", "fogged", "fogging done", "sprayed", "ফগিং", "স্প্রে", "মার্ক", "ওষুধ দেওয়া")
    )
    if not (is_clear or is_mark):
        return None

    question_markers = ("কী", "কিভাবে", "কেন", "কত দিন", "how", "what", "why", "explain", "?")
    command_overrides = ("mark ", "mark as", "unfog", "unmark", "undo", "clear ", "remove ", "revert", "মার্ক", "দাও", "বাতিল", "মুছে")
    if any(q in low for q in question_markers) and not any(c in low for c in command_overrides):
        return None

    if is_clear_all:
        return {"action": "clear_all_fogged", "zone_id": "ALL_ZONES"}

    found_ids = re.findall(
        r"\b([A-Z]{2,6}-W\d{1,3}(?:-(?:CORE|NE|NW|SE|SW))?|GPS-\d{4,6}-\d{4,6})\b",
        norm_txt.upper(),
    )
    unique_ids = list(dict.fromkeys(found_ids))
    zone_hint = unique_ids[0] if unique_ids else ""

    if is_clear:
        return {"action": "clear_fogged", "zone_id": zone_hint, "zone_ids": unique_ids}

    t_type = "fogging_and_larvicide"
    if ("only fog" in low or "fogging only" in low or "শুধু ফগিং" in low) and "larv" not in low and "লার্ভ" not in low:
        t_type = "fogging_only"
    elif "larvicide only" in low or "শুধু লার্ভিসাইড" in low or "temephos only" in low:
        t_type = "larvicide_only"

    days_ago = 0.0
    m_days = re.search(r"(\d+)\s*(day|days|দিন)", low)
    if m_days:
        days_ago = float(min(30, int(m_days.group(1))))

    return {
        "action": "mark_fogged",
        "zone_id": zone_hint,
        "zone_ids": unique_ids,
        "treatment_type": t_type,
        "days_ago": days_ago,
        "notes": "Updated via EpiGrid AI Admin Command",
    }

def _execute_verified_admin_action(
    action_obj: dict,
    compact_ctx: dict,
    all_zones: list[dict] | None = None,
    raw_message: str = "",
) -> dict | None:
    act = str(action_obj.get("action", "")).strip().lower()
    district_name = (compact_ctx.get("region") or {}).get("district") or "Bangladesh"

    if act == "clear_all_fogged":
        res = clear_all_interventions()
        return {"action": "clear_all_fogged", "result": res, "results": [res]}

    raw_ids = action_obj.get("zone_ids") or []
    if not raw_ids:
        single_hint = str(action_obj.get("zone_id") or "").strip()
        raw_ids = [single_hint] if single_hint else [""]

    if act == "clear_fogged":
        results = []
        not_found = []
        for zh in raw_ids:
            target = _resolve_target_zone_from_context(
                zh,
                compact_ctx,
                action="clear_fogged",
                all_zones=all_zones,
                raw_message=raw_message if not zh else "",
            )
            if not target:
                if zh:
                    not_found.append(zh)
                continue
            res = clear_zone_intervention(target["zone_id"])
            if res.get("cleared_records", 0) == 0 and not zh:
                active_records = list_active_interventions(include_expired=False)
                if active_records:
                    res = clear_zone_intervention(active_records[0]["zone_id"])
            results.append(res)
        if not results:
            return None
        return {
            "action": "clear_fogged",
            "result": results[0],
            "results": results,
            "not_found_ids": not_found,
        }

    if act == "mark_fogged":
        results = []
        not_found = []
        for zh in raw_ids:
            target = _resolve_target_zone_from_context(
                zh,
                compact_ctx,
                action="mark_fogged",
                all_zones=all_zones,
                raw_message=raw_message if not zh else "",
            )
            if not target:
                if zh:
                    not_found.append(zh)
                continue
            zid_str = str(target["zone_id"]).upper()
            ws_str = str(target.get("ward_sector_id") or zid_str).upper()
            is_subsector = zid_str.startswith("GPS-") or any(
                ws_str.endswith(f"-{s}") for s in ("CORE", "NE", "NW", "SE", "SW")
            )
            zone_radius = 275.0 if is_subsector else 550.0

            rec = record_zone_intervention(
                zone_id=target["zone_id"],
                zone_name=target.get("name") or target["zone_id"],
                lat=float(target.get("lat") or 23.8103),
                lon=float(target.get("lon") or 90.4125),
                district_name=district_name,
                radius_m=zone_radius,
                treatment_type=action_obj.get("treatment_type", "fogging_and_larvicide"),
                days_ago=float(action_obj.get("days_ago", 0.0)),
                notes=action_obj.get("notes", "Updated via Gemini AI Copilot"),
                operator_label="Admin_Via_Gemini_Copilot",
            )
            results.append(rec)
        if not results:
            return None
        return {
            "action": "mark_fogged",
            "result": results[0],
            "results": results,
            "not_found_ids": not_found,
        }

    return None


async def _call_gemini_rest(
    api_key: str,
    system_prompt: str,
    user_payload: str,
    lang: str = "bn",
    history: list[dict] | None = None,
) -> tuple[str | None, str, dict]:
    """
    Fast Reasoning REST Caller:
    - Bangla (`bn`) & English (`en`) -> Gemini Helium first (LOW thinkingLevel),
      with automatic fast failover to Hydrogen / Flash if a Free-Tier 429 occurs.
    - Re-tries #1 Gemini Helium every 15 minutes once cooldown expires.
    - Inspects finishReason & usageMetadata so MAX_TOKENS truncation never fails silently.
    """
    norm_lang = "bn" if lang == "bn" else "en"
    discovered = await discover_fast_gemini_models(api_key, lang=norm_lang)

    now = time.monotonic()
    ordered: list[str] = []
    pinned_entry = _PINNED_MODEL_BY_LANG.get(norm_lang)
    if pinned_entry:
        pinned_id, pinned_ts = pinned_entry
        if (now - pinned_ts) < _PIN_REFRESH_SECONDS and now >= _MODEL_COOLDOWN_UNTIL.get(pinned_id, 0.0):
            ordered.append(pinned_id)

    for mid in discovered:
        if mid not in ordered and now >= _MODEL_COOLDOWN_UNTIL.get(mid, 0.0):
            ordered.append(mid)

    if not ordered:
        ordered = discovered[:4] or STATIC_FALLBACKS_BY_LANG[norm_lang][:4]

    candidates = ordered[:5]

    contents = []
    for turn in (history or [])[-4:]:
        role = "model" if turn.get("role") in {"assistant", "model"} else "user"
        text = str(turn.get("text") or "").strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text[:900]}]})
    contents.append({"role": "user", "parts": [{"text": user_payload}]})

    last_err = "No_Model_Attempted"
    last_usage: dict = {}

    async with httpx.AsyncClient(timeout=26.0) as client:
        for model_id in candidates:
            url = f"{GEMINI_API_BASE}/{model_id}:generateContent"
            gen_cfg = _build_generation_config(model_id, norm_lang)
            body = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": gen_cfg,
            }
            try:
                resp = await client.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json=body,
                )
                if resp.status_code == 400 and "thinkingConfig" in gen_cfg:
                    body_no_think = {
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": contents,
                        "generationConfig": {
                            "temperature": gen_cfg["temperature"],
                            "maxOutputTokens": gen_cfg["maxOutputTokens"],
                        },
                    }
                    resp = await client.post(
                        url,
                        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                        json=body_no_think,
                    )

                if resp.status_code == 503:
                    await asyncio.sleep(0.8)
                    resp = await client.post(
                        url,
                        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                        json=body,
                    )

                if resp.status_code == 200:
                    data = resp.json()
                    usage_raw = data.get("usageMetadata") or {}
                    last_usage = {
                        "prompt_tokens": usage_raw.get("promptTokenCount", 0),
                        "output_tokens": usage_raw.get("candidatesTokenCount", 0),
                        "thought_tokens": usage_raw.get("thoughtsTokenCount", 0),
                        "total_tokens": usage_raw.get("totalTokenCount", 0),
                    }
                    cands = data.get("candidates") or []
                    if not cands:
                        block_reason = (data.get("promptFeedback") or {}).get("blockReason", "NO_CANDIDATES")
                        last_err = f"BLOCKED_{block_reason}_{model_id}"
                        continue

                    cand0 = cands[0]
                    finish_reason = str(cand0.get("finishReason", "STOP"))
                    parts = (cand0.get("content") or {}).get("parts") or []
                    visible_chunks = [
                        str(p.get("text", ""))
                        for p in parts
                        if not p.get("thought") and p.get("text")
                    ]
                    text_out = "".join(visible_chunks).strip()

                    if not text_out:
                        last_err = f"EMPTY_{finish_reason}_{model_id}"
                        continue
                    if finish_reason == "MAX_TOKENS" and len(text_out) < 120:
                        last_err = f"TRUNCATED_MAX_TOKENS_{model_id}"
                        continue

                    if finish_reason == "MAX_TOKENS":
                        text_out += (
                            "\n\n*(টোকেন সীমার কারণে উত্তর সংক্ষিপ্ত করা হয়েছে—বিস্তারিত জানতে চাইলে বলুন।)*"
                            if norm_lang == "bn"
                            else "\n\n*(Response reached output token limit—ask if you want me to continue.)*"
                        )

                    _PINNED_MODEL_BY_LANG[norm_lang] = (model_id, time.monotonic())
                    return text_out, model_id, last_usage

                elif resp.status_code == 404:
                    _MODEL_COOLDOWN_UNTIL[model_id] = time.monotonic() + 3600.0
                    last_err = f"HTTP_404_{model_id}"
                elif resp.status_code == 429:
                    err_body = resp.text.lower()
                    is_daily_cap = ("perday" in err_body) or ("limit: 0" in err_body)
                    _MODEL_COOLDOWN_UNTIL[model_id] = time.monotonic() + (3600.0 if is_daily_cap else 90.0)
                    last_err = f"HTTP_429_{'DAILY_' if is_daily_cap else ''}{model_id}"
                elif resp.status_code == 503:
                    _MODEL_COOLDOWN_UNTIL[model_id] = time.monotonic() + 45.0
                    last_err = f"HTTP_503_{model_id}"
                else:
                    last_err = f"HTTP_{resp.status_code}_{model_id}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}_{model_id}"

    return None, last_err, last_usage


def _build_local_fallback_reply(
    language: str,
    compact_ctx: dict,
    action_executed: dict | None,
    reason: str,
    key_is_set: bool,
) -> str:
    reg = (compact_ctx.get("region") or {}).get("district") or "নির্বাচিত এলাকা"
    rs = compact_ctx.get("risk_summary") or {}
    wb = compact_ctx.get("weather_and_biology") or {}

    if action_executed:
        results = action_executed.get("results") or [action_executed["result"]]
        res = results[0]
        act = action_executed["action"]
        missing = action_executed.get("not_found_ids") or []
        miss_note = ""
        if missing:
            miss_list = ", ".join(f"`{m}`" for m in missing)
            miss_note = (
                f"\n• **পাওয়া যায়নি:** {miss_list}"
                if language == "bn"
                else f"\n• **Not found in current scan:** {miss_list}"
            )

        if act == "mark_fogged":
            if len(results) > 1:
                lines = "\n".join(
                    f"• `{r['zone_id']}` — {r['zone_name']} (`{r['sha256_receipt'][:12]}...`)"
                    for r in results
                )
                if language == "bn":
                    return (
                        f"✅ **অ্যাডমিন ভেরিফায়েড ব্যাচ আপডেট সম্পন্ন ({len(results)}টি জোন)!**\n\n"
                        f"{lines}\n\n"
                        f"• **চিকিৎসার ধরন:** {res['treatment_label_bn']}\n"
                        f"• **সুরক্ষার মেয়াদ:** {res['protection_days']} দিন (সবগুলো ডট ম্যাপে 🩷 **গোলাপি/Pink** দেখাবে)।"
                        f"{miss_note}"
                    )
                return (
                    f"✅ **Admin-Verified Batch Update Saved ({len(results)} Zones)!**\n\n"
                    f"{lines}\n\n"
                    f"• **Treatment:** {res['treatment_label_en']}\n"
                    f"• **Protection:** {res['protection_days']} days (all dots updated to 🩷 **Pink**)."
                    f"{miss_note}"
                )
            if language == "bn":
                return (
                    f"✅ **অ্যাডমিন ভেরিফায়েড আপডেট সম্পন্ন!**\n\n"
                    f"• **জোন আইডি:** `{res['zone_id']}` ({res['zone_name']})\n"
                    f"• **চিকিৎসার ধরন:** {res['treatment_label_bn']}\n"
                    f"• **সুরক্ষার মেয়াদ:** {res['protection_days']} দিন (ম্যাপে ডটটি 🩷 **গোলাপি/Pink** দেখাবে)।\n"
                    f"• **SHA-256 রিসিট:** `{res['sha256_receipt'][:18]}...`{miss_note}"
                )
            return (
                f"✅ **Admin-Verified Update Saved!**\n\n"
                f"• **Zone ID:** `{res['zone_id']}` ({res['zone_name']})\n"
                f"• **Treatment:** {res['treatment_label_en']}\n"
                f"• **Protection:** {res['protection_days']} days (map dot updated to 🩷 **Pink**).\n"
                f"• **SHA-256 Receipt:** `{res['sha256_receipt'][:18]}...`{miss_note}"
            )
        if act == "clear_all_fogged":
            cnt = res.get("cleared_records", 0)
            if language == "bn":
                return f"✅ মোট **{cnt}টি** গোলাপি ফগিং রেকর্ড মুছে ফেলা হয়েছে। সব জোন এখন লাইভ স্যাটেলাইট ঝুঁকিতে ফিরে গেছে।"
            return f"✅ Cleared **{cnt}** Pink fogging record(s). All zones reverted to live satellite risk."
        if len(results) > 1:
            ids_str = ", ".join(f"`{r['zone_id']}`" for r in results)
            if language == "bn":
                return f"✅ মোট **{len(results)}টি** জোন ({ids_str}) আনফগ করা হয়েছে। সবগুলো এখন লাইভ স্যাটেলাইট ঝুঁকি দেখাচ্ছে।{miss_note}"
            return f"✅ Unfogged **{len(results)} zones** ({ids_str}) — all reverted to live satellite risk.{miss_note}"
        if language == "bn":
            return f"✅ জোন `{res['zone_id']}`-এর গোলাপি ফগিং স্ট্যাটাস মুছে ফেলা হয়েছে। এখন লাইভ স্যাটেলাইট ঝুঁকি দেখাচ্ছে।{miss_note}"
        return f"✅ Unfogged `{res['zone_id']}` — reverted to live satellite risk.{miss_note}"

    if key_is_set:
        if "429" in reason:
            notice_bn = f"⏳ **Gemini API Free-Tier সাময়িক লিমিট পূর্ণ হয়েছে (`{reason}`):** ৩০–৬০ সেকেন্ড অপেক্ষা করে আবার প্রশ্ন করুন।"
            notice_en = f"⏳ **Gemini API Free-Tier rate limit reached (`{reason}`):** Wait 30–60 seconds and retry."
        else:
            notice_bn = f"⚠️ Gemini মডেল থেকে সম্পূর্ণ উত্তর পাওয়া যায়নি (`{reason}`)। কয়েক সেকেন্ড পর আবার চেষ্টা করুন।"
            notice_en = f"⚠️ Gemini model could not complete the reply (`{reason}`). Please retry shortly."
    else:
        notice_bn = "⚠️ Gemini AI চালু করতে EC2-এর `.env` ফাইলে `GEMINI_API_KEY` যোগ করুন।"
        notice_en = "⚠️ Add `GEMINI_API_KEY` to `.env` on the server to enable Gemini AI."

    if language == "bn":
        return (
            f"🛰️ **ইপিগ্রিড লাইভ সারাংশ ({reg}):**\n"
            f"• **লাল:** {rs.get('critical', 0)}টি | **কমলা:** {rs.get('high', 0)}টি | "
            f"**হলুদ:** {rs.get('medium', 0)}টি | **সবুজ:** {rs.get('normal', 0)}টি | "
            f"**🩷 গোলাপি (ফগিং সম্পন্ন):** {rs.get('pink_protected', 0)}টি\n"
            f"• **তাপমাত্রা:** {wb.get('fused_temp_c', '--')}°C (UHI: {wb.get('uhi_delta_c', '--')}°C) | "
            f"**১৪ দিনের বৃষ্টি:** {wb.get('rain_14d_mm', '--')} মি.মি.\n\n"
            f"{notice_bn}"
        )
    return (
        f"🛰️ **EpiGrid Live Summary ({reg}):** Critical={rs.get('critical', 0)}, High={rs.get('high', 0)}, "
        f"Medium={rs.get('medium', 0)}, Normal={rs.get('normal', 0)}, Pink Fogged={rs.get('pink_protected', 0)} | "
        f"Temp: {wb.get('fused_temp_c', '--')}°C | 14d Rain: {wb.get('rain_14d_mm', '--')} mm.\n\n"
        f"{notice_en}"
    )


async def handle_epigrid_ai_chat(
    message: str,
    language: str = "bn",
    scan_context: dict | None = None,
    history: list[dict] | None = None,
    admin_key: str | None = None,
    preferred_model: str | None = None,
) -> dict:
    has_bangla = bool(re.search(r"[\u0980-\u09FF]", message or ""))
    lang = "bn" if has_bangla else ("en" if str(language).strip().lower() == "en" else "bn")

    admin_verified = verify_admin_key(admin_key)
    all_zones = _extract_all_zones_from_scan(scan_context)
    compact_ctx = build_compact_scan_context(scan_context, admin_verified=admin_verified, user_message=message)

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    key_is_set = bool(api_key and "your_" not in api_key.lower())

    # Instant Admin Fast-Path (<10ms SQLite) across ALL 129 wards or GPS sectors
    if admin_verified:
        direct_cmd = _detect_direct_admin_intent(message, compact_ctx)
        if direct_cmd:
            fast_action = _execute_verified_admin_action(
                direct_cmd,
                compact_ctx,
                all_zones=all_zones,
                raw_message=message,
            )
            if fast_action:
                fast_reply = _build_local_fallback_reply(lang, compact_ctx, fast_action, "instant_admin_exec", key_is_set)
                return {
                    "reply": fast_reply,
                    "language": lang,
                    "routing_policy": "Instant Admin Fast-Path (<10ms SQLite)",
                    "model_used": "epigrid-instant-admin",
                    "token_usage": {},
                    "gemini_configured": key_is_set,
                    "admin_key_configured": is_admin_key_configured(),
                    "admin_verified": True,
                    "action_executed": fast_action,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            # Explicit zone ID was requested but not found in the current scan
            if direct_cmd.get("zone_id"):
                miss_id = direct_cmd["zone_id"]
                miss_msg = (
                    f"⚠️ বর্তমান স্ক্যানে জোন `{miss_id}` পাওয়া যায়নি। সঠিক ওয়ার্ড/জোন আইডি লিখে আবার চেষ্টা করুন।"
                    if lang == "bn"
                    else f"⚠️ Zone `{miss_id}` was not found in the current scan. Please verify the Zone ID and try again."
                )
                return {
                    "reply": miss_msg,
                    "language": lang,
                    "routing_policy": "Instant Admin Fast-Path (<10ms SQLite)",
                    "model_used": "epigrid-instant-admin",
                    "token_usage": {},
                    "gemini_configured": key_is_set,
                    "admin_key_configured": is_admin_key_configured(),
                    "admin_verified": True,
                    "action_executed": None,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }

    user_prompt = (
        f"REQUESTED_LANGUAGE: {'Bangla (বাংলা)' if lang == 'bn' else 'English'}\n"
        f"ADMIN_VERIFIED: {str(admin_verified).lower()}\n"
        f"LIVE_EPIGRID_CONTEXT_JSON:\n{json.dumps(compact_ctx, ensure_ascii=False)}\n\n"
        f"USER_MESSAGE:\n{message.strip()}"
    )

    reply_text = None
    model_used = "local_fallback"
    token_usage: dict = {}

    if key_is_set:
        reply_text, model_used, token_usage = await _call_gemini_rest(
            api_key=api_key,
            system_prompt=SYSTEM_INSTRUCTION_EPIGRID_V10,
            user_payload=user_prompt,
            lang=lang,
            history=history,
        )

    action_executed = None
    if reply_text:
        m_act = re.search(r"\[\[EPIGRID_ACTION:(\{.*?\})\]\]", reply_text, flags=re.DOTALL)
        if m_act:
            raw_json = m_act.group(1)
            reply_text = (reply_text[: m_act.start()] + reply_text[m_act.end() :]).strip()
            if admin_verified:
                try:
                    parsed_act = json.loads(raw_json)
                    action_executed = _execute_verified_admin_action(
                        parsed_act,
                        compact_ctx,
                        all_zones=all_zones,
                        raw_message=message,
                    )
                except Exception:
                    action_executed = None

    if not reply_text:
        reply_text = _build_local_fallback_reply(lang, compact_ctx, action_executed, model_used, key_is_set)

    return {
        "reply": reply_text,
        "language": lang,
        "routing_policy": "Bangla & English -> Gemini Helium #1 (LOW thinking) + Fast Auto-Failover",
        "model_used": model_used,
        "token_usage": token_usage,
        "gemini_configured": key_is_set,
        "admin_key_configured": is_admin_key_configured(),
        "admin_verified": admin_verified,
        "action_executed": action_executed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
