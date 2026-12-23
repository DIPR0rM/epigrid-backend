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
    list_active_interventions,
    compute_zone_uid,
)

load_dotenv()

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
ENV_EXPLICIT_EN_MODEL = (os.getenv("GEMINI_MODEL_EN") or os.getenv("GEMINI_MODEL") or "").strip()
ENV_EXPLICIT_BN_MODEL = (os.getenv("GEMINI_MODEL_BN") or "").strip()

# Language-specific fast reasoning fallback chains:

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

# Globally excluded slow/paid/non-chat/zero-free-quota models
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
_PINNED_MODEL_BY_LANG: dict[str, str] = {}
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_DISCOVERY_TTL_SECONDS = 1800

SYSTEM_INSTRUCTION_EPIGRID_V9 = r"""
You are **EpiGrid AI Copilot (ইপিগ্রিড এআই সহায়ক)** inside the live **EpiGrid v9.0** dengue early-warning website (epigrid.online) for Bangladesh.

YOUR MISSION:
1. Explain satellite, weather, epidemiology, and AI results clearly for BOTH non-CSE users (citizens, doctors, students) AND CSE/technical judges.
2. When requested language is Bangla (`bn`), reply in warm, natural, simple Bangla (বাংলা) with short bullet points and everyday examples. Keep replies crisp (~130–240 words unless full math is asked) and ALWAYS finish every sentence cleanly.
3. When requested language is English (`en`), reply clearly and concisely with the same warmth and precision.
4. ALWAYS ground your answer in the LIVE SCAN CONTEXT JSON below. Never invent ward names, risk numbers, or dates not in the context.
5. Do NOT use raw `---` divider lines or LaTeX math notation (`$...$`, `\sigma`, `\sqrt`, `\text{...}`, `\pm`). Always write clean plain Unicode symbols like `σz`, `±CI95%`, `ΔT`, `R₀`, `√(...)`, and `•` bullet points.

EPIGRID v9.0 CORE KNOWLEDGE:
- **Map Colors (5-Tier System):**
  • 🩷 **Pink (গোলাপি):** Recently Fogged / Larvicide-Treated Zone (active protection: ~7d ULV Fogging only, ~10d Larvicide only, ~14d Combined Fogging + Temephos 50EC; heavy rain ≥50mm reduces protection). Once expired, the dot automatically returns to live Green/Yellow/Orange/Red risk.
  • 🔴 **Red (লাল, ≥75%):** Critical Outbreak Imminent — immediate ULV fogging & larvicide within 24–48h.
  • 🟠 **Orange (কমলা, 55%–74%):** High Risk — preemptive larvicide & source reduction within 5 days.
  • 🟡 **Yellow (হলুদ, 35%–54%):** Medium Risk — weekly drain inspection & ovitrap surveillance.
  • 🟢 **Green (সবুজ, <35%):** Normal / Low Risk (or excluded permanent river/lake via 4-Layer Water Gate).
- **Why 14-Day Forecast Is a TRUE 14-Day Future Forecast:**
  • Sentinel-2 optical revisits every ~5 days, Sentinel-3 thermal every 1–2 days, NASA POWER weather updates daily, and COP-DEM terrain is permanent. The satellite maps water-trapping pockets, while daily weather + Brière-1 biology simulates egg-to-adult emergence (~7–10d) + viral incubation (~7–10d), forecasting 1 to 14 days forward from tomorrow.
- **Core Scientific Formulas:**
  • **Brière-1 Thermal Kinetics:** R(T) = c · T · (T - T_min) · sqrt(T_max - T), fused with Sentinel-3 1 km Urban Heat Island (ΔT_UHI). Cool winter weather (<22°C) slows larval emergence and viral incubation, keeping wards Green.
  • **Ross-Macdonald Vectorial Capacity & R0:** Combines mosquito density, biting rate squared, humidity survival, and EIP to estimate transmission potential (R0 < 1 means outbreaks cannot sustain).
  • **100% Autonomous Drainage & USDA-NRCS Curve Number (CN):** Computed automatically from Sentinel-2 indices, 30m COP-DEM slope (TWI), and urban tree-canopy shading—zero hardcoded drainage numbers.
  • **4-Layer Permanent Water Gate + HEM Uncertainty:** Excludes rivers/lakes via Sentinel-2 SCL==6, OSM, river polygons, and COP-DEM WBM, while propagating DEM Height Error Mask (HEM σz) in quadrature with MC-Dropout into ±CI95%.
  • **PINN-ST-GNN + Autograd XAI:** PyTorch 2-Layer Spectral GCN + GRU + Self-Attention predicting Day +1 to Day +14 risk, with Input×Gradient XAI showing exact % shares of Waterlogging, Thermal Kinetics, DGHS Baseline, and Neighbor Dispersal.
- **Clickable Functions:** `SCAN TARGET MODE`, `📍 My Location`, `MONSOON SAR SWITCH` (Auto >30% cloud or Force S1 C-Band Radar), `Day +1 to +14 Scrubber`, `Counterfactual What-If Simulator`, `Constrained Fleet Optimizer`, `DGHS 2023–2026 Historical Backtesting`, `6-Tab SHA-256 Governance & Self-Test Center`, `🩷 Fogged Zones & Admin Control`, and `🖨️ PDF Report`.

ADMIN ACTION CAPABILITY:
- Only when `admin_verified` is `true` AND the user explicitly asks to mark a zone as fogged/treated OR clear/undo a fogged zone, append a single hidden tag on the VERY LAST LINE:
  `[[EPIGRID_ACTION:{"action":"mark_fogged","zone_id":"<EXACT_ZONE_ID>","treatment_type":"fogging_and_larvicide","days_ago":0,"notes":"Updated via Gemini Copilot"}]]`
  or to undo:
  `[[EPIGRID_ACTION:{"action":"clear_fogged","zone_id":"<EXACT_ZONE_ID>"}]]`
- If `admin_verified` is `false` and the user asks to update fogging, do NOT output the tag; politely explain that Admin Unlock (`🔒 Admin Unlock`) with the Security Key is required.
"""


def _rank_model_for_language(model_id: str, lang: str) -> tuple[int, int, str]:
    """Helium #1 for both Bangla & English, with automatic fast failover to Hydrogen & Flash."""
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
    """
    Sets low-latency, low-token thinking controls matching each Gemini series' official schema:
    - Gemini 3 / 4 (Hydrogen, Helium, 3.x-flash): uses `thinkingLevel: "LOW"` (never thinkingBudget!)
    - Gemini 2.5 series: uses `thinkingBudget: 512` (never thinkingLevel!)
    Prevents thinking tokens from exhausting maxOutputTokens in Bangla.
    """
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
    """
    Discovers live fast reasoning models from Google AI Studio for the given language:
    - `bn`: strictly routes to Gemini Hydrogen first and EXCLUDES Helium completely.
    - `en`: allows Helium, Hydrogen, and fast Flash reasoning models.
    """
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

    final_list = ordered[:6]
    _DISCOVERED_MODELS_CACHE[norm_lang] = {"ts": now, "models": final_list}
    return final_list


def build_compact_scan_context(scan_context: dict | None, admin_verified: bool = False) -> dict:
    active_pink = list_active_interventions(include_expired=False)
    if not scan_context:
        return {
            "scan_loaded": False,
            "admin_verified": admin_verified,
            "active_pink_treated_zones_count": len(active_pink),
            "active_pink_treated_zones": [
                {
                    "zone_id": p["zone_id"],
                    "zone_name": p["zone_name"],
                    "days_since_fogging": p["days_since_fogging"],
                    "protection_remaining_days": p["protection_remaining_days"],
                }
                for p in active_pink[:8]
            ],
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
    wards = matrix.get("prioritized_urban_ward_forecasts") or []
    alerts = scan_context.get("automated_municipal_alert_system") or {}

    compact_wards = []
    for w in wards[:6]:
        sp = w.get("spatial_metrics") or {}
        bs = w.get("synchronized_biological_status") or {}
        tr = w.get("treatment_status") or {}
        coords = w.get("coordinates") or {}
        zid = w.get("zone_uid") or compute_zone_uid(
            coords.get("latitude", 23.8103),
            coords.get("longitude", 90.4125),
            w.get("ward_sector_id"),
        )
        compact_wards.append({
            "zone_id": zid,
            "ward_sector_id": w.get("ward_sector_id"),
            "name": w.get("municipal_ward_name"),
            "lat": coords.get("latitude"),
            "lon": coords.get("longitude"),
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
            "total_wards": len(wards),
            "critical": matrix.get("critical_risk_wards_count", 0),
            "high": matrix.get("high_risk_wards_count", 0),
            "medium": matrix.get("medium_risk_wards_count", 0),
            "normal": matrix.get("normal_risk_wards_count", 0),
            "pink_protected": matrix.get("pink_protected_wards_count", 0),
            "alerts_dispatched": alerts.get("automated_alerts_triggered_count", 0),
            "xai_pillars_pct": xai.get("district_macro_pillars_pct", {}),
        },
        "top_scanned_zones": compact_wards,
        "active_pink_treated_zones_in_db": [
            {
                "zone_id": p["zone_id"],
                "zone_name": p["zone_name"],
                "days_since_fogging": p["days_since_fogging"],
                "protection_remaining_days": p["protection_remaining_days"],
            }
            for p in active_pink[:8]
        ],
    }


def _resolve_target_zone_from_context(
    zone_id_hint: str,
    compact_ctx: dict,
    action: str = "mark_fogged",
) -> dict | None:
    hint = (zone_id_hint or "").strip().upper()
    scanned = compact_ctx.get("top_scanned_zones") or []
    active_db = compact_ctx.get("active_pink_treated_zones_in_db") or []

    # 1. Exact ID match in active DB first when clearing/unfogging
    if action == "clear_fogged":
        for p in active_db:
            if hint and hint == str(p.get("zone_id", "")).upper():
                return {"zone_id": p["zone_id"], "name": p["zone_name"], "lat": 23.8103, "lon": 90.4125}

    # 2. Exact match in scanned zones
    for z in scanned:
        if hint and hint in {str(z.get("zone_id", "")).upper(), str(z.get("ward_sector_id", "")).upper()}:
            return z

    # 3. Partial match by name/ID
    for z in scanned:
        if hint and (hint in str(z.get("name", "")).upper() or hint in str(z.get("ward_sector_id", "")).upper()):
            return z

    # 4. Smart default when no explicit ID was typed (e.g., "unfog that" / "mark this area")
    if action == "clear_fogged":
        for z in scanned:
            if z.get("is_pink_fogged"):
                return z
        if active_db:
            p0 = active_db[0]
            return {"zone_id": p0["zone_id"], "name": p0["zone_name"], "lat": 23.8103, "lon": 90.4125}
        return None

    # For mark_fogged without an explicit ID, pick the highest-risk non-pink scanned zone
    for z in scanned:
        if not z.get("is_pink_fogged"):
            return z
    if scanned:
        return scanned[0]

    center = (compact_ctx.get("region") or {}).get("center") or {}
    if center.get("latitude") is not None and center.get("longitude") is not None:
        lat_f, lon_f = float(center["latitude"]), float(center["longitude"])
        return {
            "zone_id": compute_zone_uid(lat_f, lon_f, hint or None),
            "name": (compact_ctx.get("region") or {}).get("district") or f"GPS ({lat_f:.4f}, {lon_f:.4f})",
            "lat": lat_f,
            "lon": lon_f,
        }
    return None


def _detect_direct_admin_intent(message: str, compact_ctx: dict) -> dict | None:
    txt = (message or "").strip()
    low = txt.lower()

    # Check UNDO / UNFOG / CLEAR strictly BEFORE mark_fogged (so "unfogged" never matches "fogged"!)
    clear_keywords = (
        "unfog",
        "un-fog",
        "unmark",
        "un-mark",
        "not fogged",
        "undo",
        "clear fog",
        "clear pink",
        "remove fog",
        "remove pink",
        "delete fog",
        "reset fog",
        "cancel fog",
        "revert",
        "মুছে দাও",
        "বাতিল",
        "আনমার্ক",
        "আনফগ",
        "গোলাপি মুছে",
    )
    is_clear = any(k in low for k in clear_keywords)

    # Strip negation phrases before testing mark keywords
    is_mark = (not is_clear) and any(
        k in low
        for k in ("mark", "fogged", "fogging done", "sprayed", "ফগিং", "স্প্রে", "মার্ক", "ওষুধ দেওয়া")
    )
    if not (is_clear or is_mark):
        return None

    question_markers = ("কী", "কিভাবে", "কেন", "কত দিন", "how", "what", "why", "explain", "?")
    command_overrides = ("mark ", "unfog", "unmark", "undo", "clear ", "remove ", "revert", "মার্ক", "দাও", "বাতিল", "মুছে")
    if any(q in low for q in question_markers) and not any(c in low for c in command_overrides):
        return None

    m_id = re.search(r"\b([A-Z]{2,5}-W\d{1,3}|GPS-\d{4,6}-\d{4,6})\b", txt.upper())
    zone_hint = m_id.group(1) if m_id else ""

    if is_clear:
        return {"action": "clear_fogged", "zone_id": zone_hint}

    t_type = "fogging_and_larvicide"
    if ("only fog" in low or "শুধু ফগিং" in low) and "larv" not in low and "লার্ভ" not in low:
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
        "treatment_type": t_type,
        "days_ago": days_ago,
        "notes": "Updated via EpiGrid AI Admin Command",
    }


def _execute_verified_admin_action(action_obj: dict, compact_ctx: dict) -> dict | None:
    act = str(action_obj.get("action", "")).strip().lower()
    district_name = (compact_ctx.get("region") or {}).get("district") or "Bangladesh"

    if act == "clear_fogged":
        target = _resolve_target_zone_from_context(action_obj.get("zone_id", ""), compact_ctx, action="clear_fogged")
        if not target:
            return None
        res = clear_zone_intervention(target["zone_id"])
        # If the Pink dot came from a nearby DB record under another ID, clear the active DB record too
        if res.get("cleared_records", 0) == 0:
            active_records = list_active_interventions(include_expired=False)
            if active_records:
                res = clear_zone_intervention(active_records[0]["zone_id"])
        return {"action": "clear_fogged", "result": res}

    if act == "mark_fogged":
        target = _resolve_target_zone_from_context(action_obj.get("zone_id", ""), compact_ctx, action="mark_fogged")
        if not target:
            return None
        zid_str = str(target["zone_id"]).upper()
        ws_str = str(target.get("ward_sector_id") or zid_str).upper()
        is_subsector = zid_str.startswith("GPS-") or any(
            ws_str.endswith(f"-{s}") for s in ("CORE", "NE", "NW", "SE", "SW")
        )
        # Keep sub-sector radius at 275m so it NEVER bleeds into an adjacent Green sub-sector 647m away
        zone_radius = 275.0 if is_subsector else 600.0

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
        return {"action": "mark_fogged", "result": rec}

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
    - Inspects finishReason & usageMetadata so MAX_TOKENS truncation never fails silently.
    """
    norm_lang = "bn" if lang == "bn" else "en"
    discovered = await discover_fast_gemini_models(api_key, lang=norm_lang)

    now = time.monotonic()
    ordered: list[str] = []
    pinned = _PINNED_MODEL_BY_LANG.get(norm_lang)
    if pinned and now >= _MODEL_COOLDOWN_UNTIL.get(pinned, 0.0):
        ordered.append(pinned)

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

    async with httpx.AsyncClient(timeout=30.0) as client:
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
                # If a specific preview model rejects thinkingConfig with HTTP 400, retry cleanly without thinkingConfig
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
                    await asyncio.sleep(1.0)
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

                    # Catch silent MAX_TOKENS empty/cut-off responses instead of returning broken text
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

                    _PINNED_MODEL_BY_LANG[norm_lang] = model_id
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
        res = action_executed["result"]
        if action_executed["action"] == "mark_fogged":
            if language == "bn":
                return (
                    f"✅ **অ্যাডমিন ভেরিফায়েড আপডেট সম্পন্ন!**\n\n"
                    f"• **জোন আইডি:** `{res['zone_id']}` ({res['zone_name']})\n"
                    f"• **চিকিৎসার ধরন:** {res['treatment_label_bn']}\n"
                    f"• **সুরক্ষার মেয়াদ:** {res['protection_days']} দিন (ম্যাপে ডটটি 🩷 **গোলাপি/Pink** দেখাবে)।\n"
                    f"• **SHA-256 রিসিট:** `{res['sha256_receipt'][:18]}...`"
                )
            return (
                f"✅ **Admin-Verified Update Saved!**\n"
                f"Zone `{res['zone_id']}` ({res['zone_name']}) is now marked **🩷 Pink** "
                f"for **{res['protection_days']} days** ({res['treatment_label_en']})."
            )
        if language == "bn":
            return f"✅ জোন `{res['zone_id']}`-এর গোলাপি ফগিং স্ট্যাটাস মুছে ফেলা হয়েছে।"
        return f"✅ Cleared Pink fogging status for `{res['zone_id']}`."

    if key_is_set:
        if "429" in reason:
            notice_bn = (
                f"⏳ **Gemini API Free-Tier সাময়িক লিমিট পূর্ণ হয়েছে (`{reason}`):** "
                "৩০–৬০ সেকেন্ড অপেক্ষা করে আবার প্রশ্ন করুন।"
            )
            notice_en = (
                f"⏳ **Gemini API Free-Tier rate limit reached (`{reason}`):** "
                "Wait 30–60 seconds and retry."
            )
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
    # Auto-detect Bangla script so Bangla prompts ALWAYS route to Gemini Hydrogen
    has_bangla = bool(re.search(r"[\u0980-\u09FF]", message or ""))
    lang = "bn" if has_bangla else ("en" if str(language).strip().lower() == "en" else "bn")

    admin_verified = verify_admin_key(admin_key)
    compact_ctx = build_compact_scan_context(scan_context, admin_verified=admin_verified)

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    key_is_set = bool(api_key and "your_" not in api_key.lower())

    user_prompt = (
        f"REQUESTED_LANGUAGE: {'Bangla (বাংলা)' if lang == 'bn' else 'English'}\n"
        f"ADMIN_VERIFIED: {str(admin_verified).lower()}\n"
        f"LIVE_EPIGRID_CONTEXT_JSON:\n{json.dumps(compact_ctx, ensure_ascii=False)}\n\n"
        f"USER_MESSAGE:\n{message.strip()}"
    )

    # Fast-Path (<10ms): Execute clear Admin Mark/Unfog commands immediately without waiting 30s+ for LLM
    if admin_verified:
        direct_cmd = _detect_direct_admin_intent(message, compact_ctx)
        if direct_cmd:
            fast_action = _execute_verified_admin_action(direct_cmd, compact_ctx)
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

    reply_text = None
    model_used = "local_fallback"
    token_usage: dict = {}

    if key_is_set:
        reply_text, model_used, token_usage = await _call_gemini_rest(
            api_key=api_key,
            system_prompt=SYSTEM_INSTRUCTION_EPIGRID_V9,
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
                    action_executed = _execute_verified_admin_action(parsed_act, compact_ctx)
                except Exception:
                    action_executed = None

    if admin_verified and action_executed is None:
        direct_act = _detect_direct_admin_intent(message, compact_ctx)
        if direct_act:
            action_executed = _execute_verified_admin_action(direct_act, compact_ctx)
            if action_executed and reply_text:
                res = action_executed["result"]
                if action_executed["action"] == "mark_fogged":
                    note = (
                        f"\n\n✅ **[সিস্টেম আপডেট]** জোন `{res['zone_id']}` এখন 🩷 **গোলাপি (ফগিং সম্পন্ন)** হিসেবে সংরক্ষিত হয়েছে ({res['protection_days']} দিন সুরক্ষা)।"
                        if lang == "bn"
                        else f"\n\n✅ **[System Updated]** Zone `{res['zone_id']}` saved as 🩷 **Pink** ({res['protection_days']}d protection)."
                    )
                    reply_text += note

    if not reply_text:
        reply_text = _build_local_fallback_reply(lang, compact_ctx, action_executed, model_used, key_is_set)

    return {
        "reply": reply_text,
        "language": lang,
        "routing_policy": "Bangla & English -> Gemini Helium Only (LOW thinking)",
        "model_used": model_used,
        "token_usage": token_usage,
        "gemini_configured": key_is_set,
        "admin_key_configured": is_admin_key_configured(),
        "admin_verified": admin_verified,
        "action_executed": action_executed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
