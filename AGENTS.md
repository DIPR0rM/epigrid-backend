# EpiGrid v10.0: Autonomous Multi-Agent, Multi-Sensor CDSE, Gemini Neon/Helium Copilot & Pink Fogging Memory Specification (AGENTS.md)

## 1. System Overview & Mission
EpiGrid (v10.0) is a 5-Phase Physics-Informed Spatio-Temporal Graph Neural Network (`PINN-ST-GNN`), Multi-Sensor Copernicus Earth Observation, Persistent SQLite Field-Fogging Memory (🩷 Pink Decay Physics), Bilingual Bangla/English **Gemini Neon/Helium** AI Copilot, Counterfactual Simulation, Constrained Fleet Optimization, Hybrid Graph RAG, and 6-Tab SHA-256 Governance Command Center for true 14-day-forward preemptive dengue defense across all 8 Divisions, 64 Districts, Municipal Wards (including all 129 Dhaka DNCC/DSCC wards), and Custom GPS Sectors of Bangladesh.

## 2. Autonomous Agent Pipeline & Orchestration (`FastAPI` + `MCP`)

### Agent 1: Multi-Sensor Orbital Hydrology, 4-Layer Water Gate & Traceability Agent (`services/sentinel_client.py`, `services/spatiotemporal_pipeline.py`)
- **Copernicus CDSE Streams (`CDSE_USERNAME` / `CDSE_PASSWORD` Cached OAuth2):**
  1. **Sentinel-2 L2A Optical (~5-day revisit):** 10m/20m `B03`, `B08`, `B11`, `SCL` via CDSE STAC v1 & Process API.
  2. **COP-DEM GLO-30 (Global CCM):** 30m `COPERNICUS_30` DEM GeoTIFF + OData tile metadata + Open-Meteo 150m 5-point elevation ring + **Water Body Mask (`WBM`)** & **Height Error Mask (`HEM`)**.
  3. **Sentinel-1 C-Band SAR (`sentinel-1-grd`):** Orthorectified IW `VV`/`VH` backscatter (dB) with Lee speckle filtering; auto-activates whenever optical cloud cover exceeds **30%** or via the dashboard Monsoon SAR Switch.
  4. **CDSE Product Traceability Service:** Queries `https://trace.dataspace.copernicus.eu/api/v1/traces/name/{product}` to generate `orbital_provenance_sha256`.
- **Physics & Guardrails:** Enforces the **4-Layer Permanent Water Exclusion Gate** (`SCL==6` 3×3 + OSM Overpass 12m + river/lake polygons + COP-DEM WBM), USDA-NRCS Curve Number ($CN \in [52, 96]$), Urban Tree-Canopy Regime Switch ($I_{\text{urb}} \ge 0.56$), and analytical HEM $\sigma_z$ error propagation.

### Agent 2: Sentinel-3 SLSTR 1 km UHI & Daily Brière-1 Kinetics Agent (`services/spatiotemporal_pipeline.py`, `services/st_gnn_engine.py`)
- Fuses 14-day NASA POWER daily weather with **Sentinel-3 SLSTR 1 km** thermal infrared (`S8`/`S9`) Urban Heat Island deltas ($\Delta T_{\text{UHI}}$) before integrating daily non-linear **Brière-1** reaction norms ($R(T) = c \cdot T(T - T_{\min})\sqrt{T_{\max} - T}$) and Ross-Macdonald $V_c / R_0$.

### Agent 3: Autonomous Coordinate Hydrology & Persistent SQLite Pink Fogging Agent (`services/st_gnn_engine.py`, `services/intervention_store.py`)
- Computes 100% autonomous drainage/topography via `compute_autonomous_coordinate_hydrology(lat, lon)` (zero hardcoded drainage values).
- Assigns deterministic Zone IDs (`DNCC-W19` for wards; `GPS-XXXXX-YYYYY` for custom GPS pins) and queries `data/epigrid_interventions.db` (SQLite WAL mode) for Admin-verified fogging records:
  - **Combined Fogging + Larvicide (`Deltamethrin + Temephos 50EC`):** 14-day **🩷 Pink** active protection window.
  - **Larvicide Only (`Temephos 50EC`):** 10-day **🩷 Pink** protection window.
  - **ULV Fogging Only (`Deltamethrin`):** 7-day **🩷 Pink** protection window.
  - **Heavy Rain Washout (`≥ 50 mm`):** Automatically scales down effective protection (`×0.65`) and raises a washout alert; expired records automatically revert to live Green/Yellow/Orange/Red satellite risk.
- Write/Clear operations strictly require timing-safe verification against `EPIGRID_ADMIN_KEY`.

### Agent 4: Warm-Start PINN-ST-GNN, Quadrature MC+HEM Uncertainty, Simulator & Backtester (`services/st_gnn_engine.py`)
- 2-Layer 48d Kipf-Welling Spectral GCN + `GRU` + Temporal Self-Attention + Quadrature MC-Dropout + COP-DEM HEM $\pm\text{CI}_{95\%}$ + Autograd Input $\times$ Gradient XAI (`TRANSFER_SCHEMA_VERSION = 9`).
- Hosts `run_counterfactual_what_if_simulation()` and `run_dghs_historical_backtest()` (48-month 2023–2026 causal validation).

### Agent 5: Hybrid Graph RAG, Constrained Fleet Optimizer, Gemini Neon/Helium Copilot & 6-Tab Governance (`services/alert_dispatcher.py`, `services/gemini_assistant.py`)
- **Hybrid Graph RAG:** 6 authoritative WHO/DGHS protocols (`WHO-DGHS-SOP-01` to `SOP-06`) with SAR regime awareness.
- **Constrained Fleet Optimizer & Duplicate-Spray Guard:** Automatically excludes active **🩷 Pink** treated zones from emergency dispatch and fleet allocation to prevent chemical waste and ecological overdose (`Temephos ≤ 14 L`, `Deltamethrin ≤ 10 L`).
- **Gemini Neon/Helium Bilingual Copilot (`services/gemini_assistant.py`):** Dynamically discovers active **Gemini Neon** and **Gemini Helium** models via `GEMINI_API_KEY`, explains live scan results, formulas, and controls in plain Bangla (`bn`) or English (`en`), and executes Admin-key-verified fogging updates chained into `logs/municipal_alerts_ledger.json`.

## 3. Live Endpoints & MCP Server (`v10.0.0`)
- **Command Center UI (with `📍 My Location`, 🩷 Pink Map/Registry, Gemini Drawer & Bilingual PDF Report):** `GET /dashboard`
- **Live Whitepaper & OpenAPI:** `GET /docs`, `GET /swagger`
- **Gemini Neon/Helium Chat:** `POST /api/v1/ai/chat`
- **Admin Fogging Memory:** `POST /api/v1/interventions/verify-admin`, `GET /api/v1/interventions/active`, `POST /api/v1/interventions/mark-fogged`, `POST /api/v1/interventions/clear`
- **MCP Server (9 Tools):** `GET /mcp`, `GET /mcp/tools`, `POST /mcp/invoke`
- **8-Gate Regression Suite:** `PYTHONPATH=. python tests/eval_benchmark.py`
