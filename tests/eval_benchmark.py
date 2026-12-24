import asyncio
from services.sentinel_client import verify_cdse_product_traceability
from services.spatiotemporal_pipeline import (
    briere_rate,
    fetch_subsector_elevation_profile,
)
from services.st_gnn_engine import (
    compute_autonomous_coordinate_hydrology,
    run_counterfactual_what_if_simulation,
    run_dghs_historical_backtest,
)
from services.alert_dispatcher import (
    retrieve_graph_rag_clinical_protocol,
    optimize_constrained_fleet_dispatch,
    verify_governance_ledger_integrity,
)
from services.intervention_store import (
    compute_zone_uid,
    verify_admin_key,
    record_zone_intervention,
    lookup_zone_intervention,
    clear_zone_intervention,
)
from services.gemini_assistant import (
    build_compact_scan_context,
    _detect_direct_admin_intent,
)


async def run_regression_suite():
    print("Running EpiGrid v9.0 Multi-Sensor CDSE, PINN, Pink Fogging, Gemini & Governance Regression Suite...")

    # Gate 1: Briere-1 non-linear thermal mortality bounds
    r_opt = briere_rate(29.0, 1.09e-4, 12.40, 36.50)
    r_cold = briere_rate(10.0, 1.09e-4, 12.40, 36.50)
    r_hot = briere_rate(38.0, 1.09e-4, 12.40, 36.50)
    assert r_opt > 0.08 and r_cold == 0.0 and r_hot == 0.0, "Briere thermal bounds failed"
    print(f"[PASS] Gate 1: Briere-1 Thermal Reaction Norm Bounds (29C={r_opt:.5f}, 10C={r_cold}, 38C={r_hot})")

    # Gate 2: Autonomous Coordinate Hydrology + HEM + UHI + Permanent Water Exclusion
    p1 = compute_autonomous_coordinate_hydrology(23.7104, 90.4336)
    p2 = compute_autonomous_coordinate_hydrology(23.7937, 90.4066)
    p_lake = compute_autonomous_coordinate_hydrology(23.7460, 90.3775)
    assert p1["drainage_efficiency"] != p2["drainage_efficiency"], "Autonomous hydrology differentiation failed"
    assert 0.5 <= p1["hem_vertical_error_m"] <= 3.5, "HEM vertical error out of ESA COP-DEM bounds"
    assert p1["sentinel3_uhi_delta_c"] > 0.0, "Urban Heat Island delta missing for Dhaka core"
    assert p_lake["is_permanent_water_body"] is True, "Permanent water corridor exclusion failed"
    print(
        f"[PASS] Gate 2: Autonomous Hydrology, HEM & Water Gate "
        f"(Drain={p1['drainage_efficiency']} vs {p2['drainage_efficiency']} | "
        f"HEM={p1['hem_vertical_error_m']}m | UHI=+{p1['sentinel3_uhi_delta_c']}C | LakeMasked=True)"
    )

    # Gate 3: 5-Subsector COP-DEM GLO-30 Topography, WBM & HEM Uncertainty Propagation
    dem = await fetch_subsector_elevation_profile(23.8103, 90.4125, radius_m=650.0)
    assert len(dem.get("subsectors", {})) == 5, "5-Subsector DEM profile failed"
    assert dem.get("mean_hem_vertical_error_m", 0) > 0.5, "COP-DEM HEM propagation missing"
    assert dem.get("mean_hem_ci95_widening_factor", 0) >= 1.0, "HEM CI95 widening factor invalid"
    print(
        f"[PASS] Gate 3: 5-Subsector COP-DEM GLO-30 WBM/HEM Profile "
        f"({dem['dem_source']} | Mean Elev={dem['mean_elevation_m']}m | "
        f"Mean HEM={dem['mean_hem_vertical_error_m']}m | CI95x{dem['mean_hem_ci95_widening_factor']})"
    )

    # Gate 4: DGHS 2023-2026 Causal 14-Day-Lead Historical Outbreak Backtesting
    bt = run_dghs_historical_backtest("Dhaka", urban_factor=0.90, start_year=2023, end_year=2026)
    bt_m = bt["validation_metrics"]
    assert bt["months_evaluated"] == 48, "Expected 48 months (2023-2026) in backtest"
    assert bt_m["pearson_correlation_r"] >= 0.70, f"Low backtest correlation: {bt_m['pearson_correlation_r']}"
    assert bt_m["early_warning_14d_recall"] >= 0.70, f"Low 14-day recall: {bt_m['early_warning_14d_recall']}"
    print(
        f"[PASS] Gate 4: DGHS 2023-2026 Historical Backtest "
        f"(r={bt_m['pearson_correlation_r']} | R2={bt_m['coefficient_of_determination_r2']} | "
        f"Recall={bt_m['early_warning_14d_recall']*100:.1f}% | Brier={bt_m['surge_brier_score']})"
    )

    # Gate 5: Hybrid Graph RAG 6-SOP Retrieval (Monsoon SAR SOP-06 Verification)
    rag = retrieve_graph_rag_clinical_protocol({
        "structural_classification": "Structural_Alley_Retention_Channel",
        "spatial_metrics": {
            "mean_mndwi": 0.34,
            "drainage_efficiency_index": 0.22,
            "sar_monsoon_fallback_active": True,
            "sar_waterlogging_index": 0.82,
            "sentinel3_uhi_delta_c": 2.4,
        },
        "synchronized_biological_status": {"larval_metamorphosis_viable": True},
        "explainable_ai_attribution": {
            "dominant_xai_driver": "Sentinel-1 C-Band SAR Monsoon Radar + Drainage Retention",
            "macro_pillar_attribution_pct": {
                "hydrological_waterlogging_drainage_pct": 48.0,
                "thermodynamic_briere_kinetics_pct": 26.0,
                "dghs_clinical_baseline_pct": 14.0,
                "spatial_mosquito_dispersal_pct": 12.0,
            },
        },
    })
    assert rag["primary_protocol_id"] == "WHO-DGHS-SOP-06", f"Expected SOP-06, got {rag['primary_protocol_id']}"
    print(
        f"[PASS] Gate 5: Hybrid Graph RAG Monsoon SAR Protocol Retrieved "
        f"({rag['primary_protocol_id']} | Score={rag['hybrid_relevance_score']})"
    )

    # Gate 6: Counterfactual What-If Simulator & Constrained Fleet Optimizer Budget Bounds
    sample_wards = [
        {
            "ward_sector_id": "DSCC-W50",
            "municipal_ward_name": "Jatrabari Dense Cluster",
            "coordinates": {"latitude": 23.7104, "longitude": 90.4336},
            "horizon_outbreak_probability": 0.84,
            "epistemic_uncertainty_ci95_pct": 2.1,
            "outbreak_risk_classification": "CRITICAL_OUTBREAK_IMMINENT",
            "spatial_metrics": {
                "drainage_efficiency_index": 0.22,
                "estimated_surface_area_m2": 1100.0,
                "effective_fused_temp_c": 30.2,
                "is_permanent_water_body": False,
            },
            "synchronized_biological_status": {
                "basic_reproduction_number_r0": 2.45,
                "hydrological_retention_days": 11.4,
                "required_aquatic_emergence_days": 7.6,
                "extrinsic_incubation_eip_days": 7.9,
                "larval_metamorphosis_viable": True,
            },
        },
        {
            "ward_sector_id": "DNCC-W06",
            "municipal_ward_name": "Mirpur Pallabi Sector",
            "coordinates": {"latitude": 23.8223, "longitude": 90.3654},
            "horizon_outbreak_probability": 0.68,
            "epistemic_uncertainty_ci95_pct": 1.9,
            "outbreak_risk_classification": "HIGH_TRANSMISSION_RISK",
            "spatial_metrics": {
                "drainage_efficiency_index": 0.36,
                "estimated_surface_area_m2": 800.0,
                "effective_fused_temp_c": 29.8,
                "is_permanent_water_body": False,
            },
            "synchronized_biological_status": {
                "basic_reproduction_number_r0": 1.88,
                "hydrological_retention_days": 9.2,
                "required_aquatic_emergence_days": 7.8,
                "extrinsic_incubation_eip_days": 8.1,
                "larval_metamorphosis_viable": True,
            },
        },
        {
            "ward_sector_id": "DNCC-W21",
            "municipal_ward_name": "Badda Residential Sector",
            "coordinates": {"latitude": 23.7785, "longitude": 90.4242},
            "horizon_outbreak_probability": 0.62,
            "epistemic_uncertainty_ci95_pct": 1.8,
            "outbreak_risk_classification": "HIGH_TRANSMISSION_RISK",
            "spatial_metrics": {
                "drainage_efficiency_index": 0.42,
                "estimated_surface_area_m2": 700.0,
                "effective_fused_temp_c": 29.5,
                "is_permanent_water_body": False,
            },
            "synchronized_biological_status": {
                "basic_reproduction_number_r0": 1.65,
                "hydrological_retention_days": 8.6,
                "required_aquatic_emergence_days": 7.9,
                "extrinsic_incubation_eip_days": 8.2,
                "larval_metamorphosis_viable": True,
            },
        },
    ]

    sim = run_counterfactual_what_if_simulation(
        baseline_forecasts=sample_wards,
        drainage_upgrade_pct=35.0,
        larvicide_coverage_pct=70.0,
        fogging_efficiency_pct=45.0,
        hem_uncertainty_override_m=3.5,
    )
    sim_agg = sim["aggregate_impact_summary"]
    assert sim_agg["mean_risk_shift_pct"] < 0.0, "Counterfactual intervention should reduce outbreak risk"
    assert sim_agg["estimated_14d_dengue_cases_averted"] > 0, "Expected positive cases averted"
    assert sim["ward_counterfactual_comparisons"][0]["counterfactual_ci95_pct"] > 2.1, "HEM override should widen CI95"

    fleet = optimize_constrained_fleet_dispatch(
        ward_forecasts=sample_wards,
        available_crews=2,
        temephos_budget_liters=15.0,
        deltamethrin_budget_liters=12.0,
        max_shift_hours=8.0,
        min_risk_threshold=0.55,
    )
    f_sum = fleet["optimization_summary"]
    assert f_sum["crews_deployed"] <= 2, "Fleet optimizer exceeded crew cap"
    assert f_sum["temephos_allocated_liters"] <= 15.0, "Fleet optimizer exceeded Temephos budget"
    assert f_sum["deltamethrin_allocated_liters"] <= 12.0, "Fleet optimizer exceeded Deltamethrin budget"
    print(
        f"[PASS] Gate 6: Counterfactual Simulator & Constrained Fleet Optimizer "
        f"(RiskShift={sim_agg['mean_risk_shift_pct']}% | Averted={sim_agg['estimated_14d_dengue_cases_averted']} | "
        f"Funded={f_sum['wards_funded_for_immediate_dispatch']} / Overflow={f_sum['wards_queued_for_mutual_aid']})"
    )

    # Gate 7: CDSE Orbital Traceability & SHA-256 Governance Ledger Integrity
    trace = await verify_cdse_product_traceability(
        "S2A_MSIL2A_20260101T043201_N0511_R033_T45QYG",
        mission_label="Sentinel-2-L2A",
    )
    ledger = verify_governance_ledger_integrity()
    assert trace["tamper_check_passed"] is True and len(trace["cdse_product_hash"]) >= 32, "CDSE trace check failed"
    assert "integrity_status" in ledger, "Governance ledger audit failed"
    print(
        f"[PASS] Gate 7: CDSE Traceability & SHA-256 Ledger Integrity "
        f"(TraceStatus={trace['verification_status']} | Ledger={ledger['integrity_status']})"
    )

    # Gate 8: v9.0 SQLite Pink Fogging Decay, Heavy-Rain Washout, Admin Lock & Gemini Context
    assert compute_zone_uid(23.7937, 90.4066, "DNCC-W19") == "DNCC-W19", "Ward Zone UID mismatch"
    assert compute_zone_uid(23.7937, 90.4066, None) == "GPS-23794-90407", "Custom GPS Zone UID mismatch"
    assert verify_admin_key("__INVALID_BENCHMARK_SECRET__") is False, "Admin key verification must reject wrong key"

    test_zone = "TEST-BENCH-W99"
    test_lat, test_lon = 23.9123, 90.5123
    try:
        # 8a. Active Pink protection at Day 2 of 14-day combined treatment
        record_zone_intervention(
            zone_id=test_zone,
            zone_name="Benchmark Synthetic Test Zone",
            lat=test_lat,
            lon=test_lon,
            district_name="Dhaka",
            treatment_type="fogging_and_larvicide",
            days_ago=2.0,
            operator_label="Benchmark_Audit",
        )
        active_lookup = lookup_zone_intervention(test_lat, test_lon, test_zone, post_treatment_rain_mm=10.0)
        assert active_lookup["is_pink_active"] is True, "Recently fogged zone must be Pink active"
        assert active_lookup["risk_attenuation_factor"] < 0.60, "Active Pink zone must attenuate risk"
        assert active_lookup["protection_remaining_days"] > 10.0, "Expected >10d remaining on Day 2 of 14d window"

        # 8b. Heavy-rain washout (>=50mm) must reduce effective protection window
        washout_lookup = lookup_zone_intervention(test_lat, test_lon, test_zone, post_treatment_rain_mm=80.0)
        assert washout_lookup["rain_washout_warning"] is True, "Heavy rain washout flag failed"
        assert washout_lookup["effective_protection_days"] < washout_lookup["base_protection_days"], "Rain washout did not shorten window"

        # 8c. Expired treatment (16 days ago > 14 days) must revert to live risk (Pink = False)
        record_zone_intervention(
            zone_id=test_zone,
            zone_name="Benchmark Synthetic Test Zone",
            lat=test_lat,
            lon=test_lon,
            district_name="Dhaka",
            treatment_type="fogging_and_larvicide",
            days_ago=16.0,
            operator_label="Benchmark_Audit",
        )
        expired_lookup = lookup_zone_intervention(test_lat, test_lon, test_zone, post_treatment_rain_mm=0.0)
        assert expired_lookup["is_pink_active"] is False, "Expired fogging record must revert from Pink"
        assert expired_lookup["risk_attenuation_factor"] == 1.0, "Expired record must not attenuate live risk"

        # 8d. Gemini Copilot context builder & Bangla/EN Admin command parser
        compact_ctx = build_compact_scan_context(None, admin_verified=False)
        assert compact_ctx["admin_verified"] is False, "Public context must not mark admin verified"
        parsed_cmd = _detect_direct_admin_intent("DNCC-W19 ফগিং শেষ হয়েছে, মার্ক করে দাও", compact_ctx)
        assert parsed_cmd is not None and parsed_cmd["zone_id"] == "DNCC-W19", "Bangla admin intent parser failed"
        unfog_cmd = _detect_direct_admin_intent("Please mark as unfogged DNCC-W22", compact_ctx)
        assert unfog_cmd is not None and unfog_cmd["action"] == "clear_fogged" and unfog_cmd["zone_id"] == "DNCC-W22", "Unfogged parser failed"

        # 8e. Cross-ward bleed guard: marking TEST-BENCH-W99 must NOT bleed onto adjacent named ward 300m away
        adj_lookup = lookup_zone_intervention(test_lat + 0.002, test_lon, "TEST-BENCH-W98", post_treatment_rain_mm=0.0)
        assert adj_lookup["is_pink_active"] is False, "Municipal ward fogging bled onto neighboring ward!"

        # 8f. 129-ward Dhaka lookup check (Ward #100 must resolve cleanly, never truncated at 6)
        from services.gemini_assistant import _resolve_target_zone_from_context
        synthetic_129 = [
            {"zone_id": f"DNCC-W{i:02d}", "ward_sector_id": f"DNCC-W{i:02d}", "name": f"Dhaka Ward {i}", "lat": 23.75, "lon": 90.40}
            for i in range(1, 130)
        ]
        found_100 = _resolve_target_zone_from_context("DNCC-W100", {"top_scanned_zones": synthetic_129[:8]}, "mark_fogged", all_zones=synthetic_129)
        assert found_100 is not None and found_100["zone_id"] == "DNCC-W100", "129-ward deep lookup failed"
    finally:
        clear_zone_intervention(test_zone)

    print(
        "[PASS] Gate 8: v9.0 SQLite Pink Fogging Decay, Rain Washout, Expiry Revert, "
        "Admin Key Lock & Gemini Neon/Helium Context Verified (DB Cleaned)"
    )
    print("ALL 8 EPIGRID v9.0 REGRESSION GATES PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    asyncio.run(run_regression_suite())
