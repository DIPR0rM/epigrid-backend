import ast
import os
import sys
import shutil
import py_compile
from typing import Any

# Allow running from project root
sys.path.insert(0, os.getcwd())
from services.ward_store import save_ward_registries, WARDS_JSON_PATH, WARDS_DB_PATH

TARGET_FILE = "services/st_gnn_engine.py"
BACKUP_FILE = "backups/st_gnn_engine.py.800kb.bak"
SIZE_THRESHOLD_BYTES = 15_000  # Extract any top-level literal >= 15 KB


def _has_non_string_dict_keys(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or _has_non_string_dict_keys(v):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_has_non_string_dict_keys(item) for item in obj)
    return False


def _sanitize_and_audit(obj: Any, path: str, stats: dict) -> Any:
    """
    Recursively converts string coordinates (e.g. '23.81') to floats and flags
    missing or out-of-bounds Bangladesh coordinates (Lat 20.3–26.8, Lon 87.9–92.9).
    """
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            if k in ("lat", "latitude", "lon", "longitude") and isinstance(v, str):
                try:
                    v = float(v.strip())
                    stats["fixed_string_coords"] += 1
                except ValueError:
                    stats["warnings"].append(f"{path}.{k} is non-numeric string: {v!r}")
            cleaned[k] = _sanitize_and_audit(v, f"{path}.{k}", stats)

        lat = cleaned.get("lat", cleaned.get("latitude"))
        lon = cleaned.get("lon", cleaned.get("longitude"))
        if lat is not None or lon is not None:
            stats["ward_like_records"] += 1
            if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
                stats["warnings"].append(f"{path} has invalid lat/lon types: lat={lat!r}, lon={lon!r}")
            elif not (20.2 <= float(lat) <= 26.8 and 87.8 <= float(lon) <= 92.9):
                stats["warnings"].append(f"{path} coordinate outside Bangladesh bounds: ({lat}, {lon})")
        return cleaned

    if isinstance(obj, (list, tuple)):
        return [_sanitize_and_audit(item, f"{path}[{i}]", stats) for i, item in enumerate(obj)]

    return obj


def main() -> None:
    if not os.path.exists(TARGET_FILE):
        print(f"[ERROR] {TARGET_FILE} not found.")
        sys.exit(1)

    orig_bytes = os.path.getsize(TARGET_FILE)
    print(f"Inspecting {TARGET_FILE} ({orig_bytes / 1024:.1f} KB)...")

    with open(TARGET_FILE, "r", encoding="utf-8") as f:
        source = f.read()
    lines = source.splitlines(keepends=True)

    tree = ast.parse(source, filename=TARGET_FILE)

    candidates = []
    for node in tree.body:
        var_name = None
        value_node = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_name = node.targets[0].id
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            var_name = node.target.id
            value_node = node.value

        if not var_name or value_node is None:
            continue

        chunk = "".join(lines[node.lineno - 1 : node.end_lineno])
        chunk_bytes = len(chunk.encode("utf-8"))
        if chunk_bytes < SIZE_THRESHOLD_BYTES:
            continue

        try:
            literal_val = ast.literal_eval(value_node)
        except Exception as exc:
            print(f"[SKIP] {var_name} ({chunk_bytes / 1024:.1f} KB) is not a pure literal: {exc}")
            continue

        if _has_non_string_dict_keys(literal_val):
            print(f"[SKIP] {var_name} has non-string dict keys; leaving inline.")
            continue

        candidates.append((node.lineno, node.end_lineno, var_name, chunk_bytes, literal_val))

    if not candidates:
        print("No oversized literal blocks (>= 15 KB) found to extract.")
        return

    os.makedirs(os.path.dirname(BACKUP_FILE), exist_ok=True)
    shutil.copy2(TARGET_FILE, BACKUP_FILE)
    print(f"[OK] Backup saved to {BACKUP_FILE}")

    extracted_registries: dict[str, Any] = {}
    audit_stats = {"ward_like_records": 0, "fixed_string_coords": 0, "warnings": []}

    for _, _, var_name, cbytes, val in candidates:
        print(f" -> Extracting {var_name} ({cbytes / 1024:.1f} KB)...")
        cleaned_val = _sanitize_and_audit(val, var_name, audit_stats)
        extracted_registries[var_name] = cleaned_val

    counts = save_ward_registries(extracted_registries)
    print(f"[OK] Saved external registries -> {WARDS_JSON_PATH} & {WARDS_DB_PATH}")
    for name, cnt in counts.items():
        print(f"    • {name}: {cnt} top-level entries")
    print(
        f"[AUDIT] Checked {audit_stats['ward_like_records']} coordinate records | "
        f"Auto-fixed string coords: {audit_stats['fixed_string_coords']} | "
        f"Warnings: {len(audit_stats['warnings'])}"
    )
    for w in audit_stats["warnings"][:15]:
        print(f"    [WARN] {w}")

    # Rewrite services/st_gnn_engine.py from bottom to top so line numbers stay exact
    new_lines = list(lines)
    first_lineno = min(c[0] for c in candidates)
    for lineno, end_lineno, var_name, _, _ in sorted(candidates, key=lambda x: x[0], reverse=True):
        replacement = [f'{var_name} = load_ward_registry("{var_name}")\n']
        if lineno == first_lineno:
            replacement.insert(0, "from services.ward_store import load_ward_registry\n")
        new_lines[lineno - 1 : end_lineno] = replacement

    try:
        with open(TARGET_FILE, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
        py_compile.compile(TARGET_FILE, doraise=True)
    except Exception as exc:
        print(f"[ERROR] Verification failed ({exc}) — restoring original backup!")
        shutil.copy2(BACKUP_FILE, TARGET_FILE)
        sys.exit(1)

    new_bytes = os.path.getsize(TARGET_FILE)
    json_bytes = os.path.getsize(WARDS_JSON_PATH)
    print(
        f"\n[SUCCESS] {TARGET_FILE} shrunk: {orig_bytes / 1024:.1f} KB -> {new_bytes / 1024:.1f} KB "
        f"| External JSON: {json_bytes / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
