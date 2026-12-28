from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from shared.schemas.api import (
    AuditRequest,
    AuditResponse,
    BudgetRequest,
    BudgetResponse,
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    OptimizeRequest,
    OptimizeResponse,
    ReplayRequest,
    ReplayResponse,
    ValidateRequest,
    ValidateResponse,
    VisualTestRequest,
    VisualTestResponse,
)
from shared.schemas.models import (
    AuditPlan,
    DesignSnapshot,
    Instance,
    ProcessProfile,
    ResultBundle,
    SourceRevision,
    StripGeometry,
)


class _StripLintContractRoot(BaseModel):
    """Aggregate root schema exporting all 6 core records and 8 API contracts."""

    source_revision: SourceRevision
    instance: Instance
    strip_geometry: StripGeometry
    process_profile: ProcessProfile
    audit_plan: AuditPlan
    result_bundle: ResultBundle
    design_snapshot: DesignSnapshot
    extract_request: ExtractRequest
    extract_response: ExtractResponse
    validate_request: ValidateRequest
    validate_response: ValidateResponse
    audit_request: AuditRequest
    audit_response: AuditResponse
    replay_request: ReplayRequest
    replay_response: ReplayResponse
    optimize_request: OptimizeRequest
    optimize_response: OptimizeResponse
    budget_request: BudgetRequest
    budget_response: BudgetResponse
    visual_test_request: VisualTestRequest
    visual_test_response: VisualTestResponse
    health_response: HealthResponse


def export_json_schema() -> str:
    """Export unified JSON Schema for all StripLint contract records."""
    schema = _StripLintContractRoot.model_json_schema()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def _schema_to_ts(node: dict[str, Any]) -> str:
    if "$ref" in node:
        return node["$ref"].split("/")[-1]
    if "const" in node:
        return json.dumps(node["const"])
    if "enum" in node:
        return " | ".join(json.dumps(v) for v in node["enum"])
    if "anyOf" in node:
        parts = [_schema_to_ts(sub) for sub in node["anyOf"]]
        return " | ".join(dict.fromkeys(parts))
    if "oneOf" in node:
        parts = [_schema_to_ts(sub) for sub in node["oneOf"]]
        return " | ".join(dict.fromkeys(parts))

    t = node.get("type")
    if t == "null":
        return "null"
    if t == "boolean":
        return "boolean"
    if t in ("integer", "number"):
        return "number"
    if t == "string":
        return "string"
    if t == "array":
        if "prefixItems" in node:
            tuple_items = ", ".join(_schema_to_ts(sub) for sub in node["prefixItems"])
            return f"[{tuple_items}]"
        item_ts = _schema_to_ts(node.get("items", {}))
        return f"({item_ts})[]" if " | " in item_ts else f"{item_ts}[]"
    if t == "object":
        addl = node.get("additionalProperties")
        if isinstance(addl, dict):
            return f"Record<string, {_schema_to_ts(addl)}>"
        return "Record<string, unknown>"
    return "unknown"


def export_typescript_types() -> str:
    """Generate clean TypeScript types from the Pydantic JSON Schema (zero npm deps)."""
    schema = _StripLintContractRoot.model_json_schema()
    defs: dict[str, dict[str, Any]] = schema.get("$defs", {})

    lines: list[str] = [
        "// AUTO-GENERATED from shared/schemas/ — do not edit manually.",
        "// Regenerate with: uv run python -m shared.schemas.export_ts",
        "",
    ]

    for name in sorted(defs.keys()):
        defn = defs[name]
        if "enum" in defn:
            union = " | ".join(json.dumps(v) for v in defn["enum"])
            lines.append(f"export type {name} = {union};")
            lines.append("")
            continue

        props: dict[str, dict[str, Any]] = defn.get("properties", {})
        required = set(defn.get("required", []))
        lines.append(f"export interface {name} {{")
        for prop_name, prop_schema in props.items():
            opt = "" if prop_name in required else "?"
            ts_type = _schema_to_ts(prop_schema)
            lines.append(f"  {prop_name}{opt}: {ts_type};")
        lines.append("}")
        lines.append("")

    return "\n".join(lines)


def write_generated_artifacts(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Write striplint.schema.json and striplint.d.ts to shared/schemas/generated/."""
    target = out_dir or (Path(__file__).resolve().parent / "generated")
    target.mkdir(parents=True, exist_ok=True)
    schema_path = target / "striplint.schema.json"
    ts_path = target / "striplint.d.ts"
    schema_path.write_text(export_json_schema(), encoding="utf-8")
    ts_path.write_text(export_typescript_types(), encoding="utf-8")
    return schema_path, ts_path


if __name__ == "__main__":
    s_path, t_path = write_generated_artifacts()
    print(f"Wrote {s_path}")
    print(f"Wrote {t_path}")
