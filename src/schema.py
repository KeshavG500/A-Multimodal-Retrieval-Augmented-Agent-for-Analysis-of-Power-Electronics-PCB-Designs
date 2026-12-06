"""Pydantic output schemas, Markdown renderer, and unit test for PCB-RAG."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

UNKNOWN_SPEC = "not determined from the provided data"


class ComponentItem(BaseModel):
    """Single identified PCB or schematic component."""

    ref: str = Field(..., min_length=1, description="Reference designator, e.g. U1, L1.")
    value: str = Field(default=UNKNOWN_SPEC)
    part_number: str = Field(default=UNKNOWN_SPEC)
    package: str = Field(default=UNKNOWN_SPEC)
    key_specs: str = Field(default=UNKNOWN_SPEC)
    source: str = Field(default=UNKNOWN_SPEC, description="KiCad/image/passage [S#].")


class ElectricalSpecs(BaseModel):
    """Board-level electrical specifications grounded in tool output or [S#]."""

    input_voltage: str = Field(default=UNKNOWN_SPEC)
    output_voltage: str = Field(default=UNKNOWN_SPEC)
    max_current: str = Field(default=UNKNOWN_SPEC)
    switching_freq: str = Field(default=UNKNOWN_SPEC)
    power_rating: str = Field(default=UNKNOWN_SPEC)
    notes: str = Field(default="")
    is_estimate: bool = Field(default=False)


class FaultItem(BaseModel):
    """Design-rule finding, visual defect, or inferred operational risk."""

    category: Literal["rule", "defect", "inference"]
    severity: Literal["low", "medium", "high", "critical"]
    issue: str = Field(..., min_length=1)
    evidence: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    suggested_fix: str = Field(..., min_length=1)


class PCBAnalysisReport(BaseModel):
    """Validated structured engineering report rendered to Markdown."""

    design_type: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    components: list[ComponentItem] = Field(default_factory=list)
    electrical: ElectricalSpecs
    faults: list[FaultItem] = Field(default_factory=list)
    applications: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)

    @field_validator("applications", "sources", "unknowns", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: object) -> list[str]:
        """Ensure list fields remain clean lists of non-empty strings."""
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        return [str(v).strip() for v in value if str(v).strip()]  # type: ignore[union-attr]

    def to_markdown(self) -> str:
        """Render the validated report into structured Markdown."""
        lines = [
            f"# {self.design_type}",
            f"**Confidence:** {self.confidence:.2f}",
            "",
            "## Summary",
            self.summary,
            "",
            "## Electrical Specifications"
            + (" *(Estimated)*" if self.electrical.is_estimate else ""),
            f"- **Input Voltage:** {self.electrical.input_voltage}",
            f"- **Output Voltage:** {self.electrical.output_voltage}",
            f"- **Max Current:** {self.electrical.max_current}",
            f"- **Switching Frequency:** {self.electrical.switching_freq}",
            f"- **Power Rating:** {self.electrical.power_rating}",
        ]
        if self.electrical.notes:
            lines.append(f"- **Notes:** {self.electrical.notes}")

        lines.extend(["", "## Components", "| Ref | Value | Part Number | Package | Key Specs | Source |", "|---|---|---|---|---|---|"])
        for c in self.components:
            lines.append(f"| {c.ref} | {c.value} | {c.part_number} | {c.package} | {c.key_specs} | {c.source} |")

        lines.extend(["", "## Faults & Risk Flags"])
        if not self.faults:
            lines.append("- None identified.")
        for f in self.faults:
            prefix = "INFERENCE " if f.category == "inference" else f"{f.category.upper()} "
            lines.append(
                f"- **[{prefix}| {f.severity.upper()} | conf={f.confidence:.2f}]** {f.issue} "
                f"— *Evidence:* {f.evidence} — *Fix:* {f.suggested_fix}"
            )

        lines.extend(["", "## Applications", *([f"- {a}" for a in self.applications] or ["- Not specified."])])
        lines.extend(["", "## Sources", *([f"- {s}" for s in self.sources] or ["- None."])])
        lines.extend(["", "## Unknowns", *([f"- {u}" for u in self.unknowns] or ["- None."])])
        return "\n".join(lines)


def test_sample_report() -> None:
    """Validate a realistic buck-converter sample report and reject out-of-range fields."""
    sample = {
        "design_type": "Synchronous Buck Converter",
        "summary": "24V-to-5V step-down converter built around U1 [S1].",
        "components": [{
            "ref": "U1", "value": "TPS54302", "part_number": "TPS54302DDCR",
            "package": "SOT-23-6", "key_specs": "4.5-28V in, 3A out, 400kHz [S1]", "source": "[S1]",
        }],
        "electrical": {
            "input_voltage": "4.5V - 28V [S1]", "output_voltage": "5.0V [S1]",
            "max_current": "3.0A [S1]", "switching_freq": "400 kHz [S1]",
            "power_rating": UNKNOWN_SPEC, "notes": "Verified via datasheet.", "is_estimate": False,
        },
        "faults": [{
            "category": "inference", "severity": "medium",
            "issue": "INFERENCE: Missing TVS diode on VIN header",
            "evidence": "No clamp device attached to VIN net in KiCad schematic",
            "confidence": 0.78, "suggested_fix": "Add 30V SMAJ30A TVS at power input.",
        }],
        "applications": ["24V industrial sensor rail"],
        "confidence": 0.86,
        "sources": ["[S1] TPS54302 Datasheet p.1"],
        "unknowns": ["Copper weight (oz) not specified in schematic"],
    }
    report = PCBAnalysisReport.model_validate(sample)
    md = report.to_markdown()
    assert "## Electrical Specifications" in md and "[S1]" in md and "INFERENCE" in md

    try:
        PCBAnalysisReport.model_validate({**sample, "confidence": 1.5})
        raise AssertionError("Expected ValidationError for confidence > 1.0")
    except ValidationError:
        pass


if __name__ == "__main__":
    test_sample_report()
    print("schema.py unit test passed.")
