"""
Renders a PipelineResult as a plain-text "case file" -- used by the CLI.
The web UI renders its own version of this directly from the JSON.
"""
from __future__ import annotations

from .pipeline import PipelineResult

VERDICT_GLYPH = {"clean": "[ CLEAR ]", "caution": "[ CAUTION ]", "flagged": "[ FLAGGED ]"}


def render_text_report(result: PipelineResult) -> str:
    lines = []
    lines.append("=" * 64)
    lines.append("  FORENSIC ANALYSIS -- CASE FILE")
    lines.append("=" * 64)
    lines.append(f"  Subject file : {result.image_path}")
    lines.append(f"  Exhibits run : {len(result.exhibits)}")
    lines.append(f"  Elapsed      : {result.elapsed_seconds:.2f}s")
    lines.append("-" * 64)

    for ex in result.exhibits:
        glyph = "OK" if ex.error is None else "ERROR"
        lines.append(f"  Exhibit {ex.exhibit_id} -- {ex.label}  [{glyph}]")
        if ex.error:
            lines.append(f"      error: {ex.error}")
            continue
        lines.append(f"      suspicion score : {ex.score:.3f}  (weight {ex.weight:.2f})")
        note = ex.detail.get("note")
        if note:
            lines.append(f"      note: {note}")
        for finding in ex.detail.get("findings", []) or []:
            lines.append(f"      - [{finding['severity']}] {finding['label']}: {finding['detail']}")
        lines.append("")

    lines.append("-" * 64)
    lines.append(f"  OVERALL SCORE : {result.overall_score:.3f}")
    lines.append(f"  VERDICT       : {VERDICT_GLYPH.get(result.verdict, result.verdict)}  -- {result.verdict_label}")
    lines.append("=" * 64)
    lines.append(
        "  This report aggregates signal-level forensic indicators. It is\n"
        "  not a certified determination of authenticity and should not be\n"
        "  the sole basis for a high-stakes decision. See README.md for\n"
        "  methodology and limitations of each exhibit."
    )
    return "\n".join(lines)
