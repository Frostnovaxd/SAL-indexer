"""Shields-style flat SVG badge renderer for SAL entries."""

from __future__ import annotations

import html
from typing import Any

BADGE_FONT_FAMILY = "Verdana,Geneva,DejaVu Sans,sans-serif"
LEFT_BG_COLOR = "#2b3137"

STATUS_COLORS: dict[str, str] = {
    "root_verified": "#2da44e",
    "root_unverified": "#0969da",
    "branch": "#8250df",
    "leaf": "#57606a",
    "pending": "#dfb317",
    "not_found": "#9f9f9f",
}


def _estimate_text_width(text: str) -> int:
    """Estimate pixel width at 11px Verdana without external font metrics."""
    width = 0.0
    for ch in text:
        if ch in "ilI1.,|:;'`! ":
            width += 4.2
        elif ch in "mwMW@#%&":
            width += 9.5
        elif ch.isupper():
            width += 7.6
        else:
            width += 6.6
    return max(24, int(round(width)) + 14)


def render_flat_badge_svg(
    label: str,
    status: str,
    status_color: str,
    left_color: str = LEFT_BG_COLOR,
) -> str:
    """Render a Shields-style flat SVG badge with XML-escaped dynamic text."""
    safe_label = html.escape(str(label), quote=True)
    safe_status = html.escape(str(status), quote=True)
    safe_left_color = html.escape(str(left_color), quote=True)
    safe_status_color = html.escape(str(status_color), quote=True)
    safe_title = html.escape(f"{label}: {status}", quote=True)

    left_w = _estimate_text_width(label)
    right_w = _estimate_text_width(status)
    total_w = left_w + right_w

    left_x = int(round((left_w / 2.0) * 10))
    right_x = int(round((left_w + right_w / 2.0) * 10))
    left_text_len = max(100, (left_w - 10) * 10)
    right_text_len = max(100, (right_w - 10) * 10)

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="20" '
        f'role="img" aria-label="{safe_title}">'
        f"<title>{safe_title}</title>"
        f'<linearGradient id="s" x2="0" y2="100%">'
        f'<stop offset="0" stop-color="#bbb" stop-opacity=".1"/>'
        f'<stop offset="1" stop-opacity=".1"/>'
        f"</linearGradient>"
        f'<clipPath id="r">'
        f'<rect width="{total_w}" height="20" rx="3" fill="#fff"/>'
        f"</clipPath>"
        f'<g clip-path="url(#r)">'
        f'<rect width="{left_w}" height="20" fill="{safe_left_color}"/>'
        f'<rect x="{left_w}" width="{right_w}" height="20" fill="{safe_status_color}"/>'
        f'<rect width="{total_w}" height="20" fill="url(#s)"/>'
        f"</g>"
        f'<g fill="#fff" text-anchor="middle" font-family="{BADGE_FONT_FAMILY}" '
        f'text-rendering="geometricPrecision" font-size="110">'
        f'<text aria-hidden="true" x="{left_x}" y="150" fill="#010101" fill-opacity=".3" '
        f'transform="scale(.1)" textLength="{left_text_len}">{safe_label}</text>'
        f'<text x="{left_x}" y="140" transform="scale(.1)" fill="#fff" '
        f'textLength="{left_text_len}">{safe_label}</text>'
        f'<text aria-hidden="true" x="{right_x}" y="150" fill="#010101" fill-opacity=".3" '
        f'transform="scale(.1)" textLength="{right_text_len}">{safe_status}</text>'
        f'<text x="{right_x}" y="140" transform="scale(.1)" fill="#fff" '
        f'textLength="{right_text_len}">{safe_status}</text>'
        f"</g>"
        f"</svg>"
    )


def resolve_badge_spec(
    entry_row: dict[str, Any] | None,
    verified_urls: list[dict[str, Any]],
    node_type: str | None = None,
) -> tuple[str, str, int, int]:
    """Return (status_text, color_hex, http_status, cache_max_age_seconds) for an entry."""
    if entry_row is None or entry_row.get("event_type") != "SUBMISSION":
        return "Not Found", STATUS_COLORS["not_found"], 404, 300

    relationship = entry_row.get("relationship")
    if relationship is None:
        return "Pending", STATUS_COLORS["pending"], 200, 60

    parent = entry_row.get("parent_leaf_index")
    children_count = int(entry_row.get("children_count", 0))
    resolved_type = node_type or (
        "Root" if parent is None else ("Branch" if children_count > 0 else "Leaf")
    )

    if resolved_type == "Root":
        is_verified = any(bool(u.get("is_verified")) for u in verified_urls)
        if is_verified:
            return "Root \u00b7 Verified", STATUS_COLORS["root_verified"], 200, 300
        return "Root \u00b7 Unverified", STATUS_COLORS["root_unverified"], 200, 300

    if resolved_type == "Branch":
        return f"Branch \u00b7 #{parent}", STATUS_COLORS["branch"], 200, 300

    return f"Leaf \u00b7 #{parent}", STATUS_COLORS["leaf"], 200, 300
