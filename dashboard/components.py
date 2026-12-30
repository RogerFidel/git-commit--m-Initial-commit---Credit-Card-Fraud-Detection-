"""Reusable institutional banking UI components for FRAUDGUARD AI."""

from __future__ import annotations

import html
from typing import Mapping

import streamlit as st

from dashboard.theme import THEME
from src.inference import ModelArtifactStatus

NAV_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "MONITORING",
        (
            ("Dashboard", "🏦"),
            ("Transaction Analytics", "📊"),
        ),
    ),
    (
        "INTELLIGENCE",
        (
            ("Fraud Detection", "🛡️"),
            ("Model Performance", "🎯"),
        ),
    ),
    (
        "DATA & GOVERNANCE",
        (
            ("Dataset Explorer", "🗂️"),
            ("About Project", "📘"),
        ),
    ),
)

NAV_PAGES: tuple[tuple[str, str], ...] = tuple(
    item for _, items in NAV_GROUPS for item in items
)

SHIELD_LOGO_SVG = (
    '<svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="40" height="40" rx="10" fill="#2563EB"/>'
    '<path d="M20 8L29 11.8V19.4C29 25.1 25.1 30.1 20 31.8C14.9 30.1 11 25.1 11 19.4V11.8L20 8Z" '
    'fill="rgba(255,255,255,0.16)" stroke="#FFFFFF" stroke-width="1.8"/>'
    '<path d="M16.2 20L18.8 22.6L24.2 17.2" stroke="#5EEAD4" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

ICONS: dict[str, str] = {
    "transactions": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2"><rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/></svg>',
    "legitimate": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#16A34A" stroke-width="2"><path d="M12 2l7 4v6c0 5-3.5 9-7 10-3.5-1-7-5-7-10V6l7-4z"/><path d="M9 12l2 2 4-4"/></svg>',
    "fraud": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#DC2626" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "rate": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "warning": '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
}


def render_top_navbar(
    section: str,
    title: str,
    subtitle: str,
    dataset_rows: int | None,
    inventory: Mapping[str, ModelArtifactStatus],
) -> None:
    """Render the professional top banking navigation & status bar."""
    model_keys = [k for k in inventory if k != "preprocessor"]
    ready_models = sum(1 for k in model_keys if inventory[k].exists)
    prep_ready = inventory["preprocessor"].exists

    ds_pill = (
        f'<span class="fg-badge-pill fg-badge-success">● Dataset: {dataset_rows:,} tx</span>'
        if dataset_rows is not None
        else '<span class="fg-badge-pill fg-badge-warn">○ Dataset: Missing</span>'
    )
    prep_pill = (
        '<span class="fg-badge-pill fg-badge-teal">● Preprocessing: Active</span>'
        if prep_ready
        else '<span class="fg-badge-pill fg-badge-warn">○ Preprocessing: Pending</span>'
    )
    model_pill = (
        f'<span class="fg-badge-pill fg-badge-primary">● Models: {ready_models}/{len(model_keys)} Ready</span>'
        if ready_models == len(model_keys)
        else f'<span class="fg-badge-pill fg-badge-warn">○ Models: {ready_models}/{len(model_keys)}</span>'
    )

    st.markdown(
        f'<div class="fg-topbar">'
        f'<div>'
        f'<div class="fg-topbar-breadcrumb">FRAUDGUARD AI / {html.escape(section)}</div>'
        f'<h1 class="fg-topbar-title">{html.escape(title)}</h1>'
        f'<div class="fg-topbar-sub">{html.escape(subtitle)}</div>'
        f'</div>'
        f'<div class="fg-topbar-pills">{ds_pill}{prep_pill}{model_pill}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_hero_metric_card(
    label: str,
    value: str,
    subtitle: str,
    badge_text: str,
) -> None:
    """Render the dark-navy gradient highlight KPI card."""
    st.markdown(
        f'<div class="fg-hero-stat">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
        f'<span style="font-size:0.76rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#93C5FD;">{html.escape(label)}</span>'
        f'<span style="font-size:0.72rem;font-weight:600;padding:0.2rem 0.55rem;border-radius:999px;background:rgba(255,255,255,0.14);color:#FFFFFF;">{html.escape(badge_text)}</span>'
        f'</div>'
        f'<div style="font-size:2rem;font-weight:800;letter-spacing:-0.02em;line-height:1.1;margin-bottom:0.35rem;">{html.escape(value)}</div>'
        f'<div style="font-size:0.82rem;color:#CBD5E1;line-height:1.35;">{html.escape(subtitle)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_stat_card(
    icon_key: str,
    label: str,
    value: str,
    description: str,
    accent_color: str = THEME["primary"],
) -> None:
    """Render a crisp white banking statistic card with icon badge."""
    icon_svg = ICONS.get(icon_key, ICONS["rate"])
    tint = f"{accent_color}16"
    st.markdown(
        f'<div class="fg-stat-card">'
        f'<div class="fg-stat-top">'
        f'<span class="fg-stat-label">{html.escape(label)}</span>'
        f'<span class="fg-stat-icon" style="background:{tint};border:1px solid {accent_color}33;">{icon_svg}</span>'
        f'</div>'
        f'<div class="fg-stat-val">{html.escape(value)}</div>'
        f'<div class="fg-stat-sub">{html.escape(description)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# Backward-compatible alias if imported elsewhere
render_kpi_card = render_stat_card


def render_empty_state(title: str, message: str, command_hint: str | None = None) -> None:
    """Render a clean white banking empty-state card."""
    hint_html = f'<div class="fg-code-cmd">{html.escape(command_hint)}</div>' if command_hint else ""
    st.markdown(
        f'<div class="fg-empty-box">'
        f'<div style="font-size:1.05rem;font-weight:700;color:{THEME["text"]};margin-bottom:0.35rem;">{html.escape(title)}</div>'
        f'<div style="font-size:0.9rem;color:{THEME["muted"]};line-height:1.55;">{html.escape(message)}</div>'
        f'{hint_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_navigation(
    active_page: str,
    inventory: Mapping[str, ModelArtifactStatus],
    dataset_available: bool,
) -> str:
    """Render the grouped executive navy sidebar and return the active page."""
    with st.sidebar:
        st.markdown(
            f'<div class="fg-sidebar-brand">'
            f'<div style="display:flex;align-items:center;gap:0.75rem;">{SHIELD_LOGO_SVG}'
            f'<div><div style="font-size:1.02rem;font-weight:800;letter-spacing:0.05em;color:#FFFFFF;">FRAUDGUARD AI</div>'
            f'<div style="font-size:0.72rem;color:#94A3B8;">Banking Risk Platform</div></div></div>'
            f'<div style="font-size:0.73rem;color:#5EEAD4;margin-top:0.45rem;">Intelligence That Protects Every Transaction.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        selected = active_page
        for group_label, items in NAV_GROUPS:
            st.caption(group_label)
            for page_name, icon in items:
                is_active = page_name == active_page
                if st.button(
                    f"{icon}  {page_name}",
                    key=f"nav_{page_name}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    selected = page_name

        model_keys = [k for k in inventory if k != "preprocessor"]
        ready_models = sum(1 for k in model_keys if inventory[k].exists)
        prep_ok = inventory["preprocessor"].exists

        st.markdown(
            f'<div class="fg-sidebar-health">'
            f'<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.08em;color:#94A3B8;margin-bottom:0.45rem;">PIPELINE HEALTH</div>'
            f'<div style="display:flex;justify-content:space-between;font-size:0.8rem;margin-bottom:0.25rem;">'
            f'<span>Dataset</span><span style="color:{"#4ADE80" if dataset_available else "#FBBF24"};font-weight:600;">{"Loaded" if dataset_available else "Missing"}</span></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:0.8rem;margin-bottom:0.25rem;">'
            f'<span>Preprocessing</span><span style="color:{"#4ADE80" if prep_ok else "#FBBF24"};font-weight:600;">{"Ready" if prep_ok else "Pending"}</span></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:0.8rem;">'
            f'<span>Trained Models</span><span style="color:{"#4ADE80" if ready_models == len(model_keys) else "#FBBF24"};font-weight:600;">{ready_models} / {len(model_keys)}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    return selected
