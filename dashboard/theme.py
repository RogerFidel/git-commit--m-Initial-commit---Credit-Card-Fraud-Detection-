"""Design tokens and institutional banking CSS for FRAUDGUARD AI."""

from __future__ import annotations

import streamlit as st

THEME = {
    "background": "#F4F7FB",
    "sidebar": "#101D35",
    "primary": "#2563EB",
    "secondary": "#0D9488",
    "card": "#FFFFFF",
    "text": "#172554",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "success": "#16A34A",
    "warning": "#F59E0B",
    "danger": "#DC2626",
}


def inject_fintech_css() -> None:
    """Inject modern institutional-banking CSS into Streamlit."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {{
            --fg-bg: {THEME['background']};
            --fg-sidebar: {THEME['sidebar']};
            --fg-primary: {THEME['primary']};
            --fg-secondary: {THEME['secondary']};
            --fg-card: {THEME['card']};
            --fg-text: {THEME['text']};
            --fg-muted: {THEME['muted']};
            --fg-border: {THEME['border']};
            --fg-success: {THEME['success']};
            --fg-warning: {THEME['warning']};
            --fg-danger: {THEME['danger']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', 'Inter', 'Segoe UI', -apple-system, sans-serif;
            color: var(--fg-text);
        }}

        .stApp {{
            background: var(--fg-bg);
            color: var(--fg-text);
        }}

        footer, [data-testid="stDeployButton"] {{
            visibility: hidden;
            height: 0;
        }}

        [data-testid="stHeader"] {{
            background: rgba(244, 247, 251, 0.85);
            backdrop-filter: blur(8px);
        }}

        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }}

        @keyframes fgFadeUp {{
            from {{ opacity: 0; transform: translateY(6px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        [data-testid="stMainBlockContainer"] {{
            animation: fgFadeUp 0.25s ease-out;
        }}

        /* Executive Dark Navy Sidebar */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #101D35 0%, #0B1426 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}

        [data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}

        [data-testid="stSidebar"] .stCaption {{
            color: #94A3B8 !important;
            font-size: 0.7rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.08em !important;
            margin-top: 0.65rem;
        }}

        [data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            background: transparent;
            color: #CBD5E1;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.6rem 0.85rem;
            font-weight: 500;
            font-size: 0.9rem;
            transition: all 0.18s ease;
            margin-bottom: 0.12rem;
        }}

        [data-testid="stSidebar"] .stButton > button:hover {{
            background: rgba(37, 99, 235, 0.16);
            color: #FFFFFF;
            border-color: rgba(37, 99, 235, 0.35);
            transform: translateX(2px);
        }}

        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #2563EB 0%, #1D4ED8 100%);
            color: #FFFFFF;
            border: 1px solid rgba(255, 255, 255, 0.15);
            font-weight: 600;
            box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
        }}

        .fg-sidebar-brand {{
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 14px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.85rem;
        }}

        .fg-sidebar-health {{
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 12px;
            padding: 0.8rem 0.9rem;
            margin-top: 0.5rem;
        }}

        /* Top Navigation Bar */
        .fg-topbar {{
            background: var(--fg-card);
            border: 1px solid var(--fg-border);
            border-radius: 16px;
            padding: 0.95rem 1.35rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.9rem;
        }}

        .fg-topbar-breadcrumb {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--fg-primary);
            margin-bottom: 0.15rem;
        }}

        .fg-topbar-title {{
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: var(--fg-text);
            margin: 0;
            line-height: 1.15;
        }}

        .fg-topbar-sub {{
            font-size: 0.86rem;
            color: var(--fg-muted);
            margin-top: 0.18rem;
        }}

        .fg-topbar-pills {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }}

        /* Status Pills */
        .fg-badge-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.32rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid var(--fg-border);
            background: #F8FAFC;
            color: var(--fg-text);
        }}

        .fg-badge-success {{
            background: rgba(22, 163, 74, 0.1);
            border-color: rgba(22, 163, 74, 0.28);
            color: #15803D;
        }}

        .fg-badge-primary {{
            background: rgba(37, 99, 235, 0.1);
            border-color: rgba(37, 99, 235, 0.25);
            color: #1D4ED8;
        }}

        .fg-badge-teal {{
            background: rgba(13, 148, 136, 0.1);
            border-color: rgba(13, 148, 136, 0.28);
            color: #0F766E;
        }}

        .fg-badge-warn {{
            background: rgba(245, 158, 11, 0.12);
            border-color: rgba(245, 158, 11, 0.32);
            color: #B45309;
        }}

        .fg-badge-danger {{
            background: rgba(220, 38, 38, 0.1);
            border-color: rgba(220, 38, 38, 0.28);
            color: #B91C1C;
        }}

        /* Hero Stat Card & Standard Banking Cards */
        .fg-hero-stat {{
            background: linear-gradient(135deg, #101D35 0%, #1E3A8A 100%);
            color: #FFFFFF;
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 10px 26px rgba(16, 29, 53, 0.18);
            height: 100%;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}

        .fg-hero-stat:hover {{
            transform: translateY(-2px);
            box-shadow: 0 14px 32px rgba(37, 99, 235, 0.24);
        }}

        .fg-stat-card {{
            background: var(--fg-card);
            border: 1px solid var(--fg-border);
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
            height: 100%;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }}

        .fg-stat-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(37, 99, 235, 0.35);
            box-shadow: 0 10px 24px rgba(37, 99, 235, 0.08);
        }}

        .fg-stat-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.65rem;
        }}

        .fg-stat-label {{
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--fg-muted);
        }}

        .fg-stat-icon {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }}

        .fg-stat-val {{
            font-size: clamp(1.25rem, 1.75vw, 1.72rem);
            font-weight: 800;
            letter-spacing: -0.02em;
            color: var(--fg-text);
            line-height: 1.15;
            margin-bottom: 0.3rem;
            white-space: nowrap;
        }}

        .fg-stat-sub {{
            font-size: 0.81rem;
            color: var(--fg-muted);
            line-height: 1.35;
        }}

        /* White Banking Card Container & Native Bordered Containers */
        .fg-white-card, [data-testid="stVerticalBlockBorderWrapper"] {{
            background: var(--fg-card);
            border: 1px solid var(--fg-border) !important;
            border-radius: 16px !important;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }}

        .fg-card-title {{
            font-size: 1rem;
            font-weight: 700;
            color: var(--fg-text);
            margin-bottom: 0.5rem;
        }}

        /* Alert & Empty Banners */
        .fg-alert-banner {{
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            border: 1px solid var(--fg-border);
        }}

        .fg-empty-box {{
            background: var(--fg-card);
            border: 1px dashed #93C5FD;
            border-radius: 16px;
            padding: 1.5rem;
            margin: 0.8rem 0;
        }}

        .fg-code-cmd {{
            margin-top: 0.75rem;
            background: #0F172A;
            color: #38BDF8;
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            font-family: 'Consolas', 'Courier New', monospace;
            font-size: 0.84rem;
        }}

        /* Pipeline Step Cards */
        .fg-step-card {{
            background: var(--fg-card);
            border: 1px solid var(--fg-border);
            border-top: 3px solid var(--fg-primary);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            height: 100%;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        }}

        /* Primary CTA buttons */
        [data-testid="stMain"] .stButton > button[kind="primary"],
        [data-testid="stMain"] .stDownloadButton > button {{
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.55rem 1.15rem;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.22);
            transition: all 0.18s ease;
        }}

        [data-testid="stMain"] .stButton > button[kind="primary"]:hover,
        [data-testid="stMain"] .stDownloadButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.32);
        }}

        /* Streamlit Tabs Polish */
        [data-testid="stTabs"] [role="tablist"] {{
            gap: 0.4rem;
            background: #FFFFFF;
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid var(--fg-border);
            width: fit-content;
        }}

        [data-testid="stTabs"] button[role="tab"] {{
            border-radius: 8px;
            padding: 0.42rem 0.95rem;
            font-weight: 600;
            color: var(--fg-muted);
        }}

        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            background: var(--fg-primary);
            color: #FFFFFF !important;
        }}

        [data-testid="stFileUploader"] section {{
            background: #F8FAFC;
            border: 1.5px dashed #93C5FD;
            border-radius: 14px;
        }}

        [data-testid="stDataFrame"] {{
            background: #FFFFFF;
            border: 1px solid var(--fg-border);
            border-radius: 12px;
        }}

        @media (max-width: 1024px) {{
            .fg-topbar-title {{ font-size: 1.25rem; }}
            .fg-stat-val {{ font-size: 1.45rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
