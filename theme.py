"""
theme.py
========
Single source of truth for the "AeroSense Atmospheric" visual identity.

Holds the brand colour constants used everywhere (Matplotlib/Seaborn plots
AND the Streamlit dashboard CSS) so the report, the charts and the app all
look identical.

Author: Team AeroSense (Haris 24F-AI-130, Sapna 24F-AI-150, Nimoon 24F-AI-145)
"""

import matplotlib.pyplot as plt   # Needed to push the theme into rcParams

# ---------------------------------------------------------------------------
# Brand colour palette (the exact hex codes required by the project spec)
# ---------------------------------------------------------------------------
DEEP_NAVY = "#0A2540"   # Primary brand colour (headings, sidebar)
SKY_CYAN = "#00B4D8"    # Accent (buttons, underlines, highlights)
MINT = "#06D6A0"        # Safe risk zone
AMBER = "#FFB703"       # Moderate / warning risk zone
CORAL = "#EF476F"       # Hazardous risk zone
CLOUD = "#F8FAFC"       # Page background
CHARCOAL = "#1E293B"    # Body text
MUTED = "#64748B"       # Secondary / muted text
WHITE = "#FFFFFF"       # Card background

# Map each risk zone to its colour (used by clustering plots + zone cards).
RISK_COLORS = {
    "Safe": MINT,
    "Moderate": AMBER,
    "Hazardous": CORAL,
}

# An ordered colour cycle used when plotting the five cities.
CITY_PALETTE = [SKY_CYAN, DEEP_NAVY, MINT, AMBER, CORAL]


def apply_plot_theme():
    """Push the AeroSense palette into Matplotlib's global style settings.

    Calling this once makes every later Matplotlib/Seaborn figure adopt the
    brand colours, so we never have to repeat styling on each plot.
    """
    plt.rcParams.update({
        "figure.facecolor": CLOUD,      # Soft cloud background behind figures
        "axes.facecolor": WHITE,        # White plotting area
        "axes.edgecolor": MUTED,        # Muted axis border
        "axes.labelcolor": CHARCOAL,    # Axis label text colour
        "axes.titlecolor": DEEP_NAVY,   # Navy plot titles
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "text.color": CHARCOAL,         # General text colour
        "xtick.color": CHARCOAL,
        "ytick.color": CHARCOAL,
        "axes.grid": True,              # Light grid for readability
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "font.size": 10,
        "figure.autolayout": True,      # Avoid clipped labels
    })


def get_custom_css():
    """Return the custom CSS injected into the Streamlit dashboard.

    Returns:
        str: A <style> block styling headers, cards, KPI tiles and the sidebar.
    """
    # f-string lets us drop the brand colours straight into the CSS.
    return f"""
    <style>
        /* ---- Global page background ---- */
        .stApp {{
            background-color: {CLOUD};
        }}

        /* ---- Headings in brand navy ---- */
        h1, h2, h3 {{
            color: {DEEP_NAVY};
            font-weight: 700;
        }}

        /* ---- Gradient hero banner (navy -> cyan) ---- */
        .hero-banner {{
            background: linear-gradient(120deg, {DEEP_NAVY} 0%, {SKY_CYAN} 100%);
            padding: 2.2rem 2rem;
            border-radius: 18px;
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 24px rgba(10, 37, 64, 0.25);
        }}
        .hero-banner h1 {{ color: white; margin-bottom: 0.3rem; }}
        .hero-banner p  {{ color: #E0F7FF; font-size: 1.05rem; margin: 0; }}

        /* ---- Rounded KPI / info cards ---- */
        .kpi-card {{
            background: {WHITE};
            border-radius: 14px;
            padding: 1.2rem 1rem;
            text-align: center;
            box-shadow: 0 4px 14px rgba(10, 37, 64, 0.08);
            border-top: 4px solid {SKY_CYAN};
        }}
        .kpi-value {{ font-size: 1.9rem; font-weight: 800; color: {DEEP_NAVY}; }}
        .kpi-label {{ font-size: 0.9rem; color: {MUTED}; margin-top: 0.2rem; }}

        /* ---- Risk-zone cards (colour set inline per zone) ---- */
        .zone-card {{
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            color: white;
            font-weight: 600;
            box-shadow: 0 4px 14px rgba(10, 37, 64, 0.12);
        }}

        /* ---- Navy sidebar surface ---- */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {DEEP_NAVY} 0%, #0D2F52 100%);
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}

        /* ---- Sidebar brand title with cyan underline ---- */
        .sidebar-title {{
            color: white;
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: 0.5px;
            border-bottom: 3px solid {SKY_CYAN};
            padding-bottom: 0.5rem;
            margin-bottom: 0.2rem;
        }}
        .sidebar-sub {{
            color: {SKY_CYAN};
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 1.2rem;
        }}

        /* ---- Turn the radio list into a modern nav menu ---- */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.35rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            display: flex;
            align-items: center;
            width: 100%;
            padding: 0.65rem 0.9rem;
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.06);
            color: #E2E8F0;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.18s ease;
        }}
        /* Hide the default radio circle so each item looks like a nav button */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background: rgba(0, 180, 216, 0.22);
            border-color: {SKY_CYAN};
            transform: translateX(3px);
        }}
        /* Highlight the currently-selected page */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background: {SKY_CYAN};
            border-color: {SKY_CYAN};
            color: {DEEP_NAVY};
            font-weight: 800;
            box-shadow: 0 4px 12px rgba(0, 180, 216, 0.35);
        }}

        /* ---- Accent buttons ---- */
        .stButton > button {{
            background-color: {SKY_CYAN};
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.5rem 1.4rem;
            font-weight: 600;
        }}
        .stButton > button:hover {{
            background-color: {DEEP_NAVY};
            color: white;
        }}
    </style>
    """
