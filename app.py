"""
Lumina Tower — Dashboard Financiero
====================================
UI Streamlit. Estilo: fintech moderno (Stripe/Ramp).

Ejecutar: streamlit run app.py
"""

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from engine import (
    build_unit_inventory,
    build_revenue_schedule,
    build_cost_schedule,
    build_debt_schedule,
    build_equity_schedule,
    build_cash_flow,
    compute_kpis,
    aggregate_debt,
    sensitivity_table,
    total_construction_cost,
    month_labels,
    N_MONTHS,
    DEFAULT_CONSTRUCTION_BREAKDOWN,
    run_model,
    tornado_analysis,
    breakeven_search,
    export_to_excel_bytes,
)

# ---------------------------------------------------------------------------
# Mapping de etiquetas
# ---------------------------------------------------------------------------

COST_LABELS = {
    "land_foundation": "Terreno y cimentación",
    "architecture": "Arquitectura y diseño",
    "permits": "Trámites y licencias",
    "construction": "Construcción",
    "project_mgmt": "Dirección de proyecto",
    "commercial_dir": "Dirección comercial",
    "marketing": "Marketing",
    "admin": "Administración",
    "misc": "Varios",
    "commissions": "Comisiones de venta",
}

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Lumina Tower — Dashboard",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS — estilo fintech moderno (Stripe/Ramp)
# ---------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .main * {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

/* Ocultar branding de Streamlit */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

/* Fondo principal */
.stApp { background: #FAFBFC; }

/* Contenedor principal con más aire */
.block-container {
    padding-top: 2.5rem !important;
    padding-bottom: 3rem !important;
    padding-left: 3rem !important;
    padding-right: 3rem !important;
    max-width: 1500px;
}

/* Títulos */
h1 {
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    color: #0A0E27 !important;
    font-size: 2rem !important;
    margin-bottom: 0.25rem !important;
}

h2, h3 {
    font-weight: 600 !important;
    color: #0A0E27 !important;
    letter-spacing: -0.015em !important;
}

h3 { font-size: 1.125rem !important; margin-top: 1.5rem !important; }

/* Caption */
[data-testid="stCaptionContainer"], .stCaption {
    color: #667085 !important;
    font-size: 0.875rem !important;
}

/* --- KPI CARDS (st.metric custom) --- */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #E4E7EC !important;
    border-radius: 12px !important;
    padding: 1.25rem 1.5rem !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    transition: box-shadow 0.15s ease, transform 0.15s ease;
}
[data-testid="stMetric"]:hover {
    box-shadow: 0 4px 12px rgba(16, 24, 40, 0.08);
}
[data-testid="stMetricLabel"] {
    font-size: 0.8125rem !important;
    font-weight: 500 !important;
    color: #667085 !important;
    margin-bottom: 0.375rem !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}
[data-testid="stMetricLabel"] p {
    font-size: 0.8125rem !important;
    font-weight: 500 !important;
    color: #667085 !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    color: #0A0E27 !important;
    letter-spacing: -0.025em !important;
    line-height: 1.2 !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.8125rem !important;
    font-weight: 500 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    border-bottom: 1px solid #E4E7EC;
    padding-bottom: 0;
    margin-bottom: 1.5rem;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.625rem 1rem !important;
    font-weight: 500 !important;
    font-size: 0.9375rem !important;
    color: #667085 !important;
    background: transparent !important;
    border-radius: 8px 8px 0 0 !important;
    border-bottom: 2px solid transparent !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    color: #635BFF !important;
    border-bottom: 2px solid #635BFF !important;
    background: transparent !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E4E7EC !important;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 2rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 {
    font-size: 1rem !important;
    color: #0A0E27 !important;
    font-weight: 600 !important;
}

/* Expander headers */
.streamlit-expanderHeader, [data-testid="stExpander"] summary {
    font-weight: 600 !important;
    color: #344054 !important;
    font-size: 0.875rem !important;
}

/* Sliders - accent morado Stripe */
[data-testid="stSlider"] [role="slider"] {
    background-color: #635BFF !important;
    border-color: #635BFF !important;
}
/* Track: porción activa (izquierda del thumb) */
[data-testid="stSlider"] [data-baseweb="slider"] > div:nth-child(2) > div:nth-child(1) {
    background: #635BFF !important;
}
/* Track: porción inactiva (derecha del thumb) */
[data-testid="stSlider"] [data-baseweb="slider"] > div:nth-child(2) > div:nth-child(3) {
    background: #E4E7EC !important;
}
/* Fallback universal: cualquier barra gris vacía */
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBar"] {
    background: #E4E7EC !important;
    height: 4px !important;
}

/* Radio buttons */
[data-testid="stRadio"] > div {
    gap: 0.5rem !important;
}
[data-testid="stRadio"] label {
    background: #F9FAFB !important;
    border: 1px solid #E4E7EC !important;
    border-radius: 8px !important;
    padding: 0.5rem 0.75rem !important;
    transition: all 0.15s ease;
}
[data-testid="stRadio"] label:has(input:checked) {
    background: #F0EEFF !important;
    border-color: #635BFF !important;
}

/* Number inputs */
[data-testid="stNumberInput"] input {
    border-radius: 8px !important;
    border: 1px solid #E4E7EC !important;
    font-size: 0.875rem !important;
}

/* Divider */
hr {
    margin: 2rem 0 !important;
    border-color: #E4E7EC !important;
    opacity: 1 !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #E4E7EC !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* Status pill */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.375rem;
    padding: 0.25rem 0.625rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 500;
    background: #ECFDF3;
    color: #027A48;
    border: 1px solid #ABEFC6;
}
.status-pill.scenario-a { background: #EEF4FF; color: #3538CD; border-color: #C7D7FE; }
.status-pill.scenario-b { background: #FFF6ED; color: #B93815; border-color: #FEDF89; }

/* Section header with accent */
.section-title {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 1rem 0 1rem 0;
}
.section-title .bar {
    width: 4px;
    height: 24px;
    background: #635BFF;
    border-radius: 2px;
}
.section-title h3 {
    margin: 0 !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------

st.markdown("# Lumina Tower")
st.caption("Punta Cascatta · Lomas de Angelópolis, Puebla · 119 unidades residenciales · Nov 2025 – Mar 2029")

# ---------------------------------------------------------------------------
# SIDEBAR — todos los supuestos
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Supuestos")
    st.caption("Mueve las barras — todo se actualiza en vivo.")

    # ═══ ESCENARIO DE DEUDA (LA DECISIÓN PRINCIPAL) ═══
    with st.expander("🏦 Escenario de deuda del terreno", expanded=True):

        # Toggle con botones nativos (siempre visibles)
        if "scenario" not in st.session_state:
            st.session_state.scenario = "A"

        # Indicador visible del escenario activo
        if st.session_state.scenario == "A":
            badge_bg, badge_color = "#EEF4FF", "#3538CD"
            badge_text = "A · Liquidación acelerada"
            badge_sub = "$55M única en Abr 2026"
        else:
            badge_bg, badge_color = "#FFF6ED", "#B93815"
            badge_text = "B · Pago en cuotas"
            badge_sub = "$15M + $15M + $20M (mayo, agosto, diciembre)"

        st.markdown(f"""
        <div style="background: {badge_bg}; border: 2px solid {badge_color}; border-radius: 10px;
                    padding: 0.625rem 0.875rem; margin-bottom: 0.75rem;">
            <div style="font-size: 0.6875rem; color: #667085; font-weight: 600;
                        text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.125rem;">
                Escenario activo
            </div>
            <div style="font-size: 0.9375rem; font-weight: 700; color: {badge_color};">{badge_text}</div>
            <div style="font-size: 0.75rem; color: #667085; margin-top: 0.125rem;">{badge_sub}</div>
        </div>
        """, unsafe_allow_html=True)

        cA, cB = st.columns(2)
        with cA:
            if st.button(
                "A — Acelerada",
                use_container_width=True,
                type="primary" if st.session_state.scenario == "A" else "secondary",
                key="sc_btn_a",
            ):
                st.session_state.scenario = "A"
                st.rerun()
        with cB:
            if st.button(
                "B — Cuotas",
                use_container_width=True,
                type="primary" if st.session_state.scenario == "B" else "secondary",
                key="sc_btn_b",
            ):
                st.session_state.scenario = "B"
                st.rerun()

        scenario_code = st.session_state.scenario

        st.markdown("---")

        if scenario_code == "A":
            st.caption("**Deuda única — Terreno**")
            debt_a_principal = st.number_input(
                "Principal (MXN)", min_value=0, max_value=100_000_000,
                value=55_000_000, step=1_000_000, key="da_p",
            )
            tiie_a = st.slider("TIIE %", 5.0, 12.0, 7.35, 0.05, key="da_t")
            spread_a = st.slider("Spread %", 1.0, 6.0, 3.50, 0.25, key="da_s")
            plazo_a = st.slider("Plazo (meses)", 12, 60, 36, 6, key="da_n")

            # Defaults para B (no usados pero necesarios para no romper)
            debt_b1 = 15_000_000; debt_b2 = 15_000_000; debt_b3 = 20_000_000
            tiie_b = 7.35; spread_b = 3.50; plazo_b = 36

        else:
            st.caption("**Deuda 1 — Mayo 2026**")
            debt_b1 = st.number_input("Principal (MXN)", value=15_000_000, step=1_000_000, key="db1")
            st.caption("**Deuda 2 — Agosto 2026**")
            debt_b2 = st.number_input("Principal (MXN)", value=15_000_000, step=1_000_000, key="db2")
            st.caption("**Deuda 3 — Diciembre 2026**")
            debt_b3 = st.number_input("Principal (MXN)", value=20_000_000, step=1_000_000, key="db3")

            st.caption("**Condiciones comunes (todas las deudas B)**")
            tiie_b = st.slider("TIIE %", 5.0, 12.0, 7.35, 0.05, key="db_t")
            spread_b = st.slider("Spread %", 1.0, 12.0, 3.50, 0.25, key="db_s")
            plazo_b = st.slider("Plazo (meses)", 12, 60, 36, 6, key="db_n")

            # Defaults para A (no usados pero necesarios para no romper)
            debt_a_principal = 55_000_000
            tiie_a = 7.35; spread_a = 3.50; plazo_a = 36

        # Siempre computar ambas tasas (fix del NameError)
        debt_a_rate = (tiie_a + spread_a) / 100
        debt_b_rate = (tiie_b + spread_b) / 100

        st.markdown("---")
        st.caption("**Deuda de construcción — siempre activa**")
        debt_c_principal = st.number_input(
            "Principal (MXN)", min_value=0, max_value=100_000_000,
            value=27_000_000, step=1_000_000, key="dc_p",
        )

        # Selector de fecha de contratación
        all_months = month_labels()
        def _fmt_month(m):
            meses = ['Ene','Feb','Mar','Abr','May','Jun','Jul','Ago','Sep','Oct','Nov','Dic']
            y, mm = m.split('-')
            return f"{meses[int(mm)-1]} {y}"
        month_options_display = [_fmt_month(m) for m in all_months]
        default_month_idx = all_months.index("2027-07")
        selected_label = st.selectbox(
            "Fecha de contratación",
            options=month_options_display,
            index=default_month_idx,
            key="dc_date",
            help="Mes en el que se desembolsa la deuda de construcción",
        )
        debt_c_start_idx = month_options_display.index(selected_label)

        tiie_c = st.slider("TIIE %", 5.0, 12.0, 7.35, 0.05, key="dc_t")
        spread_c = st.slider("Spread %", 1.0, 6.0, 3.00, 0.25, key="dc_s")
        plazo_c = st.slider("Plazo (meses)", 12, 60, 36, 6, key="dc_n")
        debt_c_rate = (tiie_c + spread_c) / 100

    # ═══ PRECIOS Y VENTAS ═══
    with st.expander("💰 Precios y ventas", expanded=True):
        price_uplift_int = st.slider(
            "Incremento de precio vs precio promedio",
            min_value=-10, max_value=25, value=5, step=1, format="%+d%%",
        )
        price_uplift = price_uplift_int / 100

        sales_per_month = st.slider(
            "Ventas de unidades/mes",
            min_value=1.0, max_value=6.0, value=3.5, step=0.25,
        )

        enganche_int = st.slider(
            "Enganche base (1er bracket, <Nov 2026)",
            min_value=15, max_value=40, value=25, step=1, format="%d%%",
            help="Segundo bracket (ventas desde Nov 2026) = base + 5 p.p. automáticamente",
        )
        enganche_pct = enganche_int / 100
        st.caption(f"→ 2º bracket (ventas desde Nov 2026): **{enganche_int + 5}%**")

        liquidacion_int = st.slider(
            "Liquidación base (1er bracket, <Feb 2027)",
            min_value=35, max_value=65, value=50, step=1, format="%d%%",
            help="Segundo bracket (ventas desde Feb 2027) = base + 5 p.p. automáticamente",
        )
        liquidacion_pct = liquidacion_int / 100
        st.caption(f"→ 2º bracket (ventas desde Feb 2027): **{liquidacion_int + 5}%**")

    # ═══ CONSTRUCCIÓN (DETALLE) ═══
    with st.expander("🔨 Costos de construcción", expanded=False):
        st.caption("Ajusta m² o $/m² por categoría")

        st.markdown("**Sup. Interior**")
        interior_m2 = st.slider("m²", 8000.0, 14000.0, 11045.3, 50.0, key="int_m2", format="%.0f")
        interior_cost = st.slider("$/m²", 10000, 18000, 13775, 100, key="int_c", format="%d")
        st.caption(f"Subtotal: ${interior_m2 * interior_cost / 1e6:.1f}M")

        st.markdown("**Terrazas**")
        terrazas_m2 = st.slider("m²", 1500.0, 4000.0, 2396.3, 25.0, key="ter_m2", format="%.0f")
        terrazas_cost = st.slider("$/m²", 7000, 15000, 11000, 100, key="ter_c", format="%d")
        st.caption(f"Subtotal: ${terrazas_m2 * terrazas_cost / 1e6:.1f}M")

        st.markdown("**Servicios**")
        servicios_m2 = st.slider("m²", 800.0, 2500.0, 1438.6, 25.0, key="srv_m2", format="%.0f")
        servicios_cost = st.slider("$/m²", 7000, 14000, 10500, 100, key="srv_c", format="%d")
        st.caption(f"Subtotal: ${servicios_m2 * servicios_cost / 1e6:.1f}M")

        st.markdown("**Amenidades**")
        amenidades_m2 = st.slider("m²", 30.0, 150.0, 60.2, 5.0, key="am_m2", format="%.0f")
        amenidades_cost = st.slider("$/m²", 8000, 16000, 12000, 100, key="am_c", format="%d")
        st.caption(f"Subtotal: ${amenidades_m2 * amenidades_cost / 1e6:.1f}M")

    construction_breakdown = {
        "interior":    {"m2": interior_m2,   "cost_per_m2": interior_cost,   "label": "Sup. Interior"},
        "terrazas":    {"m2": terrazas_m2,   "cost_per_m2": terrazas_cost,   "label": "Terrazas"},
        "servicios":   {"m2": servicios_m2,  "cost_per_m2": servicios_cost,  "label": "Servicios"},
        "amenidades":  {"m2": amenidades_m2, "cost_per_m2": amenidades_cost, "label": "Amenidades"},
    }

    # ═══ OTROS COSTOS ═══
    with st.expander("🏷️ Otros costos", expanded=False):
        commission_float = st.slider(
            "Comisión de ventas",
            min_value=2.0, max_value=8.0, value=5.2, step=0.1, format="%.1f%%",
        )
        commission_pct = commission_float / 100

        marketing_monthly = st.number_input(
            "Marketing (mensual base, MXN)",
            min_value=0, max_value=500_000, value=150_000, step=10_000,
        )
        admin_monthly = st.number_input(
            "Administración (mensual, MXN)",
            min_value=0, max_value=1_000_000, value=340_000, step=10_000,
        )
        pm_monthly = st.number_input(
            "Dirección de proyecto (mensual, MXN)",
            min_value=0, max_value=500_000, value=130_000, step=10_000,
        )

    # ═══ APORTES DE CAPITAL ═══
    with st.expander("💵 Aportes de capital", expanded=False):
        eq_nov25 = st.number_input("Nov 2025 (MXN)", value=8_000_000, step=1_000_000)
        eq_dec25 = st.number_input("Dic 2025 (MXN)", value=12_000_000, step=1_000_000)
        eq_jul27 = st.number_input("Jul 2027 (MXN)", value=6_000_000, step=1_000_000)

# ---------------------------------------------------------------------------
# CÁLCULOS
# ---------------------------------------------------------------------------

units = build_unit_inventory()
revenue = build_revenue_schedule(
    units,
    price_uplift_pct=price_uplift,
    sales_per_month=sales_per_month,
    enganche_pct_base=enganche_pct,
    liquidacion_pct_base=liquidacion_pct,
    commission_pct=commission_pct,
)
costs = build_cost_schedule(
    construction_breakdown=construction_breakdown,
    land_scenario=scenario_code,
    marketing_monthly=marketing_monthly,
    admin_monthly=admin_monthly,
    pm_monthly=pm_monthly,
    commissions_array=revenue["commissions"].values,
)
debt = build_debt_schedule(
    land_scenario=scenario_code,
    debt_a_principal=debt_a_principal,
    debt_a_annual_rate=debt_a_rate,
    debt_a_months=plazo_a,
    debt_b1_principal=debt_b1,
    debt_b2_principal=debt_b2,
    debt_b3_principal=debt_b3,
    debt_b_annual_rate=debt_b_rate,
    debt_b_months=plazo_b,
    debt_constr_principal=debt_c_principal,
    debt_constr_annual_rate=debt_c_rate,
    debt_constr_months=plazo_c,
    debt_constr_start_month_idx=debt_c_start_idx,
)
equity = build_equity_schedule(
    equity_nov2025=eq_nov25,
    equity_dec2025=eq_dec25,
    equity_jul2027=eq_jul27,
)
cash_flow = build_cash_flow(revenue, costs, debt, equity)
kpis = compute_kpis(cash_flow, revenue, costs, debt, equity, units, price_uplift)

# ---------------------------------------------------------------------------
# HEADER: Indicador de escenario
# ---------------------------------------------------------------------------

pill_class = "scenario-a" if scenario_code == "A" else "scenario-b"
pill_label = "Escenario A · Liquidación acelerada" if scenario_code == "A" else "Escenario B · Pago en cuotas"
total_debt_principal = (
    debt_a_principal if scenario_code == "A"
    else (debt_b1 + debt_b2 + debt_b3)
)

st.markdown(
    f"""
    <div style="display: flex; gap: 0.5rem; align-items: center; margin: 0.5rem 0 1.5rem 0;">
        <span class="status-pill {pill_class}">● {pill_label}</span>
        <span class="status-pill" style="background: #F9FAFB; color: #475467; border-color: #E4E7EC;">
            Deuda terreno: ${total_debt_principal/1e6:.0f}M
        </span>
        <span class="status-pill" style="background: #F9FAFB; color: #475467; border-color: #E4E7EC;">
            Construcción total: ${total_construction_cost(construction_breakdown)/1e6:.1f}M
        </span>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------------------------
# KPI STRIP — 2 filas × 3 tiles
# ---------------------------------------------------------------------------

def fmt_M(v, decimals=1):
    return f"${v:,.{decimals}f}M"

def fmt_pct(v, decimals=1):
    return f"{v:,.{decimals}f}%" if v is not None else "—"

# Fila 1: resultados financieros (4 tiles)
costo_total_deudas = kpis["total_debt_drawn_M"] + kpis["total_interest_M"]

r1c1, r1c2, r1c3, r1c4 = st.columns(4)
r1c1.metric("Venta total", fmt_M(kpis["total_revenue_M"]))
r1c2.metric("Utilidad neta", fmt_M(kpis["net_profit_M"]))
r1c3.metric("Margen neto", fmt_pct(kpis["net_margin_pct"]))
r1c4.metric(
    "Costo total deudas",
    fmt_M(costo_total_deudas),
    delta=f"Capital ${kpis['total_debt_drawn_M']:,.0f}M + Intereses ${kpis['total_interest_M']:,.1f}M",
    delta_color="off",
)

# Fila 2: salud de caja (3 tiles)
r2c1, r2c2, r2c3 = st.columns(3)
r2c1.metric(
    "Caja mínima",
    fmt_M(kpis["min_cash_M"]),
    delta="⚠️ negativa" if kpis["min_cash_M"] < 0 else "positiva",
    delta_color="inverse" if kpis["min_cash_M"] < 0 else "normal",
)
r2c2.metric(
    "Meses con caja negativa",
    f"{kpis['months_negative_cash']}",
    delta=f"de {N_MONTHS} meses",
    delta_color="off",
)
r2c3.metric("Caja máxima", fmt_M(kpis["peak_cash_M"]))

# Download button for Excel export
st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
try:
    excel_bytes = export_to_excel_bytes(
        revenue, costs, cash_flow, debt, equity, units, kpis, scenario_code
    )
    dl_col1, dl_col2, dl_col3 = st.columns([1, 1, 4])
    with dl_col1:
        st.download_button(
            label="📊  Descargar a Excel",
            data=excel_bytes,
            file_name=f"Lumina_Tower_Escenario_{scenario_code}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
except ImportError:
    st.caption("⚠️ Para descargar a Excel, instala openpyxl: `pip install openpyxl`")

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------

tab_dash, tab_compare, tab_cf, tab_rev, tab_costs, tab_debt, tab_sens, tab_units = st.tabs([
    "Tablero",
    "A vs B",
    "Flujo de caja",
    "Ingresos",
    "Costos",
    "Deuda",
    "Sensibilidad",
    "Unidades",
])

# Paleta de colores Stripe/Ramp
C_PRIMARY   = "#635BFF"   # morado Stripe
C_SUCCESS   = "#12B76A"   # verde
C_WARNING   = "#F79009"   # naranja
C_DANGER    = "#F04438"   # rojo
C_INFO      = "#06AED4"   # cyan
C_NEUTRAL   = "#475467"
C_BG        = "#FFFFFF"
C_GRID      = "#F2F4F7"

CHART_PALETTE = [C_PRIMARY, C_SUCCESS, C_WARNING, C_DANGER, C_INFO,
                 "#EE46BC", "#7A5AF8", "#2E90FA", "#85888E", "#32D583"]

def style_fig(fig, height=380, show_legend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor=C_BG,
        paper_bgcolor=C_BG,
        font=dict(family="Inter, sans-serif", size=12, color=C_NEUTRAL),
        legend=dict(orientation="h", y=-0.2, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11)) if show_legend else dict(visible=False),
        hoverlabel=dict(bgcolor="white", bordercolor=C_GRID, font_family="Inter"),
    )
    fig.update_xaxes(
        showgrid=False, tickangle=-45,
        tickfont=dict(size=10, color=C_NEUTRAL),
        linecolor=C_GRID,
    )
    fig.update_yaxes(
        gridcolor=C_GRID, tickformat=",.0s",
        tickfont=dict(size=10, color=C_NEUTRAL),
        linecolor=C_GRID, zeroline=True, zerolinecolor=C_GRID,
    )
    return fig

# ---------------- Tablero ----------------
with tab_dash:
    colL, colR = st.columns([3, 2])

    with colL:
        st.markdown("<div class='section-title'><div class='bar'></div><h3>Caja acumulada</h3></div>", unsafe_allow_html=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=cash_flow["month"], y=cash_flow["cumulative_cash"],
            mode="lines", fill="tozeroy",
            line=dict(color=C_PRIMARY, width=3),
            fillcolor="rgba(99, 91, 255, 0.12)",
            name="Caja acumulada",
            hovertemplate="%{x}<br>%{y:$,.0f}<extra></extra>",
        ))
        fig2.add_hline(y=0, line_dash="dash", line_color=C_DANGER, line_width=1)
        fig2.update_layout(yaxis_title="MXN")
        style_fig(fig2, height=420, show_legend=False)
        st.plotly_chart(fig2, use_container_width=True)

    with colR:
        st.markdown("<div class='section-title'><div class='bar'></div><h3>Flujo mensual (neto)</h3></div>", unsafe_allow_html=True)

        # Bar stack completo con TODOS los componentes (entradas + salidas)
        fig = go.Figure()
        # Entradas (positivas)
        fig.add_trace(go.Bar(
            x=cash_flow["month"], y=cash_flow["gross_revenue"],
            name="Ingresos", marker_color=C_SUCCESS, opacity=0.9,
        ))
        fig.add_trace(go.Bar(
            x=cash_flow["month"], y=cash_flow["debt_drawn"],
            name="Deuda desembolsada", marker_color=C_INFO, opacity=0.85,
        ))
        fig.add_trace(go.Bar(
            x=cash_flow["month"], y=cash_flow["equity_in"],
            name="Aporte capital", marker_color=C_PRIMARY, opacity=0.85,
        ))
        # Salidas (negativas)
        fig.add_trace(go.Bar(
            x=cash_flow["month"], y=-cash_flow["operating_costs"],
            name="Costos operativos", marker_color=C_DANGER, opacity=0.85,
        ))
        fig.add_trace(go.Bar(
            x=cash_flow["month"], y=-cash_flow["debt_service"],
            name="Servicio de deuda", marker_color=C_WARNING, opacity=0.85,
        ))
        # Línea del flujo neto encima
        fig.add_trace(go.Scatter(
            x=cash_flow["month"], y=cash_flow["net_cash_flow"],
            name="Flujo neto", mode="lines+markers",
            line=dict(color="#0A0E27", width=2),
            marker=dict(size=4, color="#0A0E27"),
        ))
        fig.update_layout(barmode="relative", yaxis_title="MXN")
        style_fig(fig, height=420)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Resumen en cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div style="background: white; border: 1px solid #E4E7EC; border-radius: 12px; padding: 1.25rem 1.5rem;">
            <div style="font-size: 0.75rem; font-weight: 600; color: #635BFF; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.75rem;">Escala</div>
            <div style="font-size: 0.875rem; color: #475467; line-height: 1.8;">
                GDV: <b style="color: #0A0E27;">{fmt_M(kpis['total_gdv_M'])}</b><br>
                Venta total: <b style="color: #0A0E27;">{fmt_M(kpis['total_revenue_M'])}</b><br>
                Costos totales: <b style="color: #0A0E27;">{fmt_M(kpis['total_costs_M'])}</b><br>
                Interés: <b style="color: #0A0E27;">{fmt_M(kpis['total_interest_M'])}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div style="background: white; border: 1px solid #E4E7EC; border-radius: 12px; padding: 1.25rem 1.5rem;">
            <div style="font-size: 0.75rem; font-weight: 600; color: #12B76A; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.75rem;">Retornos</div>
            <div style="font-size: 0.875rem; color: #475467; line-height: 1.8;">
                Utilidad neta: <b style="color: #0A0E27;">{fmt_M(kpis['net_profit_M'])}</b><br>
                Margen neto: <b style="color: #0A0E27;">{fmt_pct(kpis['net_margin_pct'])}</b><br>
                ROI sobre capital: <b style="color: #0A0E27;">{fmt_pct(kpis['roi_pct'])}</b><br>
                TIR equity: <b style="color: #0A0E27;">{fmt_pct(kpis['equity_irr_pct'])}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div style="background: white; border: 1px solid #E4E7EC; border-radius: 12px; padding: 1.25rem 1.5rem;">
            <div style="font-size: 0.75rem; font-weight: 600; color: #F79009; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.75rem;">Capital e inventario</div>
            <div style="font-size: 0.875rem; color: #475467; line-height: 1.8;">
                Capital total: <b style="color: #0A0E27;">{fmt_M(kpis['total_equity_M'])}</b><br>
                Deuda desembolsada: <b style="color: #0A0E27;">{fmt_M(kpis['total_debt_drawn_M'])}</b><br>
                Servicio de deuda: <b style="color: #0A0E27;">{fmt_M(kpis['total_debt_service_M'])}</b><br>
                Unidades: <b style="color: #0A0E27;">{kpis['units_sold']}/{kpis['units_total']} vendidas</b>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ---------------- A vs B (Comparación) ----------------
with tab_compare:
    st.markdown("<div class='section-title'><div class='bar'></div><h3>Escenario A vs Escenario B — lado a lado</h3></div>", unsafe_allow_html=True)
    st.caption("Mismos supuestos operativos (precios, ventas, construcción, etc.) cambiando sólo la estructura de deuda del terreno.")

    # Construye los params comunes desde el estado actual
    common_params = dict(
        price_uplift_pct=price_uplift,
        sales_per_month=sales_per_month,
        enganche_pct_base=enganche_pct,
        liquidacion_pct_base=liquidacion_pct,
        commission_pct=commission_pct,
        construction_breakdown=construction_breakdown,
        marketing_monthly=marketing_monthly,
        admin_monthly=admin_monthly,
        pm_monthly=pm_monthly,
        debt_a_principal=debt_a_principal,
        debt_a_annual_rate=debt_a_rate,
        debt_a_months=plazo_a,
        debt_b1_principal=debt_b1,
        debt_b2_principal=debt_b2,
        debt_b3_principal=debt_b3,
        debt_b_annual_rate=debt_b_rate,
        debt_b_months=plazo_b,
        debt_constr_principal=debt_c_principal,
        debt_constr_annual_rate=debt_c_rate,
        debt_constr_months=plazo_c,
        debt_constr_start_month_idx=debt_c_start_idx,
        equity_nov2025=eq_nov25,
        equity_dec2025=eq_dec25,
        equity_jul2027=eq_jul27,
    )

    out_A = run_model(units, land_scenario="A", **common_params)
    out_B = run_model(units, land_scenario="B", **common_params)
    k_A, k_B = out_A["kpis"], out_B["kpis"]

    # Tabla comparativa de KPIs
    metric_rows = [
        ("Venta total",             f"${k_A['total_revenue_M']:,.1f}M",      f"${k_B['total_revenue_M']:,.1f}M"),
        ("Utilidad neta",           f"${k_A['net_profit_M']:,.1f}M",         f"${k_B['net_profit_M']:,.1f}M"),
        ("Margen neto",             f"{k_A['net_margin_pct']:,.1f}%",        f"{k_B['net_margin_pct']:,.1f}%"),
        ("Costo total deudas",      f"${k_A['total_debt_drawn_M']+k_A['total_interest_M']:,.1f}M",
                                    f"${k_B['total_debt_drawn_M']+k_B['total_interest_M']:,.1f}M"),
        ("Capital desembolsado",    f"${k_A['total_debt_drawn_M']:,.1f}M",   f"${k_B['total_debt_drawn_M']:,.1f}M"),
        ("Intereses totales",       f"${k_A['total_interest_M']:,.1f}M",     f"${k_B['total_interest_M']:,.1f}M"),
        ("Caja mínima",             f"${k_A['min_cash_M']:,.1f}M",           f"${k_B['min_cash_M']:,.1f}M"),
        ("Caja máxima",             f"${k_A['peak_cash_M']:,.1f}M",          f"${k_B['peak_cash_M']:,.1f}M"),
        ("Meses con caja negativa", f"{k_A['months_negative_cash']}",         f"{k_B['months_negative_cash']}"),
        ("ROI sobre capital",       f"{k_A['roi_pct']:,.1f}%",               f"{k_B['roi_pct']:,.1f}%"),
        ("TIR equity anual",
         f"{k_A['equity_irr_pct']:,.1f}%" if k_A['equity_irr_pct'] is not None else "—",
         f"{k_B['equity_irr_pct']:,.1f}%" if k_B['equity_irr_pct'] is not None else "—"),
    ]

    # Calcular "ganador" por KPI (para colorear)
    def _ab_winner(label, a_num, b_num):
        """Retorna 'A', 'B' o '=' según quién gana (mayor o menor según el KPI)."""
        if abs(a_num - b_num) < 0.01:
            return "="
        # Menor es mejor para: costo deudas, intereses, meses negativa, capital desemb. (usan "menos")
        # Mayor es mejor para el resto
        if label in ("Costo total deudas", "Capital desembolsado", "Intereses totales", "Meses con caja negativa"):
            return "A" if a_num < b_num else "B"
        # Caja mínima: mayor es mejor (menos negativa)
        # Resto: mayor es mejor
        return "A" if a_num > b_num else "B"

    # KPIs numéricos para comparación
    numeric_pairs = [
        ("Venta total", k_A['total_revenue_M'], k_B['total_revenue_M']),
        ("Utilidad neta", k_A['net_profit_M'], k_B['net_profit_M']),
        ("Margen neto", k_A['net_margin_pct'], k_B['net_margin_pct']),
        ("Costo total deudas", k_A['total_debt_drawn_M']+k_A['total_interest_M'], k_B['total_debt_drawn_M']+k_B['total_interest_M']),
        ("Capital desembolsado", k_A['total_debt_drawn_M'], k_B['total_debt_drawn_M']),
        ("Intereses totales", k_A['total_interest_M'], k_B['total_interest_M']),
        ("Caja mínima", k_A['min_cash_M'], k_B['min_cash_M']),
        ("Caja máxima", k_A['peak_cash_M'], k_B['peak_cash_M']),
        ("Meses con caja negativa", k_A['months_negative_cash'], k_B['months_negative_cash']),
        ("ROI sobre capital", k_A['roi_pct'], k_B['roi_pct']),
    ]
    winners = {lbl: _ab_winner(lbl, a, b) for (lbl, a, b) in numeric_pairs}

    # Tabla HTML custom con highlighting
    rows_html = ""
    for (label, a_str, b_str) in metric_rows:
        w = winners.get(label, "=")
        a_style = "background:#E8F8EE;font-weight:700;" if w == "A" else ""
        b_style = "background:#E8F8EE;font-weight:700;" if w == "B" else ""
        rows_html += f"""
        <tr>
            <td style="padding:0.625rem 0.875rem;color:#475467;border-bottom:1px solid #F2F4F7;">{label}</td>
            <td style="padding:0.625rem 0.875rem;color:#0A0E27;border-bottom:1px solid #F2F4F7;text-align:right;{a_style}">{a_str}</td>
            <td style="padding:0.625rem 0.875rem;color:#0A0E27;border-bottom:1px solid #F2F4F7;text-align:right;{b_style}">{b_str}</td>
        </tr>
        """

    st.markdown(f"""
    <table style="width:100%;border-collapse:collapse;background:white;border:1px solid #E4E7EC;border-radius:12px;overflow:hidden;margin-top:0.5rem;">
        <thead>
            <tr style="background:#F9FAFB;">
                <th style="padding:0.75rem 0.875rem;text-align:left;font-size:0.75rem;color:#667085;text-transform:uppercase;letter-spacing:0.04em;border-bottom:1px solid #E4E7EC;">Métrica</th>
                <th style="padding:0.75rem 0.875rem;text-align:right;font-size:0.75rem;color:#3538CD;text-transform:uppercase;letter-spacing:0.04em;border-bottom:1px solid #E4E7EC;">Escenario A</th>
                <th style="padding:0.75rem 0.875rem;text-align:right;font-size:0.75rem;color:#B93815;text-transform:uppercase;letter-spacing:0.04em;border-bottom:1px solid #E4E7EC;">Escenario B</th>
            </tr>
        </thead>
        <tbody>{rows_html}</tbody>
    </table>
    """, unsafe_allow_html=True)

    st.caption("Celdas verdes = mejor resultado entre los dos escenarios.")

    # Gráfica: caja acumulada A vs B overlay
    st.markdown("<div class='section-title' style='margin-top:2rem;'><div class='bar'></div><h3>Caja acumulada: ambos escenarios</h3></div>", unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=out_A["cash_flow"]["month"], y=out_A["cash_flow"]["cumulative_cash"] / 1e6,
        mode="lines", name="Escenario A",
        line=dict(color="#3538CD", width=3),
        hovertemplate="A<br>%{x}<br>$%{y:+,.1f}M<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=out_B["cash_flow"]["month"], y=out_B["cash_flow"]["cumulative_cash"] / 1e6,
        mode="lines", name="Escenario B",
        line=dict(color="#B93815", width=3, dash="solid"),
        hovertemplate="B<br>%{x}<br>$%{y:+,.1f}M<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="#98A2B3", line_width=1)
    fig.update_layout(yaxis_title="Caja acumulada (MXN M)")
    style_fig(fig, height=400)
    st.plotly_chart(fig, use_container_width=True)


# ---------------- Flujo de caja ----------------
with tab_cf:
    st.markdown("<div class='section-title'><div class='bar'></div><h3>Flujo de caja mensual</h3></div>", unsafe_allow_html=True)
    st.caption("**Barras:** flujo neto del mes · verde = entra más · rojo = sale más · **Línea morada:** caja acumulada · *pasa el cursor sobre una barra para ver desglose*")

    net = cash_flow["net_cash_flow"]
    bar_colors = [C_SUCCESS if v >= 0 else C_DANGER for v in net]

    fig = go.Figure()

    # Barras netas color-coded con hover detallado
    fig.add_trace(go.Bar(
        x=cash_flow["month"], y=net / 1e6,
        name="Flujo neto", marker_color=bar_colors, opacity=0.85,
        customdata=np.column_stack([
            cash_flow["gross_revenue"] / 1e6,
            cash_flow["debt_drawn"] / 1e6,
            cash_flow["equity_in"] / 1e6,
            -cash_flow["operating_costs"] / 1e6,
            -cash_flow["debt_service"] / 1e6,
        ]),
        hovertemplate=(
            "<b>%{x}</b><br>"
            "━━━━━━━━━━━━━━<br>"
            "Ingresos brutos:  <b>$%{customdata[0]:+,.1f}M</b><br>"
            "Deuda desemb.:    <b>$%{customdata[1]:+,.1f}M</b><br>"
            "Aporte capital:   <b>$%{customdata[2]:+,.1f}M</b><br>"
            "Costos operativos:<b>$%{customdata[3]:+,.1f}M</b><br>"
            "Servicio deuda:   <b>$%{customdata[4]:+,.1f}M</b><br>"
            "━━━━━━━━━━━━━━<br>"
            "<b>FLUJO NETO:     $%{y:+,.1f}M</b>"
            "<extra></extra>"
        ),
    ))

    # Línea de caja acumulada (eje Y secundario)
    fig.add_trace(go.Scatter(
        x=cash_flow["month"], y=cash_flow["cumulative_cash"] / 1e6,
        name="Caja acumulada", mode="lines",
        line=dict(color=C_PRIMARY, width=3),
        yaxis="y2",
        hovertemplate="%{x}<br>Caja acum.: <b>$%{y:+,.1f}M</b><extra></extra>",
    ))

    fig.add_hline(y=0, line_dash="dot", line_color="#98A2B3", line_width=1)

    fig.update_layout(
        yaxis=dict(title="Flujo neto mensual (MXN M)", gridcolor=C_GRID),
        yaxis2=dict(title="Caja acumulada (MXN M)", overlaying="y", side="right",
                    showgrid=False, zeroline=False),
    )
    style_fig(fig, height=500)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Ver tabla mensual completa"):
        display_df = cash_flow.copy().rename(columns={
            "month": "Mes", "gross_revenue": "Ingresos brutos",
            "operating_costs": "Costos operativos", "debt_service": "Servicio deuda",
            "operating_cf": "Flujo operativo", "equity_in": "Aporte capital",
            "debt_drawn": "Deuda desembolsada", "net_cash_flow": "Flujo neto",
            "cumulative_cash": "Caja acumulada",
        })
        for col in display_df.columns[1:]:
            display_df[col] = (display_df[col] / 1e6).round(2)
        st.dataframe(display_df, use_container_width=True, height=400)
        st.caption("Todos los valores en millones de MXN.")


# ---------------- Ingresos ----------------
with tab_rev:
    st.markdown("<div class='section-title'><div class='bar'></div><h3>Ingresos por mes</h3></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=revenue["month"], y=revenue["gross_revenue"],
                             marker_color=C_SUCCESS, name="Ingresos brutos", opacity=0.9))
        fig.update_layout(yaxis_title="MXN")
        style_fig(fig, height=340, show_legend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        cum_rev = revenue["gross_revenue"].cumsum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=revenue["month"], y=cum_rev, mode="lines",
                                 fill="tozeroy", line=dict(color=C_PRIMARY, width=2.5),
                                 fillcolor="rgba(99, 91, 255, 0.12)",
                                 name="Ingresos acumulados"))
        fig.update_layout(yaxis_title="MXN")
        style_fig(fig, height=340, show_legend=False)
        st.plotly_chart(fig, use_container_width=True)

    total_rev = revenue["gross_revenue"].sum()
    avg_price = units["base_price"].mean() * (1 + price_uplift)
    st.markdown(f"""
    <div style="background: #F9FAFB; border-left: 3px solid #635BFF; padding: 0.75rem 1rem; border-radius: 6px; margin-top: 0.5rem;">
        <div style="font-size: 0.8125rem; color: #475467; line-height: 1.6;">
            <b style="color: #0A0E27;">Mecánica:</b>
            {len(units)} unidades · precio promedio {fmt_M(avg_price/1e6, 2)} → {fmt_M(total_rev/1e6)} totales.<br>
            Pago: {enganche_int}% enganche (→ {enganche_int+5}% desde Nov 2026) + 24 mensualidades + {liquidacion_int}% liquidación (→ {liquidacion_int+5}% desde Feb 2027)
        </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- Costos ----------------
with tab_costs:
    st.markdown("<div class='section-title'><div class='bar'></div><h3>Desglose de costos</h3></div>", unsafe_allow_html=True)

    cost_categories = [c for c in costs.columns if c not in ["month", "total_costs"]]
    totals_by_cat = {COST_LABELS.get(c, c): costs[c].sum() / 1e6 for c in cost_categories}
    totals_df = pd.DataFrame({
        "Categoría": list(totals_by_cat.keys()),
        "Total (M MXN)": list(totals_by_cat.values()),
    }).sort_values("Total (M MXN)", ascending=True)

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Total por categoría**")
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=totals_df["Categoría"], x=totals_df["Total (M MXN)"],
            orientation="h",
            marker_color=CHART_PALETTE[:len(totals_df)],
            text=[f"${v:,.1f}M" for v in totals_df["Total (M MXN)"]],
            textposition="outside",
        ))
        fig.update_layout(xaxis_title="MXN millones", showlegend=False)
        style_fig(fig, height=450, show_legend=False)
        fig.update_xaxes(tickformat=",.0f")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("**Costos mensuales apilados**")
        fig = go.Figure()
        for i, cat in enumerate(cost_categories):
            fig.add_trace(go.Bar(
                x=costs["month"], y=costs[cat], name=COST_LABELS.get(cat, cat),
                marker_color=CHART_PALETTE[i % len(CHART_PALETTE)], opacity=0.9,
            ))
        fig.update_layout(barmode="stack", yaxis_title="MXN")
        style_fig(fig, height=450)
        st.plotly_chart(fig, use_container_width=True)

    # Desglose construcción
    st.markdown("<div class='section-title'><div class='bar'></div><h3>Detalle de construcción</h3></div>", unsafe_allow_html=True)
    constr_df = pd.DataFrame([
        {"Categoría": v["label"], "m²": v["m2"], "$/m²": v["cost_per_m2"],
         "Total": v["m2"] * v["cost_per_m2"]}
        for v in construction_breakdown.values()
    ])
    total_row = pd.DataFrame([{
        "Categoría": "**Total**",
        "m²": constr_df["m²"].sum(),
        "$/m²": "",
        "Total": constr_df["Total"].sum(),
    }])
    display_constr = pd.concat([constr_df, total_row], ignore_index=True)
    st.dataframe(
        display_constr, use_container_width=True, hide_index=True,
        column_config={
            "Categoría": "Categoría",
            "m²": st.column_config.NumberColumn("m²", format="%.1f"),
            "$/m²": st.column_config.NumberColumn("$/m²", format="$%d"),
            "Total": st.column_config.NumberColumn("Total (MXN)", format="$%d"),
        },
    )


# ---------------- Deuda ----------------
with tab_debt:
    st.markdown(f"<div class='section-title'><div class='bar'></div><h3>Deudas del proyecto — {pill_label}</h3></div>", unsafe_allow_html=True)

    # Mostrar cada deuda de terreno
    for i, d in enumerate(debt["land_debts"]):
        label = debt["land_debt_labels"][i]
        principal = d["disbursement"].max()
        monthly_max = d["payment"].max()
        total_interest = d["interest"].sum()

        st.markdown(f"**{label}**")
        cA, cB, cC = st.columns([1, 1, 2])
        cA.metric("Pago máx mensual", fmt_M(monthly_max/1e6, 2))
        cB.metric("Interés total", fmt_M(total_interest/1e6, 2))

        with cC:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=d["month"], y=d["interest"], name="Interés",
                                 marker_color=C_DANGER, opacity=0.85))
            fig.add_trace(go.Bar(x=d["month"], y=d["principal_repaid"], name="Capital",
                                 marker_color=C_PRIMARY, opacity=0.85))
            fig.add_trace(go.Scatter(x=d["month"], y=d["balance_eop"], name="Saldo",
                                     line=dict(color="#0A0E27", width=2), yaxis="y2"))
            fig.update_layout(
                barmode="stack",
                yaxis=dict(title="Pago", tickformat=",.0s", gridcolor=C_GRID),
                yaxis2=dict(title="Saldo", overlaying="y", side="right",
                            tickformat=",.0s", showgrid=False),
            )
            style_fig(fig, height=220)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Deuda de construcción
    st.markdown("---")
    st.markdown(f"**Deuda de construcción — ${debt_c_principal/1e6:.0f}M, {selected_label}**")
    d = debt["construction_debt"]
    cA, cB, cC = st.columns([1, 1, 2])
    cA.metric("Pago máx mensual", fmt_M(d["payment"].max()/1e6, 2))
    cB.metric("Interés total", fmt_M(d["interest"].sum()/1e6, 2))

    with cC:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=d["month"], y=d["interest"], name="Interés",
                             marker_color=C_DANGER, opacity=0.85))
        fig.add_trace(go.Bar(x=d["month"], y=d["principal_repaid"], name="Capital",
                             marker_color=C_PRIMARY, opacity=0.85))
        fig.add_trace(go.Scatter(x=d["month"], y=d["balance_eop"], name="Saldo",
                                 line=dict(color="#0A0E27", width=2), yaxis="y2"))
        fig.update_layout(
            barmode="stack",
            yaxis=dict(title="Pago", tickformat=",.0s", gridcolor=C_GRID),
            yaxis2=dict(title="Saldo", overlaying="y", side="right",
                        tickformat=",.0s", showgrid=False),
        )
        style_fig(fig, height=220)
        st.plotly_chart(fig, use_container_width=True)


# ---------------- Sensibilidad ----------------
with tab_sens:
    st.markdown("<div class='section-title'><div class='bar'></div><h3>Margen neto % — sensibilidad 2D</h3></div>", unsafe_allow_html=True)
    st.caption("Filas = incremento de precio · Columnas = multiplicador sobre costo de construcción")

    with st.spinner("Calculando sensibilidad..."):
        price_range = [-0.05, 0.0, 0.03, 0.05, 0.08, 0.10]
        cost_range  = [-0.10, -0.05, 0.0, 0.05, 0.10]
        sens = sensitivity_table(price_range, cost_range, base_params={
            "sales_per_month": sales_per_month,
            "commission_pct": commission_pct,
            "land_scenario": scenario_code,
        })

    fig = go.Figure(data=go.Heatmap(
        z=sens.values, x=sens.columns, y=sens.index,
        colorscale=[[0, "#FEE4E2"], [0.5, "#FEF0C7"], [1, "#D1FADF"]],
        zmid=30,
        text=[[f"{v:.1f}%" for v in row] for row in sens.values],
        texttemplate="%{text}",
        textfont={"size": 12, "color": "#0A0E27", "family": "Inter"},
        colorbar=dict(title="Margen %", outlinewidth=0),
    ))
    fig.update_layout(
        xaxis_title="Multiplicador construcción",
        yaxis_title="Incremento precio",
    )
    style_fig(fig, height=420, show_legend=False)
    fig.update_yaxes(tickformat="", autorange="reversed")
    fig.update_xaxes(tickformat="")
    st.plotly_chart(fig, use_container_width=True)

    # =========================================================================
    # TORNADO
    # =========================================================================
    st.markdown("<div class='section-title' style='margin-top:2.5rem;'><div class='bar'></div><h3>Tornado: qué variable mueve más el margen</h3></div>", unsafe_allow_html=True)
    st.caption("Varía cada input alrededor de los valores actuales del sidebar. Cuanto más larga la barra, mayor el impacto sobre el margen neto.")

    if st.button("▶ Generar tornado", key="torn_btn"):
        with st.spinner("Calculando sensibilidades..."):
            tornado_base = dict(
                price_uplift_pct=price_uplift,
                sales_per_month=sales_per_month,
                enganche_pct_base=enganche_pct,
                liquidacion_pct_base=liquidacion_pct,
                commission_pct=commission_pct,
                construction_multiplier=1.0,
                land_scenario=scenario_code,
                debt_a_annual_rate=debt_a_rate,
                debt_b_annual_rate=debt_b_rate,
                debt_constr_annual_rate=debt_c_rate,
            )
            tdf, base_val = tornado_analysis(tornado_base, "net_margin_pct")

        fig_t = go.Figure()
        # Barras low (rojo) y high (verde)
        fig_t.add_trace(go.Bar(
            y=tdf["variable"], x=tdf["low_delta"],
            orientation="h", name="Caso bajo",
            marker_color=C_DANGER, opacity=0.85,
            text=[f"{v:+.1f}pp" for v in tdf["low_delta"]],
            textposition="outside", textfont=dict(size=10, color=C_DANGER),
            hovertemplate="<b>%{y}</b><br>Δ margen: %{x:+.2f}pp<extra></extra>",
        ))
        fig_t.add_trace(go.Bar(
            y=tdf["variable"], x=tdf["high_delta"],
            orientation="h", name="Caso alto",
            marker_color=C_SUCCESS, opacity=0.85,
            text=[f"{v:+.1f}pp" for v in tdf["high_delta"]],
            textposition="outside", textfont=dict(size=10, color=C_SUCCESS),
            hovertemplate="<b>%{y}</b><br>Δ margen: %{x:+.2f}pp<extra></extra>",
        ))
        fig_t.add_vline(x=0, line_color="#0A0E27", line_width=1)
        fig_t.update_layout(
            barmode="overlay",
            xaxis_title=f"Impacto sobre el margen neto (puntos porcentuales) — base: {base_val:.1f}%",
            yaxis_title="",
        )
        style_fig(fig_t, height=420)
        fig_t.update_xaxes(zeroline=True, zerolinecolor="#0A0E27", zerolinewidth=1)
        st.plotly_chart(fig_t, use_container_width=True)

        st.caption("Las barras muestran el cambio en **puntos porcentuales** del margen si cada variable sube o baja respecto a su valor actual.")

    # =========================================================================
    # BREAKEVEN
    # =========================================================================
    st.markdown("<div class='section-title' style='margin-top:2.5rem;'><div class='bar'></div><h3>Breakeven calculator</h3></div>", unsafe_allow_html=True)
    st.caption("Encuentra el valor mínimo (o máximo) de una variable que cumple un objetivo de desempeño.")

    be_col1, be_col2, be_col3 = st.columns([2, 1, 1])

    with be_col1:
        be_question = st.selectbox(
            "Pregunta",
            options=[
                "¿Cuál es el precio uplift mínimo para un margen ≥ X%?",
                "¿Cuál es la absorción mínima (ventas/mes) para margen ≥ X%?",
                "¿Cuál es el precio uplift mínimo para NO tener meses con caja negativa?",
                "¿Cuál es el costo de construcción máximo (multiplicador) para margen ≥ X%?",
            ],
            key="be_q",
        )

    with be_col2:
        if "margen" in be_question:
            be_threshold = st.number_input("Margen objetivo (%)", value=35.0, min_value=0.0, max_value=60.0, step=1.0, key="be_thr")
        else:
            be_threshold = 0
            st.markdown("&nbsp;", unsafe_allow_html=True)

    with be_col3:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        be_run = st.button("🎯 Calcular", key="be_btn", use_container_width=True)

    if be_run:
        breakeven_base = dict(
            price_uplift_pct=price_uplift,
            sales_per_month=sales_per_month,
            enganche_pct_base=enganche_pct,
            liquidacion_pct_base=liquidacion_pct,
            commission_pct=commission_pct,
            construction_multiplier=1.0,
            land_scenario=scenario_code,
            debt_a_annual_rate=debt_a_rate,
            debt_b_annual_rate=debt_b_rate,
            debt_constr_annual_rate=debt_c_rate,
        )

        with st.spinner("Buscando..."):
            if "precio uplift mínimo para un margen" in be_question:
                v, val = breakeven_search(breakeven_base, "price_uplift_pct",
                                          "net_margin_pct", be_threshold, "above")
                if v is not None:
                    st.success(f"**Precio uplift mínimo: {v*100:+.1f}%** — margen resultante: {val:.2f}%")
                else:
                    st.warning("No se encontró un valor en el rango de búsqueda (-20% a +50%).")

            elif "absorción mínima" in be_question:
                v, val = breakeven_search(breakeven_base, "sales_per_month",
                                          "net_margin_pct", be_threshold, "above")
                if v is not None:
                    st.success(f"**Absorción mínima: {v:.2f} ventas/mes** — margen resultante: {val:.2f}%")
                else:
                    st.warning("No se encontró un valor en el rango de búsqueda (0.5 a 8 ventas/mes).")

            elif "NO tener meses" in be_question:
                v, val = breakeven_search(breakeven_base, "price_uplift_pct",
                                          "months_negative_cash", 0, "below")
                if v is not None:
                    st.success(f"**Precio uplift mínimo para caja siempre positiva: {v*100:+.1f}%**")
                else:
                    st.warning("No se encontró un valor en el rango de búsqueda. El proyecto requeriría un uplift de precio fuera del rango o aportes adicionales.")

            elif "costo de construcción máximo" in be_question:
                v, val = breakeven_search(breakeven_base, "construction_multiplier",
                                          "net_margin_pct", be_threshold, "above",
                                          search_range=(2.0, 0.5))  # buscar de alto a bajo
                # Note: rango de alto a bajo para encontrar el máximo
                units_local = build_unit_inventory()
                search_vals = np.linspace(2.0, 0.5, 40)
                found = None
                for m in search_vals:
                    p = {**breakeven_base, "construction_multiplier": m}
                    try:
                        k = run_model(units_local, **p)["kpis"]
                        if k["net_margin_pct"] >= be_threshold:
                            found = (m, k["net_margin_pct"])
                            break
                    except Exception:
                        continue
                if found:
                    st.success(f"**Multiplicador máximo de construcción: {found[0]:+.1%}** (vs actual) — margen resultante: {found[1]:.2f}%")
                else:
                    st.warning("No se encontró un multiplicador en el rango (−50% a +100%).")


# ---------------- Unidades ----------------
with tab_units:
    st.markdown("<div class='section-title'><div class='bar'></div><h3>Inventario de unidades</h3></div>", unsafe_allow_html=True)

    type_labels = {"parking": "estacionamiento", "apartment": "departamento", "penthouse": "penthouse"}

    u = units.copy()
    u["price_applied"] = (u["base_price"] * (1 + price_uplift)).round(-3)
    u["base_price"] = u["base_price"].astype(int)
    u["price_applied"] = u["price_applied"].astype(int)
    u["sold_label"] = u["sold"].map({True: "✅ vendida", False: "⬜ disponible"})
    u["unit_type"] = u["unit_type"].map(type_labels)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unidades totales", len(u))
    c2.metric("Vendidas", (u["sold_label"] == "✅ vendida").sum())
    c3.metric("Disponibles", (u["sold_label"] == "⬜ disponible").sum())
    c4.metric("Precio promedio", fmt_M(u["price_applied"].mean()/1e6, 2))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    st.dataframe(
        u[["unit_id", "unit_type", "floor", "base_price", "price_applied", "sold_label"]],
        use_container_width=True, height=500, hide_index=True,
        column_config={
            "unit_id": "Unidad",
            "unit_type": "Tipo",
            "floor": "Piso",
            "base_price": st.column_config.NumberColumn("Precio lista", format="$%d"),
            "price_applied": st.column_config.NumberColumn("Precio c/ ajuste", format="$%d"),
            "sold_label": "Estatus",
        },
    )


# ---------------------------------------------------------------------------
# Pie
# ---------------------------------------------------------------------------

st.markdown("<div style='height: 2rem;'></div>", unsafe_allow_html=True)
st.markdown(
    "<div style='text-align: center; font-size: 0.75rem; color: #98A2B3; padding: 1rem 0; border-top: 1px solid #E4E7EC;'>"
    "Lumina Tower · Modelo financiero interactivo · Versión 2.0"
    "</div>",
    unsafe_allow_html=True
)
