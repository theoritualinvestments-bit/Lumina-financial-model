"""
Lumina Tower — Motor Financiero
================================
Toda la lógica de cálculo. La UI en app.py sólo consume estas funciones.

Principio de diseño: funciones puras, cada output es un DataFrame o dict.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. TIMELINE DEL PROYECTO
# ---------------------------------------------------------------------------

PROJECT_START = date(2025, 11, 1)
PROJECT_END   = date(2029, 3, 1)
N_MONTHS      = 41

def month_index(d: date) -> int:
    return (d.year - PROJECT_START.year) * 12 + (d.month - PROJECT_START.month)

def month_labels() -> List[str]:
    labels = []
    y, m = PROJECT_START.year, PROJECT_START.month
    for _ in range(N_MONTHS):
        labels.append(f"{y}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return labels

# ---------------------------------------------------------------------------
# 2. INVENTARIO DE UNIDADES
# ---------------------------------------------------------------------------

SOLD_UNITS = {"PG2", "202", "505", "606", "707", "708", "PH3",
              "1006", "1008", "1104", "1105", "1107", "1201"}

PENTHOUSES = {
    "PH1": 12_380_000,
    "PH2": 12_190_000,
    "PH3":  8_300_000,
    "PH4": 10_330_000,
}

PG_UNITS = {
    "PG1": 4_200_000,
    "PG2": 4_800_000,
    "PG3": 5_200_000,
    "PG4": 5_700_000,
}


def build_unit_inventory() -> pd.DataFrame:
    """119 unidades: 4 PG + 111 departamentos + 4 penthouses."""
    rows = []

    for pid, price in PG_UNITS.items():
        rows.append({"unit_id": pid, "floor": 0, "base_price": price,
                     "unit_type": "parking", "sold": pid in SOLD_UNITS})

    floor_base = 3_200_000
    floor_step = 100_000
    floors_with_8_units = {2, 4, 6, 7, 8, 10}

    for floor in range(1, 17):
        if floor == 13:
            continue
        if floor == 12:
            n_units_on_floor = 7
        elif floor in floors_with_8_units:
            n_units_on_floor = 8
        else:
            n_units_on_floor = 7

        for u in range(1, n_units_on_floor + 1):
            unit_id = f"{floor}{u:02d}"
            if u in (1, 5):
                multiplier = 1.05
            elif u == 2:
                multiplier = 0.95
            else:
                multiplier = 1.00
            price = round((floor_base + (floor - 1) * floor_step) * multiplier, -3)
            rows.append({"unit_id": unit_id, "floor": floor, "base_price": price,
                         "unit_type": "apartment", "sold": unit_id in SOLD_UNITS})

    for phid, price in PENTHOUSES.items():
        rows.append({"unit_id": phid, "floor": 17, "base_price": price,
                     "unit_type": "penthouse", "sold": phid in SOLD_UNITS})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. CALENDARIO DE INGRESOS (con brackets duales)
# ---------------------------------------------------------------------------

ENGANCHE_CUTOFF_DATE = date(2026, 11, 1)
LIQUIDACION_CUTOFF_DATE = date(2027, 2, 1)
BRACKET_DIFFERENTIAL = 0.05

def build_revenue_schedule(
    units: pd.DataFrame,
    price_uplift_pct: float = 0.0,
    sales_per_month: float = 3.5,
    enganche_pct_base: float = 0.25,
    liquidacion_pct_base: float = 0.50,
    commission_pct: float = 0.052,
) -> pd.DataFrame:
    """
    Brackets condicionales:
    - Enganche: base si venta antes de Nov 2026, base + 5pp desde Nov 2026
    - Liquidación: base si venta antes de Feb 2027, base + 5pp desde Feb 2027
    """
    n_periods = N_MONTHS
    gross_revenue = np.zeros(n_periods)

    delivery_month = month_index(date(2029, 2, 1))
    enganche_cutoff_idx = month_index(ENGANCHE_CUTOFF_DATE)
    liquidacion_cutoff_idx = month_index(LIQUIDACION_CUTOFF_DATE)

    units = units.copy()
    units["price"] = units["base_price"] * (1 + price_uplift_pct)

    sold_mask = units["sold"]
    sold_units = units[sold_mask].copy()
    unsold_units = units[~sold_mask].copy().reset_index(drop=True)

    sold_units["sale_month"] = 0

    absorption_start = 3
    unsold_units["sale_month"] = (
        absorption_start + (unsold_units.index / sales_per_month).astype(int)
    )
    unsold_units["sale_month"] = unsold_units["sale_month"].clip(upper=delivery_month - 25)

    all_units = pd.concat([sold_units, unsold_units], ignore_index=True)

    for _, unit in all_units.iterrows():
        price = unit["price"]
        sm = int(unit["sale_month"])

        enganche_pct = enganche_pct_base if sm < enganche_cutoff_idx else enganche_pct_base + BRACKET_DIFFERENTIAL
        liquidacion_pct = liquidacion_pct_base if sm < liquidacion_cutoff_idx else liquidacion_pct_base + BRACKET_DIFFERENTIAL

        enganche = price * enganche_pct
        liquidacion = price * liquidacion_pct
        installment_total = price - enganche - liquidacion
        monthly_installment = installment_total / 24

        if 0 <= sm < n_periods:
            gross_revenue[sm] += enganche

        for k in range(1, 25):
            idx = sm + k
            if 0 <= idx < n_periods:
                gross_revenue[idx] += monthly_installment

        if 0 <= delivery_month < n_periods:
            gross_revenue[delivery_month] += liquidacion

    commissions = gross_revenue * commission_pct
    net_revenue = gross_revenue - commissions

    return pd.DataFrame({
        "month": month_labels(),
        "gross_revenue": gross_revenue,
        "commissions": commissions,
        "net_revenue": net_revenue,
    })


# ---------------------------------------------------------------------------
# 4. CONSTRUCCIÓN (desglose detallado)
# ---------------------------------------------------------------------------

DEFAULT_CONSTRUCTION_BREAKDOWN = {
    "interior":    {"m2": 11045.3, "cost_per_m2": 13_775, "label": "Sup. Interior"},
    "terrazas":    {"m2":  2396.3, "cost_per_m2": 11_000, "label": "Terrazas"},
    "servicios":   {"m2":  1438.6, "cost_per_m2": 10_500, "label": "Servicios"},
    "amenidades":  {"m2":    60.2, "cost_per_m2": 12_000, "label": "Amenidades"},
}


def total_construction_cost(breakdown: dict) -> float:
    return sum(v["m2"] * v["cost_per_m2"] for v in breakdown.values())


def build_construction_cashflow(breakdown: dict) -> np.ndarray:
    """
    Distribuye el costo total de construcción usando el perfil REAL del
    'Modelo financiero 15 abril con crédito'. 25 meses de obra.

    Patrón observado: picos en meses 4-5 y 7-8 (firmas por etapa + anticipos
    de contratos de acabados escalonados). Suma = 100% del costo total.
    """
    n = N_MONTHS
    arr = np.zeros(n)
    total = total_construction_cost(breakdown)

    # Perfil extraído del modelo real (fila 34 de la hoja "Obras")
    # Cada valor = fracción del costo total en ese mes de obra
    construction_profile = np.array([
        0.02200,  # M0 firma anticipo
        0.00000,  # M1
        0.02065,  # M2
        0.02072,  # M3
        0.07772,  # M4 ← pico 1
        0.08517,  # M5 ← pico 1
        0.03652,  # M6
        0.06167,  # M7 ← pico 2
        0.06566,  # M8 ← pico 2
        0.02553,  # M9
        0.05154,  # M10
        0.05253,  # M11
        0.05179,  # M12
        0.05271,  # M13
        0.05143,  # M14
        0.05238,  # M15
        0.05844,  # M16
        0.04720,  # M17
        0.05181,  # M18
        0.02805,  # M19
        0.02922,  # M20
        0.02418,  # M21
        0.02029,  # M22
        0.01652,  # M23
        0.01835,  # M24
    ])
    # Normalizar a 100% (por precisión numérica)
    construction_profile = construction_profile / construction_profile.sum()

    construction_start = month_index(date(2026, 8, 1))
    for i, pct in enumerate(construction_profile):
        idx = construction_start + i
        if 0 <= idx < n:
            arr[idx] = total * pct

    return arr

    return arr


# ---------------------------------------------------------------------------
# 5. CALENDARIO DE COSTOS
# ---------------------------------------------------------------------------

def build_cost_schedule(
    construction_breakdown: dict = None,
    land_scenario: str = "A",
    marketing_monthly: float = 150_000,
    admin_monthly: float = 340_000,
    pm_monthly: float = 130_000,
    commercial_monthly: float = 50_000,
    misc_monthly: float = 250_000,
    commissions_array: np.ndarray = None,
    notary_fees: float = 5_000_000,
) -> pd.DataFrame:
    """
    land_scenario = "A": liquidación única $50M en Abr 2026
    land_scenario = "B": 3 cuotas ($15M mayo, $15M agosto, $20M diciembre 2026)
    """
    if construction_breakdown is None:
        construction_breakdown = DEFAULT_CONSTRUCTION_BREAKDOWN

    n = N_MONTHS
    costs = {
        "land_foundation": np.zeros(n),
        "architecture": np.zeros(n),
        "permits": np.zeros(n),
        "construction": np.zeros(n),
        "project_mgmt": np.zeros(n),
        "commercial_dir": np.zeros(n),
        "marketing": np.zeros(n),
        "admin": np.zeros(n),
        "misc": np.zeros(n),
    }

    # Pagos fijos de terreno (arras + cimentación)
    costs["land_foundation"][month_index(date(2025, 11, 1))] = 10_000_000
    costs["land_foundation"][month_index(date(2026, 2, 1))]  = 15_000_000
    costs["land_foundation"][month_index(date(2026, 3, 1))]  = 1_200_000 + 1_200_000

    # Liquidación del terreno según escenario
    if land_scenario == "A":
        costs["land_foundation"][month_index(date(2026, 4, 1))] += 50_000_000
    else:  # B
        costs["land_foundation"][month_index(date(2026, 5, 1))]  += 15_000_000
        costs["land_foundation"][month_index(date(2026, 8, 1))]  += 15_000_000
        costs["land_foundation"][month_index(date(2026, 12, 1))] += 20_000_000

    # Gastos notariales/garantía (siempre)
    costs["land_foundation"][month_index(date(2026, 4, 1))] += notary_fees

    # Arquitectura y diseño
    arch_schedule = [300_000, 500_000, 300_000, 750_000, 500_000,
                     561_000, 600_000, 300_000, 1_000_000, 0]
    arch_start = month_index(date(2025, 12, 1))
    for i, v in enumerate(arch_schedule):
        if arch_start + i < n:
            costs["architecture"][arch_start + i] = v

    # Trámites y licencias
    costs["permits"][month_index(date(2026, 3, 1))]  = 800_000
    costs["permits"][month_index(date(2026, 4, 1))]  = 1_200_000
    costs["permits"][month_index(date(2028, 3, 1))]  = 500_000

    # Construcción (del breakdown)
    costs["construction"] = build_construction_cashflow(construction_breakdown)

    # Dirección de proyecto + comercial
    pm_start = month_index(date(2026, 2, 1))
    pm_end   = month_index(date(2028, 9, 1))
    for i in range(pm_start, min(pm_end + 1, n)):
        costs["project_mgmt"][i] = pm_monthly
        costs["commercial_dir"][i] = commercial_monthly

    # Marketing (stepped)
    costs["marketing"][month_index(date(2026, 3, 1))] = 100_000
    for i in range(month_index(date(2026, 4, 1)), month_index(date(2027, 3, 1))):
        if 0 <= i < n: costs["marketing"][i] = marketing_monthly
    for i in range(month_index(date(2027, 3, 1)), month_index(date(2028, 3, 1))):
        if 0 <= i < n: costs["marketing"][i] = marketing_monthly * 1.2
    for i in range(month_index(date(2028, 3, 1)), month_index(date(2028, 6, 1))):
        if 0 <= i < n: costs["marketing"][i] = marketing_monthly

    # Administración
    for i in range(month_index(date(2026, 3, 1)), month_index(date(2028, 4, 1))):
        if 0 <= i < n: costs["admin"][i] = admin_monthly
    for i in range(month_index(date(2028, 4, 1)), month_index(date(2028, 9, 1))):
        if 0 <= i < n: costs["admin"][i] = admin_monthly * (150_000 / 340_000)

    # Varios
    for i in range(month_index(date(2026, 4, 1)), month_index(date(2028, 10, 1))):
        if 0 <= i < n: costs["misc"][i] = misc_monthly

    # Comisiones (si se proveyeron, como categoría de costo)
    if commissions_array is not None:
        costs["commissions"] = commissions_array

    df = pd.DataFrame(costs)
    df.insert(0, "month", month_labels())
    df["total_costs"] = df.drop(columns=["month"]).sum(axis=1)
    return df


# ---------------------------------------------------------------------------
# 6. AMORTIZACIONES
# ---------------------------------------------------------------------------

def french_amortization(principal, annual_rate, n_months, start_month_idx, project_n_months=N_MONTHS):
    """Francesa: pago total constante."""
    r = annual_rate / 12
    payment = principal * r / (1 - (1 + r) ** -n_months) if r > 0 else principal / n_months

    disbursement = np.zeros(project_n_months)
    pay_arr = np.zeros(project_n_months)
    interest_arr = np.zeros(project_n_months)
    principal_arr = np.zeros(project_n_months)
    balance_arr = np.zeros(project_n_months)

    if 0 <= start_month_idx < project_n_months:
        disbursement[start_month_idx] = principal

    balance = principal
    for k in range(n_months):
        idx = start_month_idx + k + 1
        if idx >= project_n_months:
            break
        interest = balance * r
        principal_repaid = payment - interest
        balance -= principal_repaid
        pay_arr[idx] = payment
        interest_arr[idx] = interest
        principal_arr[idx] = principal_repaid
        balance_arr[idx] = max(balance, 0)

    return pd.DataFrame({
        "month": month_labels(),
        "disbursement": disbursement,
        "payment": pay_arr,
        "interest": interest_arr,
        "principal_repaid": principal_arr,
        "balance_eop": balance_arr,
    })


def simple_amortization(principal, annual_rate, n_months, start_month_idx, project_n_months=N_MONTHS):
    """Simple: capital constante + interés sobre saldo (pago decreciente)."""
    r = annual_rate / 12
    monthly_principal = principal / n_months

    disbursement = np.zeros(project_n_months)
    pay_arr = np.zeros(project_n_months)
    interest_arr = np.zeros(project_n_months)
    principal_arr = np.zeros(project_n_months)
    balance_arr = np.zeros(project_n_months)

    if 0 <= start_month_idx < project_n_months:
        disbursement[start_month_idx] = principal

    balance = principal
    for k in range(n_months):
        idx = start_month_idx + k + 1
        if idx >= project_n_months:
            break
        interest = balance * r
        balance -= monthly_principal
        pay_arr[idx] = monthly_principal + interest
        interest_arr[idx] = interest
        principal_arr[idx] = monthly_principal
        balance_arr[idx] = max(balance, 0)

    return pd.DataFrame({
        "month": month_labels(),
        "disbursement": disbursement,
        "payment": pay_arr,
        "interest": interest_arr,
        "principal_repaid": principal_arr,
        "balance_eop": balance_arr,
    })


# ---------------------------------------------------------------------------
# 7. CALENDARIO DE DEUDA (escenarios A y B)
# ---------------------------------------------------------------------------

def build_debt_schedule(
    land_scenario: str = "A",
    debt_a_principal: float = 55_000_000,
    debt_a_annual_rate: float = 0.1085,
    debt_a_months: int = 36,
    debt_b1_principal: float = 15_000_000,
    debt_b2_principal: float = 15_000_000,
    debt_b3_principal: float = 20_000_000,
    debt_b_annual_rate: float = 0.1085,
    debt_b_months: int = 36,
    debt_constr_principal: float = 27_000_000,
    debt_constr_annual_rate: float = 0.1035,
    debt_constr_months: int = 36,
    debt_constr_start_month_idx: int = None,
) -> Dict:
    # Default construction debt start: Jul 2027
    if debt_constr_start_month_idx is None:
        debt_constr_start_month_idx = month_index(date(2027, 7, 1))

    if land_scenario == "A":
        land = french_amortization(
            debt_a_principal, debt_a_annual_rate, debt_a_months,
            start_month_idx=month_index(date(2026, 4, 1))
        )
        land_debts = [land]
        labels = [f"Deuda terreno única (${debt_a_principal/1e6:.0f}M, Abr 2026)"]
    else:
        land_b1 = simple_amortization(
            debt_b1_principal, debt_b_annual_rate, debt_b_months,
            start_month_idx=month_index(date(2026, 5, 1))
        )
        land_b2 = simple_amortization(
            debt_b2_principal, debt_b_annual_rate, debt_b_months,
            start_month_idx=month_index(date(2026, 8, 1))
        )
        land_b3 = simple_amortization(
            debt_b3_principal, debt_b_annual_rate, debt_b_months,
            start_month_idx=month_index(date(2026, 12, 1))
        )
        land_debts = [land_b1, land_b2, land_b3]
        labels = [f"Deuda 1 (mayo 2026, ${debt_b1_principal/1e6:.0f}M)",
                  f"Deuda 2 (agosto 2026, ${debt_b2_principal/1e6:.0f}M)",
                  f"Deuda 3 (diciembre 2026, ${debt_b3_principal/1e6:.0f}M)"]

    construction = french_amortization(
        debt_constr_principal, debt_constr_annual_rate, debt_constr_months,
        start_month_idx=debt_constr_start_month_idx
    )

    return {
        "land_debts": land_debts,
        "construction_debt": construction,
        "land_debt_labels": labels,
        "scenario": land_scenario,
    }


def aggregate_debt(debt: Dict) -> pd.DataFrame:
    """Suma todas las deudas (terreno + construcción)."""
    combined = {
        "month": month_labels(),
        "disbursement": np.zeros(N_MONTHS),
        "payment": np.zeros(N_MONTHS),
        "interest": np.zeros(N_MONTHS),
        "principal_repaid": np.zeros(N_MONTHS),
        "balance_eop": np.zeros(N_MONTHS),
    }
    for d in debt["land_debts"]:
        for col in ["disbursement", "payment", "interest", "principal_repaid", "balance_eop"]:
            combined[col] += d[col].values

    for col in ["disbursement", "payment", "interest", "principal_repaid", "balance_eop"]:
        combined[col] += debt["construction_debt"][col].values

    return pd.DataFrame(combined)


# ---------------------------------------------------------------------------
# 8. APORTES DE CAPITAL
# ---------------------------------------------------------------------------

def build_equity_schedule(
    equity_nov2025: float = 8_000_000,
    equity_dec2025: float = 12_000_000,
    equity_jul2027: float = 6_000_000,
) -> pd.DataFrame:
    equity = np.zeros(N_MONTHS)
    equity[month_index(date(2025, 11, 1))] = equity_nov2025
    equity[month_index(date(2025, 12, 1))] = equity_dec2025
    equity[month_index(date(2027, 7, 1))]  = equity_jul2027
    return pd.DataFrame({"month": month_labels(), "equity_injection": equity})


# ---------------------------------------------------------------------------
# 9. FLUJO DE CAJA
# ---------------------------------------------------------------------------

def build_cash_flow(revenue, costs, debt, equity):
    agg_debt = aggregate_debt(debt)

    cf = pd.DataFrame({"month": month_labels()})
    cf["gross_revenue"]  = revenue["gross_revenue"]
    cf["operating_costs"]= costs["total_costs"]
    cf["debt_service"]   = agg_debt["payment"]

    cf["operating_cf"]   = cf["gross_revenue"] - cf["operating_costs"] - cf["debt_service"]

    cf["equity_in"]      = equity["equity_injection"]
    cf["debt_drawn"]     = agg_debt["disbursement"]

    cf["net_cash_flow"]  = cf["operating_cf"] + cf["equity_in"] + cf["debt_drawn"]
    cf["cumulative_cash"]= cf["net_cash_flow"].cumsum()

    residual = agg_debt["balance_eop"].iloc[-1]
    if residual > 0:
        cf.loc[len(cf) - 1, "debt_service"] += residual
        cf.loc[len(cf) - 1, "operating_cf"] -= residual
        cf.loc[len(cf) - 1, "net_cash_flow"] -= residual
        cf["cumulative_cash"] = cf["net_cash_flow"].cumsum()

    return cf


# ---------------------------------------------------------------------------
# 10. KPIs
# ---------------------------------------------------------------------------

def compute_kpis(cash_flow, revenue, costs, debt, equity, units, price_uplift_pct):
    agg_debt = aggregate_debt(debt)

    total_gdv         = (units["base_price"] * (1 + price_uplift_pct)).sum()
    total_revenue     = revenue["gross_revenue"].sum()
    total_costs       = costs["total_costs"].sum()
    total_debt_svc    = cash_flow["debt_service"].sum()
    total_equity      = equity["equity_injection"].sum()
    total_debt_drawn  = cash_flow["debt_drawn"].sum()
    total_interest    = agg_debt["interest"].sum()

    net_profit = total_revenue - total_costs - total_interest

    months_negative_cash = int((cash_flow["cumulative_cash"] < 0).sum())

    equity_cf = -cash_flow["equity_in"].values.copy()
    final_cash = cash_flow["cumulative_cash"].iloc[-1]
    equity_cf[-1] += max(final_cash, 0)
    try:
        irr_monthly = _irr(equity_cf)
        irr_annual = (1 + irr_monthly) ** 12 - 1 if irr_monthly is not None else None
    except Exception:
        irr_annual = None

    roi = (net_profit / total_equity) if total_equity > 0 else 0

    return {
        "total_gdv_M": total_gdv / 1e6,
        "total_revenue_M": total_revenue / 1e6,
        "total_costs_M": total_costs / 1e6,
        "total_interest_M": total_interest / 1e6,
        "net_profit_M": net_profit / 1e6,
        "net_margin_pct": (net_profit / total_revenue * 100) if total_revenue > 0 else 0,
        "peak_cash_M": cash_flow["cumulative_cash"].max() / 1e6,
        "min_cash_M": cash_flow["cumulative_cash"].min() / 1e6,
        "final_cash_M": cash_flow["cumulative_cash"].iloc[-1] / 1e6,
        "months_negative_cash": months_negative_cash,
        "total_equity_M": total_equity / 1e6,
        "total_debt_drawn_M": total_debt_drawn / 1e6,
        "total_debt_service_M": total_debt_svc / 1e6,
        "units_sold": int(units["sold"].sum()),
        "units_total": len(units),
        "units_remaining": int((~units["sold"]).sum()),
        "equity_irr_pct": (irr_annual * 100) if irr_annual is not None else None,
        "roi_pct": roi * 100,
    }


def _irr(cash_flows, guess=0.01):
    cash_flows = np.asarray(cash_flows, dtype=float)
    if (cash_flows > 0).sum() == 0 or (cash_flows < 0).sum() == 0:
        return None
    rate = guess
    for _ in range(200):
        t = np.arange(len(cash_flows))
        denom = (1 + rate) ** t
        npv = (cash_flows / denom).sum()
        dnpv = (-t * cash_flows / (1 + rate) ** (t + 1)).sum()
        if abs(dnpv) < 1e-12:
            return None
        new_rate = rate - npv / dnpv
        if abs(new_rate - rate) < 1e-8:
            return new_rate
        rate = new_rate
        if rate < -0.999:
            return None
    return None


# ---------------------------------------------------------------------------
# 11. SENSIBILIDAD
# ---------------------------------------------------------------------------

def sensitivity_table(price_uplifts, construction_multipliers, base_params):
    """Margen neto % en función de precio (filas) × construcción multiplicada (cols)."""
    units = build_unit_inventory()
    result = np.zeros((len(price_uplifts), len(construction_multipliers)))

    for i, p in enumerate(price_uplifts):
        for j, c in enumerate(construction_multipliers):
            breakdown = {
                k: {"m2": v["m2"], "cost_per_m2": v["cost_per_m2"] * (1 + c), "label": v["label"]}
                for k, v in DEFAULT_CONSTRUCTION_BREAKDOWN.items()
            }

            rev = build_revenue_schedule(
                units,
                price_uplift_pct=p,
                sales_per_month=base_params.get("sales_per_month", 3.5),
                commission_pct=base_params.get("commission_pct", 0.052),
            )
            cst = build_cost_schedule(
                construction_breakdown=breakdown,
                land_scenario=base_params.get("land_scenario", "A"),
                commissions_array=rev["commissions"].values,
            )
            dbt = build_debt_schedule(land_scenario=base_params.get("land_scenario", "A"))
            eqt = build_equity_schedule()
            cf = build_cash_flow(rev, cst, dbt, eqt)
            kpis = compute_kpis(cf, rev, cst, dbt, eqt, units, p)
            result[i, j] = kpis["net_margin_pct"]

    df = pd.DataFrame(
        result,
        index=[f"{p*100:+.0f}%" for p in price_uplifts],
        columns=[f"{c*100:+.0f}%" for c in construction_multipliers],
    )
    df.index.name = "Incremento precio"
    df.columns.name = "Multiplicador construcción"
    return df

# ---------------------------------------------------------------------------
# 12. HELPER UNIFICADO PARA CORRER EL MODELO COMPLETO
# ---------------------------------------------------------------------------

def run_model(
    units: pd.DataFrame,
    price_uplift_pct: float = 0.05,
    sales_per_month: float = 3.5,
    enganche_pct_base: float = 0.25,
    liquidacion_pct_base: float = 0.50,
    commission_pct: float = 0.052,
    land_scenario: str = "A",
    construction_breakdown: dict = None,
    construction_multiplier: float = 1.0,
    marketing_monthly: float = 150_000,
    admin_monthly: float = 340_000,
    pm_monthly: float = 130_000,
    debt_a_principal: float = 55_000_000,
    debt_a_annual_rate: float = 0.1085,
    debt_a_months: int = 36,
    debt_b1_principal: float = 15_000_000,
    debt_b2_principal: float = 15_000_000,
    debt_b3_principal: float = 20_000_000,
    debt_b_annual_rate: float = 0.1085,
    debt_b_months: int = 36,
    debt_constr_principal: float = 27_000_000,
    debt_constr_annual_rate: float = 0.1035,
    debt_constr_months: int = 36,
    debt_constr_start_month_idx: int = None,
    equity_nov2025: float = 8_000_000,
    equity_dec2025: float = 12_000_000,
    equity_jul2027: float = 6_000_000,
) -> Dict:
    """Corre el modelo completo. Retorna dict con revenue, costs, debt, equity, cash_flow, kpis."""
    if construction_breakdown is None:
        construction_breakdown = DEFAULT_CONSTRUCTION_BREAKDOWN

    if construction_multiplier != 1.0:
        construction_breakdown = {
            k: {"m2": v["m2"], "cost_per_m2": v["cost_per_m2"] * construction_multiplier, "label": v["label"]}
            for k, v in construction_breakdown.items()
        }

    revenue = build_revenue_schedule(
        units, price_uplift_pct=price_uplift_pct, sales_per_month=sales_per_month,
        enganche_pct_base=enganche_pct_base, liquidacion_pct_base=liquidacion_pct_base,
        commission_pct=commission_pct,
    )
    costs = build_cost_schedule(
        construction_breakdown=construction_breakdown, land_scenario=land_scenario,
        marketing_monthly=marketing_monthly, admin_monthly=admin_monthly, pm_monthly=pm_monthly,
        commissions_array=revenue["commissions"].values,
    )
    debt = build_debt_schedule(
        land_scenario=land_scenario,
        debt_a_principal=debt_a_principal, debt_a_annual_rate=debt_a_annual_rate, debt_a_months=debt_a_months,
        debt_b1_principal=debt_b1_principal, debt_b2_principal=debt_b2_principal, debt_b3_principal=debt_b3_principal,
        debt_b_annual_rate=debt_b_annual_rate, debt_b_months=debt_b_months,
        debt_constr_principal=debt_constr_principal, debt_constr_annual_rate=debt_constr_annual_rate,
        debt_constr_months=debt_constr_months, debt_constr_start_month_idx=debt_constr_start_month_idx,
    )
    equity = build_equity_schedule(
        equity_nov2025=equity_nov2025, equity_dec2025=equity_dec2025, equity_jul2027=equity_jul2027,
    )
    cash_flow = build_cash_flow(revenue, costs, debt, equity)
    kpis = compute_kpis(cash_flow, revenue, costs, debt, equity, units, price_uplift_pct)
    return {
        "revenue": revenue, "costs": costs, "debt": debt, "equity": equity,
        "cash_flow": cash_flow, "kpis": kpis,
    }


# ---------------------------------------------------------------------------
# 13. TORNADO ANALYSIS
# ---------------------------------------------------------------------------

def tornado_analysis(base_params: dict, target_kpi: str = "net_margin_pct") -> Tuple[pd.DataFrame, float]:
    """
    Varía cada input ±cierto rango, mide el impacto sobre target_kpi.
    Retorna DataFrame ordenado por impacto absoluto + valor base.
    """
    units = build_unit_inventory()
    base_out = run_model(units, **base_params)
    base_val = base_out["kpis"][target_kpi]

    # (label, param_key, variation_type, variation_amount)
    # variation_type: "abs" = sumar/restar; "rel" = multiplicar por (1±)
    variables = [
        ("Incremento de precio", "price_uplift_pct", "abs", 0.10),           # ±10 pp
        ("Ventas por mes",       "sales_per_month", "rel", 0.25),            # ±25%
        ("Costo construcción",   "construction_multiplier", "abs", 0.10),    # ±10%
        ("Comisión de ventas",   "commission_pct", "rel", 0.30),             # ±30%
        ("Tasa deuda terreno",   "debt_a_annual_rate", "rel", 0.25),         # ±25%
        ("Tasa deuda construc.", "debt_constr_annual_rate", "rel", 0.25),    # ±25%
        ("Enganche base",        "enganche_pct_base", "abs", 0.05),          # ±5 pp
    ]

    results = []
    for label, key, vtype, amount in variables:
        params_low = {**base_params}
        params_high = {**base_params}
        base_v = base_params.get(key, 1.0 if key == "construction_multiplier" else None)
        if base_v is None:
            continue

        if vtype == "abs":
            params_low[key] = base_v - amount
            params_high[key] = base_v + amount
        else:  # rel
            params_low[key] = base_v * (1 - amount)
            params_high[key] = base_v * (1 + amount)

        try:
            low_val = run_model(units, **params_low)["kpis"][target_kpi]
            high_val = run_model(units, **params_high)["kpis"][target_kpi]
            results.append({
                "variable": label,
                "low_delta": low_val - base_val,
                "high_delta": high_val - base_val,
                "low_val": low_val,
                "high_val": high_val,
                "abs_range": abs(high_val - low_val),
            })
        except Exception:
            continue

    df = pd.DataFrame(results).sort_values("abs_range", ascending=True).reset_index(drop=True)
    return df, base_val


# ---------------------------------------------------------------------------
# 14. BREAKEVEN SEARCH
# ---------------------------------------------------------------------------

def breakeven_search(
    base_params: dict,
    var_key: str,
    target_kpi: str,
    target_threshold: float,
    direction: str = "above",
    search_range: tuple = None,
    n_steps: int = 40,
) -> Tuple[float, float]:
    """
    Busca el mínimo valor de var_key tal que target_kpi cumpla la condición.
    direction="above": target_kpi >= threshold
    direction="below": target_kpi <= threshold
    Retorna (valor_encontrado, kpi_resultante) o (None, None) si no converge.
    """
    units = build_unit_inventory()

    if search_range is None:
        ranges = {
            "price_uplift_pct": (-0.20, 0.50),
            "sales_per_month": (0.5, 8.0),
            "construction_multiplier": (0.5, 2.0),
            "enganche_pct_base": (0.10, 0.45),
            "commission_pct": (0.02, 0.10),
        }
        search_range = ranges.get(var_key, (0.0, 1.0))

    values = np.linspace(search_range[0], search_range[1], n_steps)

    for v in values:
        params = {**base_params, var_key: v}
        try:
            kpis = run_model(units, **params)["kpis"]
            val = kpis[target_kpi]
            if (direction == "above" and val >= target_threshold) or \
               (direction == "below" and val <= target_threshold):
                return v, val
        except Exception:
            continue

    return None, None


# ---------------------------------------------------------------------------
# 15. EXPORT A EXCEL
# ---------------------------------------------------------------------------

def export_to_excel_bytes(
    revenue: pd.DataFrame,
    costs: pd.DataFrame,
    cash_flow: pd.DataFrame,
    debt: Dict,
    equity: pd.DataFrame,
    units: pd.DataFrame,
    kpis: Dict,
    scenario_code: str,
) -> bytes:
    """Genera un archivo Excel completo en bytes."""
    import io
    output = io.BytesIO()

    costo_total_deudas = kpis["total_debt_drawn_M"] + kpis["total_interest_M"]

    kpi_rows = [
        ("Escenario", "A - Liquidación acelerada" if scenario_code == "A" else "B - Pago en cuotas"),
        ("", ""),
        ("GDV (M MXN)", round(kpis["total_gdv_M"], 1)),
        ("Venta total (M MXN)", round(kpis["total_revenue_M"], 1)),
        ("Costos totales (M MXN)", round(kpis["total_costs_M"], 1)),
        ("Intereses (M MXN)", round(kpis["total_interest_M"], 1)),
        ("Utilidad neta (M MXN)", round(kpis["net_profit_M"], 1)),
        ("Margen neto (%)", round(kpis["net_margin_pct"], 2)),
        ("Caja mínima (M MXN)", round(kpis["min_cash_M"], 1)),
        ("Caja máxima (M MXN)", round(kpis["peak_cash_M"], 1)),
        ("Meses con caja negativa", kpis["months_negative_cash"]),
        ("Capital total invertido (M MXN)", round(kpis["total_equity_M"], 1)),
        ("Deuda desembolsada (M MXN)", round(kpis["total_debt_drawn_M"], 1)),
        ("Servicio de deuda (M MXN)", round(kpis["total_debt_service_M"], 1)),
        ("Costo total deudas (M MXN)", round(costo_total_deudas, 1)),
        ("ROI sobre capital (%)", round(kpis["roi_pct"], 2)),
        ("TIR equity anual (%)", round(kpis["equity_irr_pct"], 2) if kpis["equity_irr_pct"] is not None else "—"),
        ("Unidades totales", kpis["units_total"]),
        ("Unidades vendidas", kpis["units_sold"]),
        ("Unidades disponibles", kpis["units_remaining"]),
    ]

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(kpi_rows, columns=["Métrica", "Valor"]).to_excel(
            writer, sheet_name="Resumen KPIs", index=False
        )
        cash_flow.to_excel(writer, sheet_name="Flujo de caja", index=False)
        revenue.to_excel(writer, sheet_name="Ingresos", index=False)
        costs.to_excel(writer, sheet_name="Costos", index=False)

        agg = aggregate_debt(debt)
        agg.to_excel(writer, sheet_name="Deuda consolidada", index=False)

        for i, d in enumerate(debt["land_debts"]):
            d.to_excel(writer, sheet_name=f"Deuda terreno {i+1}", index=False)
        debt["construction_debt"].to_excel(writer, sheet_name="Deuda construcción", index=False)

        equity.to_excel(writer, sheet_name="Aportes capital", index=False)
        units.to_excel(writer, sheet_name="Inventario unidades", index=False)

    return output.getvalue()
