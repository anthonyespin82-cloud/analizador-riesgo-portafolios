from __future__ import annotations

import base64
import json
import sqlite3
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from metrics import (
    calculate_portfolio_metrics,
    fetch_clean_prices,
    run_monte_carlo_simulation,
)

LOGO_B64 = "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"
page_favicon = Image.open(BytesIO(base64.b64decode(LOGO_B64)))

st.set_page_config(
    page_title="Analizador de Riesgo y Simulador de Portafolios",
    page_icon=page_favicon,
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- BASE DE DATOS LOCAL (SQLITE) PARA USUARIO Y PORTAFOLIOS ---
DB_PATH = Path("portafolios_usuario.db")


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                username TEXT NOT NULL,
                risk_profile TEXT NOT NULL,
                target_return REAL NOT NULL,
                logged_in INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_portfolios (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                tickers TEXT NOT NULL,
                weights_json TEXT NOT NULL,
                initial_capital REAL NOT NULL,
                period TEXT NOT NULL,
                future_years INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur = conn.execute("SELECT COUNT(*) FROM user_profile WHERE id = 1")
        if cur.fetchone()[0] == 0:
            conn.execute(
                "INSERT INTO user_profile (id, username, risk_profile, target_return, logged_in) "
                "VALUES (1, 'Usuario', 'Moderado', 12.0, 0)"
            )
        conn.commit()


def load_user_profile() -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT username, risk_profile, target_return, logged_in FROM user_profile WHERE id = 1"
        ).fetchone()
    if row is None:
        return {"username": "Usuario", "risk_profile": "Moderado", "target_return": 12.0, "logged_in": False}
    return {
        "username": row[0],
        "risk_profile": row[1],
        "target_return": float(row[2]),
        "logged_in": bool(row[3]),
    }


def save_user_profile(username: str, risk_profile: str, target_return: float, logged_in: bool = True) -> None:
    clean_name = username.strip() or "Usuario"
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE user_profile SET username = ?, risk_profile = ?, target_return = ?, logged_in = ? WHERE id = 1",
            (clean_name, risk_profile, float(target_return), 1 if logged_in else 0),
        )
        conn.commit()


def save_portfolio_preset(
    name: str,
    tickers: str,
    weights: dict[str, float],
    initial_capital: float,
    period: str,
    future_years: int,
) -> None:
    clean_title = name.strip() or f"Portafolio {datetime.now().strftime('%d/%m %H:%M')}"
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO saved_portfolios
            (name, tickers, weights_json, initial_capital, period, future_years, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_title,
                tickers,
                json.dumps(weights),
                float(initial_capital),
                period,
                int(future_years),
                datetime.now().strftime("%d/%m/%Y %H:%M"),
            ),
        )
        conn.commit()


def list_saved_portfolios() -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, name, tickers, weights_json, initial_capital, period, future_years, created_at
            FROM saved_portfolios
            ORDER BY id DESC
            """
        ).fetchall()
    result = []
    for r in rows:
        result.append({
            "id": r[0],
            "name": r[1],
            "tickers": r[2],
            "weights": json.loads(r[3]),
            "initial_capital": float(r[4]),
            "period": r[5],
            "future_years": int(r[6]),
            "created_at": r[7],
        })
    return result


def delete_portfolio_preset(portfolio_id: int) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM saved_portfolios WHERE id = ?", (int(portfolio_id),))
        conn.commit()


init_db()
user_data = load_user_profile()

# --- INICIALIZACIÓN DE ESTADO DE SESIÓN ---
st.session_state.setdefault("tickers_input", "AAPL, NVDA, MSFT, SPY")
st.session_state.setdefault("initial_capital", 1000.0)
st.session_state.setdefault("period", "3y")
st.session_state.setdefault("future_years", 1)
st.session_state.setdefault("n_simulations", 1000)
st.session_state.setdefault("data_mode", "Automático (En vivo + Respaldo)")
st.session_state.setdefault("last_sync", datetime.now().strftime("%H:%M:%S"))
st.session_state.setdefault("feedback_msg", "")

# --- ESTILOS INSTITUCIONALES ---
st.markdown(
"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #101825;
    color: #F8FAFC;
}

header[data-testid="stHeader"] {
    background-color: rgba(16, 24, 37, 0.85);
    border-bottom: 1px solid #1E2B3E;
}

section[data-testid="stSidebar"] {
    background-color: #141E2E;
    border-right: 1px solid #223046;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem;
}

.main .block-container {
    padding-top: 1.05rem;
    padding-bottom: 2rem;
    max-width: 100%;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}

.brand-logo {
    height: 44px;
    width: auto;
    display: block;
}

.brand-title {
    font-size: 1.24rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    color: #FFFFFF;
    line-height: 1.12;
}

.brand-subtitle {
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.13em;
    color: #94A3B8;
    margin-top: 2px;
}

.meta-summary {
    text-align: right;
    font-size: 0.77rem;
    color: #94A3B8;
    line-height: 1.45;
    padding-top: 4px;
}

.meta-summary strong {
    color: #F1F5F9;
    font-weight: 600;
}

div[data-testid="stPopover"] > button {
    background-color: #162234 !important;
    border: 1px solid #2A3E5C !important;
    color: #F1F5F9 !important;
    border-radius: 6px !important;
    font-size: 0.79rem !important;
    font-weight: 600 !important;
    padding: 0.45rem 0.75rem !important;
    min-height: 38px !important;
    transition: border-color 0.18s ease, background-color 0.18s ease !important;
}

div[data-testid="stPopover"] > button:hover {
    border-color: #00F0FF !important;
    background-color: #1B2A40 !important;
    color: #FFFFFF !important;
}

.section-banner {
    background-color: #131D2D;
    border-left: 3px solid #00F0FF;
    border-top: 1px solid #223147;
    border-right: 1px solid #223147;
    border-bottom: 1px solid #223147;
    border-radius: 6px;
    padding: 0.65rem 1rem;
    margin-bottom: 0.95rem;
    font-size: 0.82rem;
    color: #CBD5E1;
}

.section-banner strong {
    color: #FFFFFF;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.95rem;
    margin-bottom: 1.05rem;
}

.kpi-card {
    background-color: #182334;
    border: 1px solid #25344B;
    border-radius: 8px;
    padding: 1.05rem 1.2rem;
}

.kpi-label {
    font-size: 0.8rem;
    font-weight: 500;
    color: #CBD5E1;
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.74rem;
    color: #94A3B8;
    margin-top: 0.35rem;
}

.panel-card {
    background-color: #182334;
    border: 1px solid #25344B;
    border-radius: 8px;
    padding: 1rem 1.15rem 0.5rem 1.15rem;
    margin-bottom: 0.95rem;
}

.panel-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #F1F5F9;
    margin-bottom: 0.35rem;
}

.sidebar-section-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.6rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid #24334A;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 1.5rem;
    background-color: #0E1521;
    padding: 0.25rem 1.1rem;
    border-radius: 8px;
    border: 1px solid #1F2D42;
    margin-bottom: 1rem;
}

.stTabs [data-baseweb="tab"] {
    height: 42px;
    background-color: transparent;
    border: none;
    color: #94A3B8;
    font-size: 0.86rem;
    font-weight: 500;
    padding: 0 0.35rem;
}

.stTabs [aria-selected="true"] {
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #00F0FF !important;
}

@media (max-width: 1100px) {
    .kpi-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}
</style>""",
unsafe_allow_html=True,
)

# --- BARRA LATERAL: CONFIGURACIÓN Y PESOS ---
HIST_PERIOD_OPTIONS = {
    "1y": "1 Año atrás",
    "2y": "2 Años atrás",
    "3y": "3 Años atrás",
    "5y": "5 Años atrás",
}

FUTURE_YEARS_OPTIONS = {
    1: "1 Año hacia adelante",
    2: "2 Años hacia adelante",
    3: "3 Años hacia adelante",
    5: "5 Años hacia adelante",
}

ASSET_PALETTE = ["#00F0FF", "#1E56FF", "#38BDF8", "#FF4B5C", "#2DD4BF", "#818CF8"]

with st.sidebar:
    st.markdown('<div class="sidebar-section-title">Configuración del Portafolio</div>', unsafe_allow_html=True)
    tickers_input = st.text_input(
        "Símbolos Bursátiles",
        key="tickers_input",
        help="Símbolos separados por coma.",
    )
    initial_capital = st.number_input(
        "Capital Inicial ($ USD)",
        min_value=100.0,
        max_value=10_000_000.0,
        step=100.0,
        format="%.2f",
        key="initial_capital",
    )

    st.markdown(
        '<div class="sidebar-section-title" style="margin-top:0.75rem;">1. Récord Histórico (Años atrás)</div>',
        unsafe_allow_html=True,
    )
    period = st.selectbox(
        "Récord Histórico (Años atrás)",
        options=["1y", "2y", "3y", "5y"],
        format_func=lambda x: HIST_PERIOD_OPTIONS[x],
        label_visibility="collapsed",
        key="period",
        help="Datos reales hacia atrás usados para evaluar el desempeño pasado y calibrar la simulación.",
    )

    st.markdown(
        '<div class="sidebar-section-title" style="margin-top:0.75rem;">2. Esperado de Ganancia (Años)</div>',
        unsafe_allow_html=True,
    )
    future_years = st.selectbox(
        "Esperado de Ganancia (Años hacia adelante)",
        options=[1, 2, 3, 5],
        format_func=lambda y: FUTURE_YEARS_OPTIONS[y],
        label_visibility="collapsed",
        key="future_years",
        help="Cantidad de años hacia adelante para proyectar la ganancia esperada con los datos disponibles hasta hoy.",
    )
    horizon_days = future_years * 252

    n_simulations = st.selectbox(
        "Trayectorias Monte Carlo",
        options=[500, 1000, 2500],
        format_func=lambda x: f"{x:,} escenarios",
        key="n_simulations",
    )

raw_tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

t0 = time.perf_counter()
try:
    prices, connection_status = fetch_clean_prices(raw_tickers, period=period)
except Exception as err:
    st.error(f"Error de parámetros: {err}")
    st.stop()
latency_ms = int(round((time.perf_counter() - t0) * 1000))

if st.session_state["data_mode"] == "Simulación Offline (Local)":
    effective_status = "Modo Offline"
    is_live_ok = False
else:
    effective_status = connection_status
    is_live_ok = "offline" not in connection_status.lower() and "simulado" not in connection_status.lower()

with st.sidebar:
    st.markdown(
        '<div class="sidebar-section-title" style="margin-top:0.75rem;">Distribución de Activos (Pesos)</div>',
        unsafe_allow_html=True,
    )
    raw_weights: dict[str, float] = {}
    default_w = round(100.0 / len(prices.columns), 1)
    for idx, col in enumerate(prices.columns):
        dot_color = ASSET_PALETTE[idx % len(ASSET_PALETTE)]
        w_key = f"weight_{col}"
        if w_key not in st.session_state:
            st.session_state[w_key] = default_w
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:6px;font-size:0.8rem;font-weight:600;color:#E2E8F0;margin-bottom:-10px;">'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{dot_color};display:inline-block;"></span>'
            f'<span>{col}</span></div>',
            unsafe_allow_html=True,
        )
        raw_weights[col] = st.slider(
            f"Peso {col}",
            min_value=0.0,
            max_value=100.0,
            step=5.0,
            label_visibility="collapsed",
            key=w_key,
        )

metrics = calculate_portfolio_metrics(prices, raw_weights)
norm_weights = metrics["weights_normalized"]
weights_array = np.array([norm_weights[c] for c in prices.columns], dtype=np.float64)

with st.sidebar:
    weights_df = pd.DataFrame({
        "Activo": list(norm_weights.keys()),
        "Peso": [round(v * 100, 1) for v in norm_weights.values()],
    })
    fig_donut = px.pie(
        weights_df,
        names="Activo",
        values="Peso",
        hole=0.58,
        color_discrete_sequence=ASSET_PALETTE,
    )
    fig_donut.update_traces(
        textposition="inside",
        textinfo="percent",
        textfont=dict(size=11, color="#FFFFFF"),
        marker=dict(line=dict(color="#141E2E", width=2)),
    )
    fig_donut.update_layout(
        showlegend=False,
        margin=dict(t=8, b=4, l=8, r=8),
        height=175,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        '<div style="text-align:center;font-size:0.76rem;color:#94A3B8;margin-top:-6px;">Total: 100%</div>',
        unsafe_allow_html=True,
    )

mc = run_monte_carlo_simulation(
    daily_returns=metrics["daily_returns"],
    weights=weights_array,
    initial_capital=initial_capital,
    horizon_days=horizon_days,
    n_simulations=n_simulations,
)

# --- ETIQUETAS DE TIEMPO: RÉCORD HISTÓRICO (AÑOS ATRÁS) VS ESPERADO (AÑOS ADELANTE) ---
hist_label_short = HIST_PERIOD_OPTIONS[period]
hist_start_year = int(prices.index.min().year)
hist_end_year = int(prices.index.max().year)
hist_range = f"{hist_start_year}–{hist_end_year}"

current_year = pd.Timestamp.today().year
proj_end_year = current_year + future_years
fut_label_short = "1 Año" if future_years == 1 else f"{future_years} Años"
fut_range = f"{current_year}–{proj_end_year}"

# --- ENCABEZADO SUPERIOR INTERACTIVO (LOGO + METADATOS + BOTÓN CONECTADO + BOTÓN USUARIO) ---
nav_col_brand, nav_col_meta, nav_col_conn, nav_col_user = st.columns([4.4, 2.8, 1.4, 1.4])

with nav_col_brand:
    st.markdown(
        '<div class="brand-wrap">'
        f'<img class="brand-logo" src="data:image/png;base64,{LOGO_B64}" alt="Logo Analizador de Riesgo" />'
        '<div>'
        '<div class="brand-title">ANALIZADOR DE RIESGO</div>'
        '<div class="brand-subtitle">Y SIMULADOR DE PORTAFOLIOS</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

with nav_col_meta:
    st.markdown(
        '<div class="meta-summary">'
        f'<div>Récord Histórico: <strong>{hist_label_short} ({hist_range})</strong></div>'
        f'<div>Esperado a Futuro: <strong>{fut_label_short} ({fut_range})</strong> · Capital: <strong>${initial_capital:,.2f}</strong></div>'
        '</div>',
        unsafe_allow_html=True,
    )

with nav_col_conn:
    status_prefix = "●" if is_live_ok else "◐"
    with st.popover(f"{status_prefix} {effective_status}", use_container_width=True):
        st.markdown("**Estado de Conexión y Datos de Mercado**")
        dot_hex = "#10B981" if is_live_ok else "#F59E0B"
        st.markdown(
            f'<div style="font-size:0.8rem;color:#CBD5E1;margin-bottom:0.5rem;">'
            f'<span style="color:{dot_hex};font-weight:700;">●</span> '
            f'Estado actual: <strong>{effective_status}</strong><br/>'
            f'Latencia de consulta: <strong>{latency_ms} ms</strong><br/>'
            f'Última sincronización: <strong>{st.session_state["last_sync"]}</strong><br/>'
            f'Rango cargado: <strong>{prices.index.min().strftime("%d/%m/%Y")}</strong> al '
            f'<strong>{prices.index.max().strftime("%d/%m/%Y")}</strong> ({len(prices)} sesiones)'
            f'</div>',
            unsafe_allow_html=True,
        )
        selected_mode = st.radio(
            "Modo de Fuente de Datos",
            options=["Automático (En vivo + Respaldo)", "Simulación Offline (Local)"],
            index=0 if st.session_state["data_mode"] == "Automático (En vivo + Respaldo)" else 1,
        )
        if selected_mode != st.session_state["data_mode"]:
            st.session_state["data_mode"] = selected_mode
            st.session_state["last_sync"] = datetime.now().strftime("%H:%M:%S")
            st.rerun()

        if st.button("Reconectar y Actualizar Precios", use_container_width=True, key="btn_reconnect"):
            st.cache_data.clear()
            st.session_state["last_sync"] = datetime.now().strftime("%H:%M:%S")
            st.session_state["feedback_msg"] = "Datos de mercado actualizados correctamente."
            st.rerun()

with nav_col_user:
    display_user_btn = user_data["username"] if user_data["username"] else "Usuario"
    with st.popover(f"Perfil: {display_user_btn}", use_container_width=True):
        st.markdown("**Cuenta de Inversor y Portafolios**")
        tab_u_perfil, tab_u_portafolios = st.tabs(["Mi Perfil", "Portafolios Guardados"])

        with tab_u_perfil:
            input_username = st.text_input(
                "Nombre de Usuario",
                value=user_data["username"],
                key="ui_username_input",
            )
            risk_options = ["Conservador", "Moderado", "Crecimiento", "Agresivo"]
            curr_risk_idx = risk_options.index(user_data["risk_profile"]) if user_data["risk_profile"] in risk_options else 1
            input_risk = st.selectbox(
                "Perfil de Tolerancia al Riesgo",
                options=risk_options,
                index=curr_risk_idx,
                key="ui_risk_input",
            )
            input_target_ret = st.number_input(
                "Meta de Retorno Anual (%)",
                min_value=1.0,
                max_value=100.0,
                value=float(user_data["target_return"]),
                step=1.0,
                key="ui_target_ret_input",
            )
            col_u1, col_u2 = st.columns(2)
            with col_u1:
                if st.button("Guardar Perfil", use_container_width=True, key="btn_save_profile"):
                    save_user_profile(input_username, input_risk, input_target_ret, logged_in=True)
                    st.session_state["feedback_msg"] = f"Perfil actualizado para {input_username.strip() or 'Usuario'}."
                    st.rerun()
            with col_u2:
                if st.button("Cerrar Sesión", use_container_width=True, key="btn_logout"):
                    save_user_profile("Usuario", "Moderado", 12.0, logged_in=False)
                    st.session_state["feedback_msg"] = "Sesión reiniciada a Usuario estándar."
                    st.rerun()

        with tab_u_portafolios:
            preset_name = st.text_input(
                "Nombre para guardar portafolio actual",
                placeholder="Ej. Portafolio Tech 3 Años",
                key="ui_preset_name",
            )
            if st.button("Guardar Portafolio Actual", use_container_width=True, key="btn_save_preset"):
                weights_to_store = {c: float(raw_weights[c]) for c in prices.columns}
                save_portfolio_preset(
                    name=preset_name,
                    tickers=", ".join(prices.columns),
                    weights=weights_to_store,
                    initial_capital=float(initial_capital),
                    period=period,
                    future_years=int(future_years),
                )
                st.session_state["feedback_msg"] = f"Portafolio '{preset_name.strip() or 'Nuevo'}' guardado en base de datos."
                st.rerun()

            st.markdown("---")
            saved_list = list_saved_portfolios()
            if not saved_list:
                st.caption("Aún no tienes portafolios guardados.")
            else:
                for item in saved_list:
                    st.markdown(
                        f'<div style="font-size:0.78rem;line-height:1.35;margin-bottom:4px;">'
                        f'<strong>{item["name"]}</strong><br/>'
                        f'<span style="color:#94A3B8;">{item["tickers"]} · ${item["initial_capital"]:,.0f} · {item["future_years"]}a</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    c_load, c_del = st.columns([3, 1])
                    with c_load:
                        if st.button("Cargar", key=f"load_p_{item['id']}", use_container_width=True):
                            st.session_state["tickers_input"] = item["tickers"]
                            st.session_state["initial_capital"] = float(item["initial_capital"])
                            st.session_state["period"] = item["period"]
                            st.session_state["future_years"] = int(item["future_years"])
                            for tk, w_val in item["weights"].items():
                                st.session_state[f"weight_{tk}"] = float(w_val)
                            st.session_state["feedback_msg"] = f"Portafolio '{item['name']}' cargado."
                            st.rerun()
                    with c_del:
                        if st.button("Borrar", key=f"del_p_{item['id']}", use_container_width=True):
                            delete_portfolio_preset(item["id"])
                            st.session_state["feedback_msg"] = f"Portafolio '{item['name']}' eliminado."
                            st.rerun()

if st.session_state["feedback_msg"]:
    st.toast(st.session_state["feedback_msg"])
    st.session_state["feedback_msg"] = ""

# --- NAVEGACIÓN EN DOS INTERFACES CLARAS + DATOS ---
tab_historico, tab_esperado, tab_datos = st.tabs([
    f"Récord Histórico ({hist_label_short})",
    f"Esperado de Ganancia ({fut_label_short} adelante)",
    "Historial de Precios (Datos)",
])


def build_growth_figure(height: int = 265) -> go.Figure:
    growth_df = metrics["assets_growth"].mul(initial_capital)
    port_series = metrics["cumulative_growth"] * initial_capital

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=port_series.index,
            y=port_series.values,
            mode="lines",
            name="Portafolio",
            line=dict(color="#00F0FF", width=2.6),
        )
    )
    line_colors = ["#1E56FF", "#38BDF8", "#818CF8", "#2DD4BF", "#A78BFA"]
    for idx, col in enumerate(growth_df.columns):
        fig.add_trace(
            go.Scatter(
                x=growth_df.index,
                y=growth_df[col].values,
                mode="lines",
                name=col,
                line=dict(color=line_colors[idx % len(line_colors)], width=1.4),
                opacity=0.85,
            )
        )
    fig.update_layout(
        height=height,
        margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        font=dict(family="Inter", size=11, color="#94A3B8"),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.10)", tickprefix="$", zeroline=False),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.02,
            bgcolor="rgba(16, 24, 37, 0.65)",
            font=dict(size=10, color="#E2E8F0"),
        ),
    )
    return fig


def build_drawdown_figure(height: int = 125) -> go.Figure:
    dd = metrics["drawdown_series"] * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values,
            mode="lines",
            name="Drawdown",
            line=dict(color="#FF4B5C", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(255, 75, 92, 0.22)",
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(t=6, b=18, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hovermode="x unified",
        font=dict(family="Inter", size=10, color="#94A3B8"),
        xaxis=dict(showgrid=False, title=f"Caídas desde máximos ({hist_label_short} · {hist_range})"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.08)", ticksuffix="%", zeroline=False),
    )
    return fig


def build_mc_figure(height: int = 390) -> go.Figure:
    days_axis = np.arange(horizon_days + 1)
    fig = go.Figure()

    path_colors = [
        "rgba(0, 240, 255, 0.12)",
        "rgba(30, 86, 255, 0.14)",
        "rgba(255, 75, 92, 0.11)",
        "rgba(148, 163, 184, 0.10)",
    ]
    sample_count = min(45, n_simulations)
    for i in range(sample_count):
        fig.add_trace(
            go.Scatter(
                x=days_axis,
                y=mc["paths"][:, i],
                mode="lines",
                line=dict(color=path_colors[i % len(path_colors)], width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_hline(
        y=initial_capital,
        line_dash="dot",
        line_color="rgba(148, 163, 184, 0.55)",
        annotation_text=f"Capital Inicial (${initial_capital:,.2f})",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color="#94A3B8"),
    )

    fig.add_trace(
        go.Scatter(
            x=days_axis,
            y=mc["p90_curve"],
            mode="lines",
            name=f"Escenario Optimista P90: ${mc['final_p90']:,.2f}",
            line=dict(color="#00F0FF", width=2.2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=days_axis,
            y=mc["p50_curve"],
            mode="lines",
            name=f"Ganancia Esperada (Mediana P50): ${mc['final_p50']:,.2f}",
            line=dict(color="#1E56FF", width=2.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=days_axis,
            y=mc["p10_curve"],
            mode="lines",
            name=f"Escenario Conservador P10: ${mc['final_p10']:,.2f}",
            line=dict(color="#FF4B5C", width=2.2, dash="dash"),
        )
    )

    fig.update_layout(
        height=height,
        margin=dict(t=10, b=24, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        font=dict(family="Inter", size=11, color="#94A3B8"),
        xaxis=dict(
            showgrid=False,
            title=f"Días bursátiles futuros ({fut_label_short} adelante · {fut_range}): 0 a {horizon_days}",
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.10)",
            tickprefix="$",
            title="Capital Proyectado (USD)",
            zeroline=False,
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.02,
            bgcolor="rgba(16, 24, 37, 0.72)",
            font=dict(size=10.5, color="#E2E8F0"),
        ),
    )
    return fig


def build_corr_figure(height: int = 260) -> go.Figure:
    corr = metrics["correlation_matrix"]
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale=[[0.0, "#132136"], [0.5, "#1E3A6E"], [1.0, "#3B66B8"]],
        zmin=0.0,
        zmax=1.0,
    )
    fig.update_traces(textfont=dict(size=12, color="#FFFFFF"))
    fig.update_layout(
        height=height,
        margin=dict(t=8, b=8, l=8, r=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        font=dict(family="Inter", size=11, color="#CBD5E1"),
        xaxis=dict(side="top", title=""),
        yaxis=dict(title=""),
    )
    return fig


# --- INTERFAZ 1: RÉCORD HISTÓRICO (AÑOS ATRÁS) ---
with tab_historico:
    st.markdown(
        f'<div class="section-banner">'
        f'<strong>Récord Histórico ({hist_label_short} · {hist_range}):</strong> '
        f'Desempeño real observado del portafolio hasta la fecha actual con un capital base de '
        f'<strong>${initial_capital:,.2f} USD</strong> · Perfil activo: <strong>{display_user_btn} ({user_data["risk_profile"]})</strong>.'
        f'</div>',
        unsafe_allow_html=True,
    )

    hist_final_val = float(metrics["cumulative_growth"].iloc[-1] * initial_capital)
    hist_net_gain = hist_final_val - initial_capital
    hist_total_pct = (hist_net_gain / initial_capital) * 100.0
    hist_sign = "+" if hist_net_gain >= 0 else "-"

    hist_kpi_html = (
        '<div class="kpi-grid">'
        '<div class="kpi-card">'
        f'<div class="kpi-label">Capital Final ({hist_label_short})</div>'
        f'<div class="kpi-value">${hist_final_val:,.2f}</div>'
        f'<div class="kpi-sub">{hist_sign}${abs(hist_net_gain):,.2f} ({hist_sign}{abs(hist_total_pct):.2f}%) en {hist_range}</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-label">Retorno Anualizado (CAGR)</div>'
        f'<div class="kpi-value">{metrics["cagr"] * 100:.2f}%</div>'
        f'<div class="kpi-sub">Meta usuario: {user_data["target_return"]:.1f}% anual</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-label">Volatilidad Anualizada</div>'
        f'<div class="kpi-value">{metrics["annual_volatility"] * 100:.2f}%</div>'
        f'<div class="kpi-sub">Ratio de Sharpe: {metrics["sharpe_ratio"]:.2f}</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-label">Máxima Caída Histórica</div>'
        f'<div class="kpi-value">{metrics["max_drawdown"] * 100:.2f}%</div>'
        f'<div class="kpi-sub">Peor retroceso en {hist_range}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(hist_kpi_html, unsafe_allow_html=True)

    st.markdown(
        f'<div class="panel-card"><div class="panel-title">Evolución del Récord Histórico ({hist_label_short} · {hist_range}) — Capital Inicial: ${initial_capital:,.0f} USD</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_growth_figure(275), use_container_width=True, config={"displayModeBar": False})
    st.plotly_chart(build_drawdown_figure(130), use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)

    col_h_left, col_h_right = st.columns(2, gap="medium")

    with col_h_left:
        st.markdown(
            f'<div class="panel-card"><div class="panel-title">Correlación Histórica entre Activos ({hist_label_short})</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_corr_figure(250), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with col_h_right:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Últimos Precios Registrados hasta Hoy</div>',
            unsafe_allow_html=True,
        )
        recent_df = prices.tail(6).copy()
        recent_df.index = recent_df.index.strftime("%d/%m/%Y")
        recent_df.index.name = "Fecha"
        st.dataframe(
            recent_df.style.format("${:,.2f}"),
            use_container_width=True,
            height=245,
        )
        st.markdown("</div>", unsafe_allow_html=True)

# --- INTERFAZ 2: ESPERADO DE GANANCIA EN AÑOS (CON DATOS HASTA EL MOMENTO) ---
with tab_esperado:
    st.markdown(
        f'<div class="section-banner">'
        f'<strong>Esperado de Ganancia a {fut_label_short} ({fut_range}):</strong> '
        f'Proyección calculada con los datos históricos disponibles hasta el momento '
        f'(base: <strong>{hist_label_short} · {hist_range}</strong>, {n_simulations:,} simulaciones Monte Carlo).'
        f'</div>',
        unsafe_allow_html=True,
    )

    exp_gain_p50 = mc["final_p50"] - initial_capital
    exp_pct_p50 = (exp_gain_p50 / initial_capital) * 100.0
    sign_p50 = "+" if exp_gain_p50 >= 0 else "-"

    exp_gain_p90 = mc["final_p90"] - initial_capital
    exp_pct_p90 = (exp_gain_p90 / initial_capital) * 100.0
    sign_p90 = "+" if exp_gain_p90 >= 0 else "-"

    exp_gain_p10 = mc["final_p10"] - initial_capital
    exp_pct_p10 = (exp_gain_p10 / initial_capital) * 100.0
    sign_p10 = "+" if exp_gain_p10 >= 0 else "-"

    mc_kpi_html = (
        '<div class="kpi-grid">'
        '<div class="kpi-card">'
        f'<div class="kpi-label">Ganancia Esperada ({fut_label_short} · P50)</div>'
        f'<div class="kpi-value">{sign_p50}${abs(exp_gain_p50):,.2f}</div>'
        f'<div class="kpi-sub">Capital final: ${mc["final_p50"]:,.2f} ({sign_p50}{abs(exp_pct_p50):.1f}%)</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-label">Ganancia Optimista (Percentil 90)</div>'
        f'<div class="kpi-value" style="color:#00F0FF;">{sign_p90}${abs(exp_gain_p90):,.2f}</div>'
        f'<div class="kpi-sub">Capital final: ${mc["final_p90"]:,.2f} ({sign_p90}{abs(exp_pct_p90):.1f}%)</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-label">Escenario Conservador (Percentil 10)</div>'
        f'<div class="kpi-value" style="color:#FF4B5C;">{sign_p10}${abs(exp_gain_p10):,.2f}</div>'
        f'<div class="kpi-sub">Capital final: ${mc["final_p10"]:,.2f} ({sign_p10}{abs(exp_pct_p10):.1f}%)</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-label">Probabilidad de Ganancia</div>'
        f'<div class="kpi-value">{mc["prob_profit"]:.1f}%</div>'
        f'<div class="kpi-sub">De superar ${initial_capital:,.2f} en {fut_range}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(mc_kpi_html, unsafe_allow_html=True)

    st.markdown(
        f'<div class="panel-card"><div class="panel-title">Proyección de Ganancia Esperada a {fut_label_short} ({fut_range}) — Base: {hist_label_short}</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_mc_figure(400), use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        f'<div class="panel-card"><div class="panel-title">Desglose de Ganancia Esperada por Año ({fut_range})</div>',
        unsafe_allow_html=True,
    )
    yearly_rows = []
    for yr_idx in range(1, future_years + 1):
        day_pos = yr_idx * 252
        target_year = current_year + yr_idx
        cap_p50 = float(mc["p50_curve"][day_pos])
        gain_p50 = cap_p50 - initial_capital
        pct_p50 = (gain_p50 / initial_capital) * 100.0
        cap_p90 = float(mc["p90_curve"][day_pos])
        cap_p10 = float(mc["p10_curve"][day_pos])
        prob_win = float((mc["paths"][day_pos, :] > initial_capital).mean() * 100.0)
        yearly_rows.append({
            "Horizonte": f"Año {yr_idx} ({target_year})",
            "Capital Esperado (P50)": cap_p50,
            "Ganancia Esperada ($)": gain_p50,
            "Rentabilidad (%)": pct_p50,
            "Escenario Optimista (P90)": cap_p90,
            "Escenario Conservador (P10)": cap_p10,
            "Prob. de Ganancia": prob_win,
        })

    yearly_df = pd.DataFrame(yearly_rows).set_index("Horizonte")
    st.dataframe(
        yearly_df.style.format({
            "Capital Esperado (P50)": "${:,.2f}",
            "Ganancia Esperada ($)": "${:+,.2f}",
            "Rentabilidad (%)": "{:+.2f}%",
            "Escenario Optimista (P90)": "${:,.2f}",
            "Escenario Conservador (P10)": "${:,.2f}",
            "Prob. de Ganancia": "{:.1f}%",
        }),
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# --- INTERFAZ 3: HISTORIAL DE PRECIOS (DATOS) ---
with tab_datos:
    st.markdown(
        f'<div class="panel-card"><div class="panel-title">Serie Histórica de Precios de Cierre Ajustados ({hist_label_short} · {hist_range})</div>',
        unsafe_allow_html=True,
    )
    display_prices = prices.copy()
    display_prices.index = display_prices.index.strftime("%Y-%m-%d")
    display_prices.index.name = "Fecha"
    st.dataframe(display_prices.style.format("${:,.2f}"), use_container_width=True, height=400)
    csv_bytes = display_prices.to_csv().encode("utf-8")
    st.download_button(
        label="Exportar Serie Histórica (CSV)",
        data=csv_bytes,
        file_name="historial_precios_portafolio.csv",
        mime="text/csv",
    )
    st.markdown("</div>", unsafe_allow_html=True)
