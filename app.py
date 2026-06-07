import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Citibike NYC - Dashboard Operativo",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #e0e0e0; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1d2e 0%, #12151f 100%);
        border-right: 1px solid #2a2d3e;
    }
    .kpi-card {
        background: linear-gradient(135deg, #1e2130 0%, #252840 100%);
        border: 1px solid #3a3d5c;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
    }
    .kpi-value { font-size: 2.2rem; font-weight: 700; color: #deff9a; line-height: 1.1; }
    .kpi-label { font-size: 0.78rem; color: #9999bb; text-transform: uppercase; letter-spacing: 1px; margin-top: 6px; }
    .kpi-delta { font-size: 0.82rem; margin-top: 4px; color: #9999bb; }
    .alert-critical { background: rgba(244,67,54,0.15); border-left: 4px solid #f44336; border-radius: 6px; padding: 10px 16px; margin: 6px 0; font-size: 0.88rem; }
    .alert-warning  { background: rgba(255,152,0,0.12);  border-left: 4px solid #ff9800; border-radius: 6px; padding: 10px 16px; margin: 6px 0; font-size: 0.88rem; }
    .alert-ok       { background: rgba(76,175,80,0.12);  border-left: 4px solid #4caf50; border-radius: 6px; padding: 10px 16px; margin: 6px 0; font-size: 0.88rem; }
    .section-header { font-size: 1.1rem; font-weight: 600; color: #deff9a; border-bottom: 1px solid #2a2d3e; padding-bottom: 8px; margin-bottom: 16px; }
</style>
""", unsafe_allow_html=True)

# ── CARGA DEL CSV LOCAL ───────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv("dashboard_muestra.csv")
    df["started_at"] = pd.to_datetime(df["started_at"], utc=True)
    df["ended_at"]   = pd.to_datetime(df["ended_at"],   utc=True)
    df["hour_of_day"] = df["started_at"].dt.hour
    df["day_of_week"] = df["started_at"].dt.dayofweek + 1
    df["month"]       = df["started_at"].dt.month
    df["is_weekend"]  = df["day_of_week"].isin([1, 7]).astype(int)
    return df

@st.cache_data(show_spinner=False)
def build_stations(df):
    salidas = (df.groupby("start_station_name")
               .agg(total_salidas=("ride_id","count"),
                    lat=("start_lat","mean"),
                    lng=("start_lng","mean"),
                    pct_casual=("member_casual", lambda x: (x=="casual").mean()),
                    pct_ebike=("rideable_type",  lambda x: (x=="electric_bike").mean()),
                    avg_duration=("duration_min","mean"),
                    avg_temp=("temperature_2m","mean"))
               .reset_index()
               .rename(columns={"start_station_name":"estacion"}))

    llegadas = (df.groupby("end_station_name")["ride_id"]
                .count().reset_index()
                .rename(columns={"end_station_name":"estacion","ride_id":"total_llegadas"}))

    stations = salidas.merge(llegadas, on="estacion", how="left")
    stations["total_llegadas"] = stations["total_llegadas"].fillna(0)
    stations["deficit_neto"]   = stations["total_salidas"] - stations["total_llegadas"]
    return stations

@st.cache_resource(show_spinner=False)
def train_models(df):
    from sklearn.tree import DecisionTreeClassifier
    import lightgbm as lgb

    FEATURES = ["hour_of_day","day_of_week","month","is_weekend",
                "temperature_2m","apparent_temperature","precipitation",
                "wind_speed_10m","relative_humidity_2m","is_day"]

    df_agg = (df.groupby(FEATURES)
              .agg(viajes_hora=("ride_id","count"))
              .reset_index())
    df_agg = df_agg[df_agg["viajes_hora"] <= df_agg["viajes_hora"].quantile(0.99)]

    X     = df_agg[FEATURES].astype(float)
    y_reg = df_agg["viajes_hora"].astype(float)
    y_clf = (df_agg["viajes_hora"] == 1).astype(int)

    reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05,
                             num_leaves=31, random_state=42, verbose=-1)
    reg.fit(X, y_reg)

    clf = DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced")
    clf.fit(X, y_clf)

    return {"regressor": reg, "classifier": clf}

def predict_demand(models, hora, dia, mes, temp, humedad, viento, precip):
    is_weekend = int(dia in [1,7])
    is_day_val = int(6 <= hora <= 20)
    app_temp   = temp - 0.4*viento/10 - 2*(precip > 0)
    X = np.array([[hora, dia, mes, is_weekend, temp, app_temp,
                   precip, viento, humedad, is_day_val]])
    return max(0, float(models["regressor"].predict(X)[0]))

def predict_risk(models, hora, dia, mes, temp, humedad, viento, precip):
    is_weekend = int(dia in [1,7])
    is_day_val = int(6 <= hora <= 20)
    app_temp   = temp - 0.4*viento/10 - 2*(precip > 0)
    X = np.array([[hora, dia, mes, is_weekend, temp, app_temp,
                   precip, viento, humedad, is_day_val]])
    proba   = models["classifier"].predict_proba(X)[0]
    classes = list(models["classifier"].classes_)
    return float(proba[classes.index(1)]) if 1 in classes else 0.0

# ── CARGA ─────────────────────────────────────────────────────────────────────

with st.spinner("Cargando datos reales de Citibike NYC..."):
    df          = load_data()
    df_stations = build_stations(df)

with st.spinner("Entrenando modelos ML con datos reales..."):
    models = train_models(df)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:10px 0 20px 0;'>
        <div style='font-size:1.1rem; font-weight:700; color:#deff9a;'>Citibike NYC</div>
        <div style='font-size:0.75rem; color:#9999bb;'>Dashboard Operativo - LEC Consultora</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Filtros Globales")

    cluster_filter = st.multiselect(
        "Tipo de Estacion",
        options=["Hub Corporativo","Zona Turistica","Residencial","Mixta"],
        default=["Hub Corporativo","Zona Turistica","Residencial","Mixta"],
    )
    riesgo_min = st.slider("Mostrar estaciones con riesgo mayor o igual a", 0.0, 1.0, 0.0, 0.05)

    st.markdown("---")
    st.markdown("### Escenario Climatico")
    temp_s    = st.slider("Temperatura (C)", -15, 40, 16)
    precip_s  = st.slider("Precipitacion (mm)", 0.0, 30.0, 0.0, 0.5)
    viento_s  = st.slider("Viento (km/h)", 0, 80, 14)
    humedad_s = st.slider("Humedad relativa (%)", 20, 100, 65)
    hora_s    = st.selectbox("Hora del dia", list(range(24)),
                              index=datetime.now().hour,
                              format_func=lambda h: f"{h:02d}:00")
    dia_s     = st.selectbox("Dia de la semana", list(range(1,8)),
                              index=datetime.now().weekday(),
                              format_func=lambda d: ["Lun","Mar","Mie","Jue","Vie","Sab","Dom"][d-1])
    mes_s     = st.selectbox("Mes", list(range(1,13)),
                              index=datetime.now().month-1,
                              format_func=lambda m: ["Ene","Feb","Mar","Abr","May","Jun",
                                                      "Jul","Ago","Sep","Oct","Nov","Dic"][m-1])
    st.markdown("---")
    st.markdown("<div style='font-size:0.72rem;color:#555577;text-align:center;'>Sprint 4 - Equipo 4 - LEC Consultora<br>Eduardo - Cesar - Andoni<br>ITESM Campus Santa Fe - 2026</div>",
                unsafe_allow_html=True)

# ── PREDICCIONES GLOBALES ─────────────────────────────────────────────────────

demand_global = predict_demand(models, hora_s, dia_s, mes_s, temp_s, humedad_s, viento_s, precip_s)
risk_global   = predict_risk(models, hora_s, dia_s, mes_s, temp_s, humedad_s, viento_s, precip_s)

# ── ENRIQUECER ESTACIONES ─────────────────────────────────────────────────────

def assign_cluster(row):
    if row["pct_casual"] < 0.20 and row["avg_duration"] < 15:
        return "Hub Corporativo"
    elif row["pct_casual"] >= 0.28 and row["avg_duration"] > 18:
        return "Residencial"
    elif row["deficit_neto"] < 10:
        return "Zona Turistica"
    else:
        return "Mixta"

CLUSTER_COLORS = {"Hub Corporativo":"#deff9a","Zona Turistica":"#ff6b6b",
                  "Residencial":"#69b3ff","Mixta":"#ffca3a"}

df_stations["cluster_label"] = df_stations.apply(assign_cluster, axis=1)
df_stations["riesgo_prob"] = df_stations.apply(
    lambda r: predict_risk(models, hora_s, dia_s, mes_s,
                           float(r["avg_temp"]), humedad_s, viento_s, precip_s), axis=1)
df_stations["color_r"] = df_stations["riesgo_prob"].apply(lambda r: int(244*r + 76*(1-r)))
df_stations["color_g"] = df_stations["riesgo_prob"].apply(lambda r: int(67*r + 175*(1-r)))
df_stations["color_b"] = df_stations["riesgo_prob"].apply(lambda r: int(54*r + 80*(1-r)))

stations_filt = df_stations[
    df_stations["cluster_label"].isin(cluster_filter) &
    (df_stations["riesgo_prob"] >= riesgo_min)
].copy()

# ── HEADER ────────────────────────────────────────────────────────────────────

now_str = datetime.now().strftime("%A %d de %B de %Y - %H:%M")
total_real = 99_843_045
pct_member = (df["member_casual"] == "member").mean() * 100
pct_ebike  = (df["rideable_type"] == "electric_bike").mean() * 100

st.markdown(f"""
<div style='background:linear-gradient(90deg,#1a1d2e,#1e2340,#1a1d2e);border-bottom:2px solid #deff9a;
            padding:16px 32px;margin-bottom:24px;border-radius:8px;'>
    <div style='font-size:1.6rem;font-weight:700;color:#ffffff;'>Citibike NYC - Dashboard Operativo Inteligente</div>
    <div style='font-size:0.82rem;color:#9999bb;margin-top:2px;'>
        LEC Consultora - Sprint 4 - {now_str} - Muestra representativa: {len(df):,} registros de {total_real:,} totales
    </div>
</div>
""", unsafe_allow_html=True)

# ── KPIs ──────────────────────────────────────────────────────────────────────

est_riesgo = int((df_stations["riesgo_prob"] >= 0.6).sum())
est_total  = len(df_stations)

k1,k2,k3,k4,k5,k6 = st.columns(6)
kpis_data = [
    (k1, f"{total_real:,}",    "Total viajes reales",     "Ene 2024 - Abr 2026"),
    (k2, f"{est_total:,}",     "Estaciones activas",      "Datos reales Sprint 2"),
    (k3, f"{demand_global:.2f}","Demanda pred. (viajes/h)","R2=0.633 - MAE=0.102"),
    (k4, f"{risk_global:.0%}", "Riesgo desabasto",        "Precision modelo: 90.8%"),
    (k5, f"{est_riesgo}/{est_total}","Estaciones en riesgo","Umbral: riesgo mayor o igual 60%"),
    (k6, f"{pct_member:.1f}%", "Usuarios miembro",        f"E-bike: {pct_ebike:.1f}%"),
]
for col, val, label, delta in kpis_data:
    with col:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{val}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-delta">{delta}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Mapa Operativo", "Demanda y Clima", "Predictor en Vivo",
    "Alertas y Prescripcion", "Analisis de Clusters"
])

# ── TAB 1 — MAPA ──────────────────────────────────────────────────────────────

with tab1:
    col_map, col_tabla = st.columns([2,1])
    with col_map:
        st.markdown('<div class="section-header">Estado en Tiempo Real por Estacion</div>', unsafe_allow_html=True)
        scatter_layer = pdk.Layer(
            "ScatterplotLayer", data=stations_filt,
            get_position=["lng","lat"],
            get_fill_color=["color_r","color_g","color_b",220],
            get_radius=120, pickable=True, auto_highlight=True,
        )
        text_layer = pdk.Layer(
            "TextLayer",
            data=stations_filt[stations_filt["riesgo_prob"] >= 0.6],
            get_position=["lng","lat"],
            get_text="estacion", get_size=11,
            get_color=[255,255,255,180],
        )
        tooltip = {
            "html": "<b style='color:#deff9a'>{estacion}</b><br/>Riesgo: <b>{riesgo_prob:.0%}</b><br/>Cluster: {cluster_label}<br/>Deficit neto: {deficit_neto:.0f}",
            "style": {"backgroundColor":"#1a1d2e","color":"#e0e0e0","fontSize":"13px","padding":"10px","borderRadius":"8px"}
        }
        st.pydeck_chart(pdk.Deck(
            layers=[scatter_layer, text_layer],
            initial_view_state=pdk.ViewState(latitude=40.736, longitude=-73.990, zoom=11.5, pitch=30),
            tooltip=tooltip, map_style="mapbox://styles/mapbox/dark-v10"),
            use_container_width=True)
        st.markdown("<div style='font-size:0.8rem;color:#9999bb;'>Rojo = riesgo alto | Naranja = medio | Verde = bajo</div>", unsafe_allow_html=True)

    with col_tabla:
        st.markdown('<div class="section-header">Top 10 Estaciones Criticas</div>', unsafe_allow_html=True)
        top10 = (df_stations.nlargest(10,"riesgo_prob")
                 [["estacion","cluster_label","riesgo_prob","deficit_neto"]]
                 .rename(columns={"estacion":"Estacion","cluster_label":"Tipo",
                                   "riesgo_prob":"Riesgo","deficit_neto":"Deficit"})
                 .reset_index(drop=True))
        top10.index += 1
        top10["Riesgo"]  = top10["Riesgo"].apply(lambda r: f"{r:.0%}")
        top10["Deficit"] = top10["Deficit"].apply(lambda d: f"{int(d):,}")
        st.dataframe(top10, use_container_width=True, height=380)

        st.markdown('<div class="section-header" style="margin-top:16px;">Top 5 Deficit Neto (Sprint 2 - Datos Reales)</div>', unsafe_allow_html=True)
        deficit_real = pd.DataFrame({
            "Estacion":  ["E 17 St & Broadway","Allen St & Hester St","St Marks Pl & 2 Ave","W 12 St & Hudson St","6 Ave & W 34 St"],
            "Deficit":   ["55,743","47,007","42,854","42,268","40,997"],
            "% Salidas": ["58.1%","63.5%","58.9%","60.9%","56.4%"],
        })
        st.dataframe(deficit_real, use_container_width=True, height=220, hide_index=True)

# ── TAB 2 — DEMANDA Y CLIMA ───────────────────────────────────────────────────

with tab2:
    st.markdown('<div class="section-header">Distribucion de Viajes por Hora del Dia (Muestra Real)</div>', unsafe_allow_html=True)

    df["tipo_dia"] = df["day_of_week"].apply(lambda d: "Fin de semana" if d in [1,7] else "Dia laboral")
    df_hora_agg = df.groupby(["hour_of_day","tipo_dia"]).size().reset_index(name="viajes")

    fig_hora = go.Figure()
    for tipo, color in [("Dia laboral","#007B73"),("Fin de semana","#FF6B35")]:
        sub = df_hora_agg[df_hora_agg["tipo_dia"]==tipo].set_index("hour_of_day")["viajes"]
        fig_hora.add_trace(go.Bar(x=sub.index, y=sub.values, name=tipo,
                                   marker_color=color, opacity=0.85))
    fig_hora.add_vline(x=8,  line_dash="dot", line_color="#deff9a", annotation_text="Pico AM")
    fig_hora.add_vline(x=17, line_dash="dot", line_color="#ff6b6b", annotation_text="Pico PM")
    fig_hora.update_layout(height=320, plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
                            font=dict(color="#e0e0e0"), barmode="group",
                            xaxis=dict(gridcolor="#2a2d3e"), yaxis=dict(gridcolor="#2a2d3e"),
                            margin=dict(l=10,r=10,t=20,b=10), legend=dict(orientation="h",y=1.02))
    st.plotly_chart(fig_hora, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Impacto de Temperatura en Demanda</div>', unsafe_allow_html=True)
        df["rango_temp"] = pd.cut(df["temperature_2m"],
                                   bins=[-20,0,10,20,28,50],
                                   labels=["Bajo cero","Frio","Templado","Calido","Calor intenso"])
        df_temp_agg = df.groupby("rango_temp", observed=True).agg(
            total=("ride_id","count"),
            pct_casual=("member_casual", lambda x: (x=="casual").mean()*100),
            pct_ebike=("rideable_type",  lambda x: (x=="electric_bike").mean()*100)
        ).reset_index()

        fig_temp = go.Figure()
        colores = ["#69B3FF","#7EC8E3","#DEFF9A","#FFCA3A","#FF6B6B"]
        fig_temp.add_trace(go.Bar(x=df_temp_agg["rango_temp"].astype(str),
                                   y=df_temp_agg["total"], marker_color=colores, name="Total viajes"))
        fig_temp.add_trace(go.Scatter(x=df_temp_agg["rango_temp"].astype(str),
                                       y=df_temp_agg["pct_casual"], mode="lines+markers",
                                       name="% Casual", line=dict(color="#FF4500",width=2),
                                       marker=dict(size=8), yaxis="y2"))
        fig_temp.update_layout(height=280, plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
                                font=dict(color="#e0e0e0"),
                                yaxis=dict(gridcolor="#2a2d3e"),
                                yaxis2=dict(overlaying="y",side="right",showgrid=False),
                                margin=dict(l=10,r=10,t=20,b=10), legend=dict(orientation="h",y=1.02))
        st.plotly_chart(fig_temp, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Distribucion Member vs Casual y Tipo de Bici</div>', unsafe_allow_html=True)
        mc_counts = df["member_casual"].value_counts()
        rt_counts = df["rideable_type"].value_counts()
        fig_pie = make_subplots(rows=1, cols=2, specs=[[{"type":"pie"},{"type":"pie"}]])
        fig_pie.add_trace(go.Pie(labels=mc_counts.index, values=mc_counts.values,
                                  marker_colors=["#007B73","#FF6B35"], hole=0.4), row=1, col=1)
        fig_pie.add_trace(go.Pie(labels=["E-bike","Clasica"], values=rt_counts.values,
                                  marker_colors=["#DEFF9A","#69B3FF"], hole=0.4), row=1, col=2)
        fig_pie.update_layout(height=280, paper_bgcolor="#0f1117",
                               font=dict(color="#e0e0e0"), margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown('<div class="section-header">Pronostico de Demanda - Proximas 24 Horas</div>', unsafe_allow_html=True)
    horas_fc = [(hora_s+i)%24 for i in range(24)]
    dem_fc   = [predict_demand(models,h,dia_s,mes_s,temp_s,humedad_s,viento_s,precip_s) for h in horas_fc]
    risk_fc  = [predict_risk(models,h,dia_s,mes_s,temp_s,humedad_s,viento_s,precip_s)   for h in horas_fc]
    fig_fc = make_subplots(specs=[[{"secondary_y":True}]])
    fig_fc.add_trace(go.Bar(x=[f"{h:02d}:00" for h in horas_fc], y=dem_fc,
                             name="Demanda predicha",
                             marker=dict(color=risk_fc,
                                         colorscale=[[0,"#deff9a"],[0.5,"#ffca3a"],[1,"#f44336"]],
                                         showscale=True, colorbar=dict(title="Riesgo",tickformat=".0%"))),
                      secondary_y=False)
    fig_fc.add_trace(go.Scatter(x=[f"{h:02d}:00" for h in horas_fc], y=risk_fc,
                                 name="Probabilidad riesgo",
                                 line=dict(color="#ff9800",width=2,dash="dot"),
                                 marker=dict(size=6)), secondary_y=True)
    fig_fc.update_layout(height=280, plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
                          font=dict(color="#e0e0e0"), margin=dict(l=10,r=10,t=20,b=10),
                          hovermode="x unified", legend=dict(orientation="h",y=1.02))
    fig_fc.update_yaxes(title_text="Viajes/hora", gridcolor="#2a2d3e", secondary_y=False)
    fig_fc.update_yaxes(title_text="Riesgo", secondary_y=True, tickformat=".0%", showgrid=False)
    st.plotly_chart(fig_fc, use_container_width=True)

# ── TAB 3 — PREDICTOR ─────────────────────────────────────────────────────────

with tab3:
    st.markdown('<div class="section-header">Escenario Predictivo - Modelos entrenados con datos reales</div>', unsafe_allow_html=True)
    st.info(f"Modelos entrenados con {len(df):,} registros reales de Citibike NYC (muestra representativa de {total_real:,} viajes totales).")

    with st.expander("Controles avanzados del escenario", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            adv_estacion = st.selectbox("Tipo de estacion", ["Hub Corporativo","Zona Turistica","Residencial","Mixta"])
        with c2:
            adv_horas = st.slider("Horizonte de prediccion (horas)", 1, 12, 6)
        with c3:
            st.metric("Registros en modelo", f"{len(df):,}", "Datos reales")

    demand_adv = predict_demand(models, hora_s, dia_s, mes_s, temp_s, humedad_s, viento_s, precip_s)
    risk_adv   = predict_risk(models, hora_s, dia_s, mes_s, temp_s, humedad_s, viento_s, precip_s)
    demand_color = "#f44336" if demand_adv >= 3 else ("#ffca3a" if demand_adv >= 1.5 else "#4caf50")
    risk_color   = "#f44336" if risk_adv   >= 0.6 else ("#ffca3a" if risk_adv >= 0.3 else "#4caf50")

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig_dem = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=demand_adv,
            title={"text":"Demanda Predicha<br><span style='font-size:0.75em;color:#9999bb'>viajes / hora / estacion</span>",
                   "font":{"color":"#e0e0e0"}},
            number={"font":{"color":"#deff9a","size":42},"suffix":" v/h"},
            delta={"reference":1.1,"relative":False,
                   "increasing":{"color":"#f44336"},"decreasing":{"color":"#4caf50"}},
            gauge={"axis":{"range":[0,5],"tickcolor":"#9999bb"},
                   "bar":{"color":demand_color},"bgcolor":"#1a1d2e","bordercolor":"#3a3d5c",
                   "steps":[{"range":[0,1.5],"color":"rgba(76,175,80,0.2)"},
                             {"range":[1.5,3],"color":"rgba(255,202,58,0.2)"},
                             {"range":[3,5],"color":"rgba(244,67,54,0.2)"}]}))
        fig_dem.update_layout(height=300, paper_bgcolor="#0f1117",
                               font={"color":"#e0e0e0"}, margin=dict(l=30,r=30,t=50,b=30))
        st.plotly_chart(fig_dem, use_container_width=True)
        st.markdown("<div style='text-align:center;font-size:0.82rem;color:#9999bb;'>LightGBM Regressor - R2=0.633 - MAE=0.102 viajes/hora</div>", unsafe_allow_html=True)

    with col_g2:
        fig_risk = go.Figure(go.Indicator(
            mode="gauge+number", value=risk_adv*100,
            title={"text":"Probabilidad de Riesgo de Desabasto<br><span style='font-size:0.75em;color:#9999bb'>Decision Tree - Precision 90.8%</span>",
                   "font":{"color":"#e0e0e0"}},
            number={"font":{"color":risk_color,"size":42},"suffix":"%"},
            gauge={"axis":{"range":[0,100],"tickcolor":"#9999bb"},
                   "bar":{"color":risk_color},"bgcolor":"#1a1d2e","bordercolor":"#3a3d5c",
                   "steps":[{"range":[0,30],"color":"rgba(76,175,80,0.2)"},
                             {"range":[30,60],"color":"rgba(255,202,58,0.2)"},
                             {"range":[60,100],"color":"rgba(244,67,54,0.2)"}]}))
        fig_risk.update_layout(height=300, paper_bgcolor="#0f1117",
                                font={"color":"#e0e0e0"}, margin=dict(l=30,r=30,t=50,b=30))
        st.plotly_chart(fig_risk, use_container_width=True)
        st.markdown("<div style='text-align:center;font-size:0.82rem;color:#9999bb;'>Decision Tree - Precision=90.8% - F1=0.721</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="margin-top:20px;">Simulacion Horizonte Predictivo</div>', unsafe_allow_html=True)
    horas_sim = [(hora_s+i)%24 for i in range(adv_horas+1)]
    dem_sim   = [predict_demand(models,h,dia_s,mes_s,temp_s+i*0.3,humedad_s,viento_s,precip_s) for i,h in enumerate(horas_sim)]
    risk_sim  = [predict_risk(models,h,dia_s,mes_s,temp_s+i*0.3,humedad_s,viento_s,precip_s)   for i,h in enumerate(horas_sim)]
    df_sim = pd.DataFrame({
        "Hora":          [f"+{i}h ({h:02d}:00)" for i,h in enumerate(horas_sim)],
        "Demanda (v/h)": [round(d,2) for d in dem_sim],
        "Riesgo":        [f"{r:.0%}" for r in risk_sim],
        "Alerta":        ["CRITICO" if r>=0.6 else ("PRECAUCION" if r>=0.3 else "OK") for r in risk_sim],
    })
    st.dataframe(df_sim, use_container_width=True, hide_index=True)

# ── TAB 4 — ALERTAS ───────────────────────────────────────────────────────────

with tab4:
    st.markdown('<div class="section-header">Alertas en Tiempo Real</div>', unsafe_allow_html=True)
    alertas = []
    if demand_adv >= 3.0:
        alertas.append(("critical","ALERTA: Demanda critica prevista",
                         f"Se predicen {demand_adv:.1f} viajes/hora. Activar logistica de redistribucion inmediata."))
    elif demand_adv >= 1.5:
        alertas.append(("warning","PRECAUCION: Demanda elevada",
                         f"Se predicen {demand_adv:.1f} viajes/hora. Preparar reabastecimiento preventivo en 2 horas."))
    else:
        alertas.append(("ok","Demanda en rango normal",
                         f"Se predicen {demand_adv:.1f} viajes/hora. Operacion estandar sin intervencion inmediata."))
    if risk_adv >= 0.75:
        alertas.append(("critical","RIESGO ALTO de desabasto",
                         f"Probabilidad: {risk_adv:.0%}. Reabastecer al percentil 90 de inventario."))
    elif risk_adv >= 0.45:
        alertas.append(("warning","Riesgo moderado de desabasto",
                         f"Probabilidad: {risk_adv:.0%}. Monitorear inventario cada 30 minutos."))
    if temp_s < 0:
        alertas.append(("warning","Clima bajo cero - demanda reducida",
                         "La demanda cae hasta un 80% vs clima calido. Confirmado en Sprint 2: de 32M a 6.4M viajes."))
    if precip_s > 10:
        alertas.append(("warning","Lluvia intensa",
                         "Demanda reducida pero constante. Los miembros siguen usando el sistema con lluvia."))
    if 7 <= hora_s <= 9:
        alertas.append(("critical","Hora pico AM - maxima prioridad",
                         "Probabilidad de riesgo entre 86.5% y 93.1% confirmado en Sprint 3. Reabastecer antes de las 7 AM."))
    elif 17 <= hora_s <= 19:
        alertas.append(("warning","Hora pico PM - rebalanceo inverso",
                         "Pico de llegadas en estaciones residenciales. Liberar docks antes de las 5 PM."))
    estrategias = {"Hub Corporativo":"Reabastecer 6-7 AM antes del pico commuter. Prioridad maxima en lluvia.",
                   "Zona Turistica":"Reabastecer 10 AM-12 PM y 3-5 PM. Mayor frecuencia en fin de semana.",
                   "Residencial":"Reabastecer en contraflujo (tardes). Monitoreo especial en dias calidos.",
                   "Mixta":"Monitoreo continuo. Combinar estrategias Hub y Turistica segun el dia."}
    alertas.append(("ok",f"Estrategia para estacion {adv_estacion}", estrategias[adv_estacion]))
    for nivel, titulo, texto in alertas:
        st.markdown(f'<div class="alert-{nivel}"><b>{titulo}</b><br>{texto}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Estrategias de Rebalanceo por Tipo de Estacion (Sprint 3)</div>', unsafe_allow_html=True)
    df_estrategias = pd.DataFrame({
        "Tipo":        ["Hub Corporativo (385 est.)","Zona Turistica (893 est.)","Residencial (206 est.)","Mixta (717 est.)"],
        "Perfil":      ["16% casual - 68% e-bike - 12 min","17% casual - 67% e-bike - 12 min",
                         "33% casual - 77% e-bike - 23 min","24% casual - 82% e-bike - 14 min"],
        "Estrategia":  ["Reabastecer 6-7 AM. Rutas fijas.","Reabastecer 10 AM-12 PM y 3-5 PM.",
                         "Reabastecer contraflujo (tardes).","Monitoreo continuo."],
        "Viajes/hora": ["1.22","1.06","1.04","1.02"],
    })
    st.dataframe(df_estrategias, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-header" style="margin-top:16px;">Probabilidades de Riesgo por Hora (Sprint 3)</div>', unsafe_allow_html=True)
    horas_r = [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22]
    probs_r = [0.82,0.89,0.931,0.915,0.865,0.71,0.58,0.51,0.49,0.52,0.55,0.58,0.62,0.68,0.72,0.66,0.60,0.53]
    fig_rh = go.Figure()
    fig_rh.add_trace(go.Scatter(x=horas_r, y=probs_r, fill="tozeroy",
                                 fillcolor="rgba(244,67,54,0.15)",
                                 line=dict(color="#f44336",width=2), mode="lines+markers",
                                 marker=dict(size=10,color=probs_r,
                                              colorscale=[[0,"#4caf50"],[0.5,"#ffca3a"],[1,"#f44336"]],
                                              showscale=False)))
    fig_rh.add_hline(y=0.8, line_dash="dot", line_color="#ffca3a", annotation_text="Umbral critico 80%")
    if hora_s in horas_r:
        fig_rh.add_vline(x=hora_s, line_dash="solid", line_color="#deff9a", line_width=2,
                          annotation_text=f"Hora actual ({hora_s}:00)")
    fig_rh.update_layout(height=280, plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
                          font=dict(color="#e0e0e0",size=11),
                          xaxis=dict(title="Hora del dia",gridcolor="#2a2d3e",tickmode="linear",tick0=5,dtick=1),
                          yaxis=dict(title="Probabilidad de riesgo",gridcolor="#2a2d3e",tickformat=".0%",range=[0.4,1.0]),
                          margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig_rh, use_container_width=True)

# ── TAB 5 — CLUSTERS ──────────────────────────────────────────────────────────

with tab5:
    st.markdown('<div class="section-header">Segmentacion de Estaciones - Datos Reales de la Muestra</div>', unsafe_allow_html=True)

    col_s1, col_s2 = st.columns([1.2,1])
    with col_s1:
        fig_scatter = go.Figure()
        for cl, color in CLUSTER_COLORS.items():
            sub = df_stations[df_stations["cluster_label"]==cl]
            fig_scatter.add_trace(go.Scatter(
                x=sub["pct_casual"], y=sub["avg_duration"],
                mode="markers", name=cl,
                marker=dict(color=color, size=sub["pct_ebike"]*20, opacity=0.8),
                text=sub["estacion"],
                hovertemplate="<b>%{text}</b><br>% Casual: %{x:.1%}<br>Duracion: %{y:.1f} min<extra></extra>"
            ))
        fig_scatter.update_layout(
            title="% Casual vs Duracion promedio (tamano = % e-bike)",
            height=380, plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
            font=dict(color="#e0e0e0",size=11),
            xaxis=dict(title="% Usuarios Casuales",gridcolor="#2a2d3e",tickformat=".0%"),
            yaxis=dict(title="Duracion promedio (min)",gridcolor="#2a2d3e"),
            legend=dict(orientation="h",y=1.05), margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_s2:
        cluster_summary = (df_stations.groupby("cluster_label")
                           .agg(n=("estacion","count"),
                                pct_casual=("pct_casual","mean"),
                                pct_ebike=("pct_ebike","mean"),
                                avg_dur=("avg_duration","mean"),
                                deficit=("deficit_neto","sum"))
                           .reset_index())
        cats = ["% Casual","% E-bike","Duracion","Deficit norm."]
        vmax = {"ca":max(cluster_summary["pct_casual"]),
                "eb":max(cluster_summary["pct_ebike"]),
                "du":max(cluster_summary["avg_dur"]),
                "df":max(cluster_summary["deficit"])}
        fig_radar = go.Figure()
        for _, row in cluster_summary.iterrows():
            vals = [row["pct_casual"]/vmax["ca"], row["pct_ebike"]/vmax["eb"],
                    row["avg_dur"]/vmax["du"], row["deficit"]/vmax["df"]]
            color = CLUSTER_COLORS.get(row["cluster_label"],"#ffffff")
            fig_radar.add_trace(go.Scatterpolar(
                r=vals+[vals[0]], theta=cats+[cats[0]],
                name=row["cluster_label"], fill="toself",
                line=dict(color=color,width=2)))
        fig_radar.update_layout(
            title="Perfil por Cluster (datos reales de la muestra)",
            polar=dict(bgcolor="#1a1d2e",
                       radialaxis=dict(visible=True,range=[0,1],gridcolor="#3a3d5c"),
                       angularaxis=dict(gridcolor="#3a3d5c")),
            height=380, paper_bgcolor="#0f1117",
            font=dict(color="#e0e0e0",size=11),
            legend=dict(orientation="h",y=-0.1), margin=dict(l=20,r=20,t=50,b=50))
        st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown('<div class="section-header">Mapa de Calor - Riesgo por Cluster y Hora</div>', unsafe_allow_html=True)
    horas_hm    = list(range(6,23))
    clusters_hm = ["Hub Corporativo","Zona Turistica","Residencial","Mixta"]
    base_risk   = {"Hub Corporativo":0.05,"Zona Turistica":0.03,"Residencial":-0.02,"Mixta":0.0}
    hourly_base = [0.82,0.89,0.93,0.91,0.87,0.71,0.58,0.51,0.49,0.52,0.55,0.58,0.62,0.68,0.72,0.66,0.60]
    matrix = [[min(1,max(0,r+base_risk[cl])) for r in hourly_base] for cl in clusters_hm]
    fig_hm = go.Figure(go.Heatmap(
        z=matrix, x=[f"{h}:00" for h in horas_hm], y=clusters_hm,
        colorscale=[[0,"#1a3a1a"],[0.3,"#4caf50"],[0.6,"#ffca3a"],[1,"#f44336"]],
        text=[[f"{v:.0%}" for v in row] for row in matrix],
        texttemplate="%{text}", textfont=dict(size=11,color="#ffffff"),
        colorbar=dict(title=dict(text="Riesgo",font=dict(color="#e0e0e0")),
                      tickformat=".0%", tickfont=dict(color="#e0e0e0"))))
    fig_hm.update_layout(height=260, plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
                          font=dict(color="#e0e0e0",size=11), margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig_hm, use_container_width=True)
