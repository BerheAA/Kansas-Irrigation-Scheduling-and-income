
import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import date, timedelta
import altair as alt

# ---------------------------------------------------
# CONFIG & THEME
# ---------------------------------------------------
st.set_page_config(
    page_title="Kansas Irrigation & Yield Planner",
    layout="wide"
)

# Custom styling: smaller section titles, soft background colors, cards
st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f5f9ff 0%, #fdfaf5 50%, #f7fff9 100%);
    }
    [data-testid="stSidebar"] {
        background-color: #f4f6fb;
    }
    .section-title {
        font-size: 1.0rem;
        font-weight: 600;
        color: #1f4e79;
        margin-top: 0.4rem;
        margin-bottom: 0.2rem;
    }
    .subsection-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #2f5597;
        margin-top: 0.3rem;
        margin-bottom: 0.15rem;
    }
    .small-caption {
        font-size: 0.8rem;
        color: #555555;
    }
    .card {
        padding: 0.6rem 0.8rem;
        border-radius: 0.6rem;
        background-color: rgba(255, 255, 255, 0.9);
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        margin-bottom: 0.6rem;
    }
    .card-blue {
        border-left: 4px solid #1f4e79;
    }
    .card-green {
        border-left: 4px solid #2e7d32;
    }
    .card-orange {
        border-left: 4px solid #f57c00;
    }
    .card-purple {
        border-left: 4px solid #6a1b9a;
    }
    .card-pink {
        border-left: 4px solid #ad1457;
    }
    .tiny-text {
        font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Kansas Irrigation Scheduling, Yield & Income")

st.markdown(
    """
    Interactive dashboard for **irrigation scheduling, yield and income planning** in Kansas.
    Use it to compare crops, MAD levels, prices and farm areas for large-acreage operations.
    """
)

# ---------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------
def fetch_open_meteo_daily(lat, lon, start_date, end_date):
    # Fetch daily ET0 (FAO) and precipitation from Open-Meteo ERA5
    base_url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "et0_fao_evapotranspiration,precipitation_sum",
        "timezone": "America/Chicago",
    }
    try:
        resp = requests.get(base_url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        daily = data.get("daily", {})
        times = daily.get("time", [])
        et0_mm = daily.get("et0_fao_evapotranspiration", [])
        rain_mm = daily.get("precipitation_sum", [])

        if not (times and et0_mm and rain_mm):
            raise ValueError("Missing ET0 or precipitation in Open-Meteo response.")

        df = pd.DataFrame({
            "date": pd.to_datetime(times),
            "ET0_mm": et0_mm,
            "rain_mm": rain_mm
        })
        df["ET0_in"] = df["ET0_mm"] / 25.4
        df["rain_in"] = df["rain_mm"] / 25.4
        return df[["date", "ET0_in", "rain_in"]]
    except Exception as e:
        st.warning(
            f"Open-Meteo data retrieval failed ({e}). Falling back to synthetic weather."
        )
        return None


def generate_synthetic_weather(start_date, season_length):
    # Fallback synthetic weather pattern
    np.random.seed(42)
    dates = [start_date + timedelta(days=i) for i in range(season_length)]

    eto = np.random.normal(loc=0.22, scale=0.03, size=season_length)
    eto = np.clip(eto, 0.15, 0.3)

    rain = np.zeros(season_length)
    storm_days = np.random.choice(range(season_length), size=season_length // 6, replace=False)
    for d in storm_days:
        rain[d] = np.random.uniform(0.3, 1.2)

    return pd.DataFrame({"date": dates, "ET0_in": eto, "rain_in": rain})


def run_soil_water_balance(weather, awc_inch_per_ft, root_depth_ft, mad_fraction, app_eff):
    # Daily soil water balance & irrigation trigger
    weather = weather.copy()
    season_length = len(weather)

    kc_init, kc_mid, kc_end = 0.4, 1.15, 0.6
    d = np.arange(season_length)
    kc = np.piecewise(
        d,
        [d < season_length * 0.2,
         (d >= season_length * 0.2) & (d < season_length * 0.7),
         d >= season_length * 0.7],
        [kc_init, kc_mid, kc_end]
    )
    weather["Kc"] = kc
    weather["ETc_in"] = weather["ET0_in"] * weather["Kc"]

    TAW = awc_inch_per_ft * root_depth_ft
    RAW = mad_fraction * TAW

    soil_water = []
    depletion = []
    irrigation_net = []
    irrigation_gross = []

    sw = TAW
    for _, row in weather.iterrows():
        sw = sw + row["rain_in"] - row["ETc_in"]
        if sw > TAW:
            sw = TAW
        dep = TAW - sw
        irr_net = 0.0
        irr_gross = 0.0
        if dep > RAW:
            irr_net = dep
            irr_gross = irr_net / app_eff
            sw = TAW

        soil_water.append(sw)
        depletion.append(TAW - sw)
        irrigation_net.append(irr_net)
        irrigation_gross.append(irr_gross)

    weather["soil_water_in"] = soil_water
    weather["depletion_in"] = depletion
    weather["irr_net_in"] = irrigation_net
    weather["irr_gross_in"] = irrigation_gross

    totals = {
        "TAW": TAW,
        "RAW": RAW,
        "total_irr_gross": weather["irr_gross_in"].sum(),
        "total_irr_net": weather["irr_net_in"].sum(),
        "n_events": int((weather["irr_gross_in"] > 0).sum()),
        "ETc_season": weather["ETc_in"].sum(),
        "avg_dep": weather["depletion_in"].mean(),
    }

    return weather, totals


def compute_fao_yield_bu_ac(totals, ymax_bu_ac, ky):
    # FAO-type water-stress yield response
    TAW = totals["TAW"]
    ETc_season = totals["ETc_season"]
    avg_dep = totals["avg_dep"]

    if TAW > 0:
        stress_factor = 1.0 - (avg_dep / TAW)
    else:
        stress_factor = 1.0

    stress_factor = float(np.clip(stress_factor, 0.3, 1.0))
    ETa_season = ETc_season * stress_factor
    if ETc_season > 0:
        ETa_over_ETc = ETa_season / ETc_season
    else:
        ETa_over_ETc = 1.0

    yield_rel = 1.0 - ky * (1.0 - ETa_over_ETc)
    yield_rel = float(np.clip(yield_rel, 0.0, 1.1))
    yield_bu_ac = ymax_bu_ac * yield_rel

    metrics = {
        "ETc_season": ETc_season,
        "ETa_season": ETa_season,
        "ETa_over_ETc": ETa_over_ETc,
        "yield_rel": yield_rel,
        "stress_factor": stress_factor,
    }
    return yield_bu_ac, metrics


def t_ha_to_bu_ac(yield_t_ha, crop):
    # Convert t/ha to bu/ac (or bales/ac for cotton)
    crop_low = crop.lower()
    if "maize" in crop_low or "corn" in crop_low or "sorghum" in crop_low:
        factor = 15.93
    elif "wheat" in crop_low or "soybean" in crop_low:
        factor = 14.87
    elif "cotton" in crop_low:
        factor = 1.86   # bale/ac per t/ha lint
    else:
        factor = 15.0
    return yield_t_ha * factor


def lookup_model_yield_bu_ac(yield_df, crop, scenario_name):
    # Lookup model-derived yield from uploaded CSV
    if yield_df is None:
        return None, None, None

    sub = yield_df[
        (yield_df["crop"] == crop) &
        (yield_df["scenario_name"] == scenario_name)
    ]

    if sub.empty:
        return None, None, None

    row = sub.iloc[0]
    val = float(row["yield_value"])
    unit = str(row.get("yield_unit", "t_ha")).lower()

    if "bu" in unit:
        return val, None, unit

    if "kg" in unit:
        yield_t_ha = val / 1000.0
    else:
        yield_t_ha = val

    yield_bu_ac = t_ha_to_bu_ac(yield_t_ha, crop)
    return yield_bu_ac, yield_t_ha, unit


def compute_econ_from_yield_bu_ac(
    yield_bu_ac,
    price_per_bu,
    total_irr_gross_in,
    water_cost_per_in,
    fixed_cost_per_ac,
    farm_area_ac
):
    # Economics using yield (FAO or model-derived), in bu/ac
    revenue_acre = yield_bu_ac * price_per_bu
    irr_variable_cost_acre = total_irr_gross_in * water_cost_per_in
    total_cost_acre = irr_variable_cost_acre + fixed_cost_per_ac
    net_income_acre = revenue_acre - total_cost_acre
    net_income_farm = net_income_acre * farm_area_ac

    return {
        "revenue_acre": revenue_acre,
        "irr_variable_cost_acre": irr_variable_cost_acre,
        "total_cost_acre": total_cost_acre,
        "net_income_acre": net_income_acre,
        "net_income_farm": net_income_farm,
    }


def get_soil_properties_from_coords_soilweb(lat, lon):
    # Placeholder SoilWeb lookup → default deep silt loam
    default_soil = {
        "soil_name": "Deep silt loam (default, western KS)",
        "awc_inch_per_ft": 1.9,
        "root_depth_ft": 4.0
    }
    return default_soil


# ---------------------------------------------------
# LAYOUT: MAIN (LEFT) & SETTINGS (RIGHT)
# ---------------------------------------------------
main_col, settings_col = st.columns([2.4, 1.0])

# ---------------- RIGHT: LOCATION & SHARED SETTINGS -----------------
with settings_col:
    st.markdown('<div class="section-title">1. Kansas overview & field location</div>', unsafe_allow_html=True)
    with st.container():
        st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
        lat = st.number_input(
            "Latitude",
            min_value=36.0, max_value=41.0,
            value=39.18, step=0.01,
            help="e.g. western KS pivot ≈ 39.0 to 38.0"
        )
        lon = st.number_input(
            "Longitude",
            min_value=-103.0, max_value=-94.0,
            value=-101.0, step=0.01,
            help="Western KS example ≈ -101"
        )

        season_length = st.number_input(
            "Season length (days)",
            min_value=60, max_value=200,
            value=120, step=5
        )
        start_date = st.date_input(
            "Planting date",
            value=date(date.today().year, 5, 1)
        )
        end_date = start_date + timedelta(days=season_length - 1)
        st.caption(f"Simulated period: {start_date} → {end_date}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Shared settings</div>', unsafe_allow_html=True)

    st.markdown('<div class="subsection-title">Soil & root zone</div>', unsafe_allow_html=True)
    st.markdown('<div class="card card-green">', unsafe_allow_html=True)
    use_auto_soil = st.checkbox(
        "Auto-detect soil (with fallback)",
        value=True
    )

    if use_auto_soil:
        soil_info = get_soil_properties_from_coords_soilweb(lat, lon)

        awc_inch_per_ft = st.number_input(
            "AWC (inch/ft)",
            min_value=0.5, max_value=3.0,
            value=float(soil_info["awc_inch_per_ft"]), step=0.1
        )
        root_depth_ft = st.number_input(
            "Root depth (ft)",
            min_value=1.0, max_value=8.0,
            value=float(soil_info["root_depth_ft"]), step=0.5
        )
        st.caption(f"Soil: {soil_info['soil_name']}")
    else:
        awc_inch_per_ft = st.number_input(
            "AWC (inch/ft)",
            min_value=0.5, max_value=3.0,
            value=1.9, step=0.1
        )
        root_depth_ft = st.number_input(
            "Root depth (ft)",
            min_value=1.0, max_value=8.0,
            value=4.0, step=0.5
        )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="subsection-title">Irrigation system</div>', unsafe_allow_html=True)
    st.markdown('<div class="card card-orange">', unsafe_allow_html=True)
    system_type = st.selectbox(
        "System type",
        ["Center pivot", "Flood", "Drip"]
    )
    application_eff = st.slider(
        "Application efficiency (%)",
        min_value=50, max_value=95,
        value=80, step=5
    ) / 100.0
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="subsection-title">Yield source</div>', unsafe_allow_html=True)
    st.markdown('<div class="card card-purple">', unsafe_allow_html=True)
    yield_mode = st.selectbox(
        "Yield source for economics",
        [
            "FAO water-stress model only",
            "Use uploaded model yields when available (fallback to FAO)"
        ]
    )
    use_model_yield = yield_mode.startswith("Use uploaded")
    st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------
# SIDEBAR – SCENARIOS & MODEL YIELDS
# ---------------------------------------------------
st.sidebar.header("Scenarios & model yields")

st.sidebar.subheader("Model yields (optional CSV)")
yield_file = st.sidebar.file_uploader(
    "Yield CSV (crop, scenario_name, yield_value, yield_unit)",
    type=["csv"]
)
if yield_file is not None:
    yield_df = pd.read_csv(yield_file)
    st.sidebar.success("Yield table loaded.")
else:
    yield_df = None
    if use_model_yield:
        st.sidebar.warning("No yield CSV uploaded – FAO yields will be used for all scenarios.")

st.sidebar.subheader("Number of scenarios")
n_scenarios = st.sidebar.slider(
    "Scenarios to compare",
    min_value=1, max_value=4,
    value=2, step=1
)

st.sidebar.subheader("Scenario settings")

scenario_params = []

for i in range(n_scenarios):
    with st.sidebar.expander(f"Scenario {i+1}", expanded=(i == 0)):
        name = st.text_input(
            f"Scenario {i+1} name",
            value=f"Scenario {i+1}",
            key=f"name_{i}"
        )

        crop = st.selectbox(
            "Crop",
            ["Maize (corn)", "Sorghum", "Wheat", "Cotton"],
            key=f"crop_{i}"
        )

        if "Maize" in crop or "corn" in crop:
            default_ymax = 240.0
            default_price = 5.0
            ky_default = 1.15
        elif "Sorghum" in crop:
            default_ymax = 150.0
            default_price = 4.5
            ky_default = 0.8
        elif "Wheat" in crop:
            default_ymax = 100.0
            default_price = 6.5
            ky_default = 1.0
        elif "Cotton" in crop:
            default_ymax = 2.5
            default_price = 400.0
            ky_default = 1.1
        else:
            default_ymax = 100.0
            default_price = 5.0
            ky_default = 1.0

        farm_area = st.number_input(
            "Farm area (acres)",
            min_value=10.0, max_value=100000.0,
            value=160.0, step=10.0,
            key=f"area_{i}"
        )

        mad_fraction = st.slider(
            "MAD (fraction of TAW)",
            min_value=0.3, max_value=0.7,
            value=0.5, step=0.05,
            key=f"mad_{i}"
        )

        ymax = st.number_input(
            "Ymax (bu/ac or bales/ac)",
            min_value=10.0, max_value=400.0,
            value=default_ymax, step=5.0,
            key=f"ymax_{i}"
        )
        ky = st.number_input(
            "Ky (water–yield response)",
            min_value=0.1, max_value=2.0,
            value=ky_default, step=0.05,
            key=f"ky_{i}"
        )
        price = st.number_input(
            "Price ($/bu or $/bale)",
            min_value=0.0, max_value=1000.0,
            value=default_price, step=0.5,
            key=f"price_{i}"
        )
        water_cost = st.number_input(
            "Irrigation cost ($/acre-inch)",
            min_value=0.5, max_value=25.0,
            value=8.0, step=0.5,
            key=f"water_cost_{i}"
        )
        fixed_cost = st.number_input(
            "Fixed irrigation cost ($/acre)",
            min_value=0.0, max_value=200.0,
            value=40.0, step=5.0,
            key=f"fixed_cost_{i}"
        )

        scenario_params.append({
            "name": name,
            "crop": crop,
            "farm_area": farm_area,
            "mad_fraction": mad_fraction,
            "ymax": ymax,
            "ky": ky,
            "price": price,
            "water_cost": water_cost,
            "fixed_cost": fixed_cost,
        })

# ---------------------------------------------------
# MAIN CONTENT: WEATHER, RESULTS, DETAILS, TIME SERIES
# ---------------------------------------------------
with main_col:
    # 2. WEATHER DATA
    st.markdown('<div class="section-title">2. Weather data for selected location</div>', unsafe_allow_html=True)

    weather_df = fetch_open_meteo_daily(lat, lon, start_date, end_date)
    if weather_df is None:
        st.info("Using synthetic weather because Open-Meteo data was unavailable.")
        weather_df = generate_synthetic_weather(start_date, season_length)

    with st.expander("Show daily ET0 and rainfall (first 15 days)", expanded=False):
        st.dataframe(weather_df.head(15), height=200)

    # 3. SCENARIO RESULTS
    st.markdown('<div class="section-title">3. Scenario results: irrigation, yield, net income</div>', unsafe_allow_html=True)

    scenario_weather = {}
    scenario_meta = {}
    scenario_results = []

    for params in scenario_params:
        wb_weather, totals = run_soil_water_balance(
            weather_df,
            awc_inch_per_ft=awc_inch_per_ft,
            root_depth_ft=root_depth_ft,
            mad_fraction=params["mad_fraction"],
            app_eff=application_eff
        )
        scenario_weather[params["name"]] = wb_weather

        fao_yield_bu_ac, fao_metrics = compute_fao_yield_bu_ac(
            totals,
            ymax_bu_ac=params["ymax"],
            ky=params["ky"]
        )

        if use_model_yield:
            model_yield_bu_ac, model_yield_t_ha, model_unit = lookup_model_yield_bu_ac(
                yield_df,
                crop=params["crop"],
                scenario_name=params["name"]
            )
        else:
            model_yield_bu_ac, model_yield_t_ha, model_unit = (None, None, None)

        if use_model_yield and (model_yield_bu_ac is not None):
            yield_used_bu_ac = model_yield_bu_ac
            yield_source_used = "Model"
        else:
            yield_used_bu_ac = fao_yield_bu_ac
            yield_source_used = "FAO"

        econ = compute_econ_from_yield_bu_ac(
            yield_bu_ac=yield_used_bu_ac,
            price_per_bu=params["price"],
            total_irr_gross_in=totals["total_irr_gross"],
            water_cost_per_in=params["water_cost"],
            fixed_cost_per_ac=params["fixed_cost"],
            farm_area_ac=params["farm_area"]
        )

        scenario_meta[params["name"]] = {
            "params": params,
            "totals": totals,
            "fao_yield_bu_ac": fao_yield_bu_ac,
            "fao_metrics": fao_metrics,
            "model_yield_bu_ac": model_yield_bu_ac,
            "model_yield_t_ha": model_yield_t_ha,
            "model_yield_unit": model_unit,
            "yield_used_bu_ac": yield_used_bu_ac,
            "yield_source_used": yield_source_used,
            "econ": econ,
        }

        row = {
            "Scenario": params["name"],
            "Crop": params["crop"],
            "MAD": params["mad_fraction"],
            "Farm area (acres)": params["farm_area"],
            "Total gross irrigation (in/acre)": round(totals["total_irr_gross"], 1),
            "Irrigation events (#)": totals["n_events"],
            "ETa/ETc (FAO)": round(fao_metrics["ETa_over_ETc"], 2),
            "Yield_FAO (bu/ac)": round(fao_yield_bu_ac, 1),
            "Yield_model (bu/ac)": round(model_yield_bu_ac, 1) if model_yield_bu_ac is not None else None,
            "Yield_used (bu/ac)": round(yield_used_bu_ac, 1),
            "Net income ($/acre)": round(econ["net_income_acre"], 0),
            "Farm net income ($)": round(econ["net_income_farm"], 0),
        }
        scenario_results.append(row)

    summary_df = pd.DataFrame(scenario_results)

    with st.expander("Show scenario comparison table", expanded=True):
        st.dataframe(summary_df, height=240)

    # 4. DETAILED VIEW
    st.markdown('<div class="section-title">4. Detailed irrigation schedule & time series</div>', unsafe_allow_html=True)

    selected_name = st.selectbox(
        "Select a scenario for detailed view:",
        [p["name"] for p in scenario_params]
    )

    sel_weather = scenario_weather[selected_name]
    meta = scenario_meta[selected_name]
    totals = meta["totals"]
    fao_metrics = meta["fao_metrics"]
    econ = meta["econ"]

    irr_events = sel_weather[sel_weather["irr_gross_in"] > 0][
        ["date", "irr_net_in", "irr_gross_in"]
    ]

    col1, col2 = st.columns([2, 1])

    with col1:
        with st.expander(f"Irrigation events – {selected_name}", expanded=False):
            if irr_events.empty:
                st.info("No irrigation events were triggered under the current settings.")
            else:
                st.dataframe(irr_events, height=200)

    with col2:
        total_irr_gross = totals["total_irr_gross"]
        total_irr_net = totals["total_irr_net"]
        n_events = totals["n_events"]
        st.markdown('<div class="subsection-title">Seasonal irrigation summary</div>', unsafe_allow_html=True)
        st.markdown('<div class="card card-orange tiny-text">', unsafe_allow_html=True)
        st.metric("Number of irrigation events", int(n_events))
        st.metric("Total gross irrigation (inch/acre)", f"{total_irr_gross:.1f}")
        st.metric("Total net irrigation (inch/acre)", f"{total_irr_net:.1f}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="subsection-title">Yield & economics – selected scenario</div>', unsafe_allow_html=True)

    col3, col4, col5 = st.columns(3)

    with col3:
        st.markdown('<div class="card card-blue tiny-text">', unsafe_allow_html=True)
        st.markdown("**FAO water-stress metrics**")
        st.metric("Seasonal ETc (inch)", f"{fao_metrics['ETc_season']:.1f}")
        st.metric("Seasonal ETa (inch, approx.)", f"{fao_metrics['ETa_season']:.1f}")
        st.metric("ETa / ETc", f"{fao_metrics['ETa_over_ETc']:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col4:
        st.markdown('<div class="card card-green tiny-text">', unsafe_allow_html=True)
        st.markdown("**Yields (FAO vs model)**")
        st.metric("FAO yield (bu/ac)", f"{meta['fao_yield_bu_ac']:.1f}")
        if meta["model_yield_bu_ac"] is not None:
            st.metric(
                f"Model yield ({meta['model_yield_unit']})",
                f"{meta['model_yield_bu_ac']:.1f} bu/ac"
            )
        else:
            st.metric("Model yield", "N/A")
        st.metric(
            "Yield used for economics (bu/ac)",
            f"{meta['yield_used_bu_ac']:.1f} ({meta['yield_source_used']})"
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col5:
        st.markdown('<div class="card card-pink tiny-text">', unsafe_allow_html=True)
        st.markdown("**Economics (per acre & farm)**")
        st.metric("Revenue ($/acre)", f"{econ['revenue_acre']:.0f}")
        st.metric("Irrigation variable cost ($/acre)", f"{econ['irr_variable_cost_acre']:.0f}")
        st.metric("Total cost ($/acre)", f"{econ['total_cost_acre']:.0f}")
        st.metric("Net income ($/acre)", f"{econ['net_income_acre']:.0f}")
        st.metric("Farm net income ($)", f"{econ['net_income_farm']:,.0f}")
        st.markdown('</div>', unsafe_allow_html=True)

    # 5. TIME-SERIES – SQUEEZED / HIDDEN BY DEFAULT
    st.markdown('<div class="section-title">5. Time-series for selected scenario</div>', unsafe_allow_html=True)
    with st.expander("Show time-series plots (soil water, depletion, ETc, irrigation)", expanded=False):
        base = alt.Chart(sel_weather).encode(x="date:T")

        sw_chart = base.mark_line(y="soil_water_in:Q").properties(
            title="Root zone soil water (inch)"
        )

        dep_chart = base.mark_line(y="depletion_in:Q", strokeDash=[4, 4]).properties(
            title="Root zone depletion (inch)"
        )

        et_rain = alt.layer(
            base.mark_line(
                y="ETc_in:Q",
                tooltip=["date", "ETc_in", "rain_in", "irr_gross_in"]
            ),
            base.mark_bar(y="rain_in:Q").encode(opacity=alt.value(0.5))
        ).properties(title="Daily ETc (line) and rain (bars)")

        irr_chart = base.mark_bar(y="irr_gross_in:Q").properties(
            title="Gross irrigation applied (inch/acre)"
        )

        st.altair_chart(sw_chart, use_container_width=True)
        st.altair_chart(dep_chart, use_container_width=True)
        st.altair_chart(et_rain, use_container_width=True)
        st.altair_chart(irr_chart, use_container_width=True)

    st.markdown(
        """
        <div class="small-caption">
        <b>Tip:</b> Use the right panel to adjust location, soil, irrigation system and yield source.
        Use the sidebar for multi-scenario comparisons (crops, MAD, prices, farm areas).
        </div>
        """,
        unsafe_allow_html=True,
    )
