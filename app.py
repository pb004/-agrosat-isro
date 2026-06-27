import streamlit as st
import ee
import json
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import urllib.request

# Initialize GEE
try:
    ee.Initialize(project='your-gee-project-id')
    GEE_READY = True
except:
    GEE_READY = False

st.set_page_config(
    page_title="AgroSat India",
    page_icon="🛰️",
    layout="wide"
)

# ── HEADER ───────────────────────────────────────────────────
st.title("🛰️ AgroSat — Live Crop Monitoring India")
st.caption(
    "Real-time satellite advisory for any farm in India | "
    "ISRO Bharatiya Antariksh Hackathon 2026 — Challenge 6"
)

if not GEE_READY:
    st.error(
        "GEE not initialized. "
        "Run ee.Authenticate() first."
    )
    st.stop()

# ── SIDEBAR — FARMER INPUT ───────────────────────────────────
st.sidebar.title("🌾 Farm Details")
st.sidebar.markdown("Enter your farm information:")

# Location input
st.sidebar.subheader("📍 Location")
input_method = st.sidebar.radio(
    "How to enter location?",
    ["Enter Coordinates", "Enter District Name"]
)

if input_method == "Enter Coordinates":
    lat = st.sidebar.number_input(
        "Latitude",  min_value=8.0,
        max_value=37.0, value=17.25, format="%.4f"
    )
    lon = st.sidebar.number_input(
        "Longitude", min_value=68.0,
        max_value=97.0, value=80.35, format="%.4f"
    )
else:
    district_coords = {
        'Khammam, Telangana':    (17.25, 80.15),
        'Nalgonda, Telangana':   (17.05, 79.27),
        'Nizamabad, Telangana':  (18.67, 78.10),
        'Warangal, Telangana':   (18.00, 79.58),
        'Pune, Maharashtra':     (18.52, 73.86),
        'Nashik, Maharashtra':   (20.00, 73.79),
        'Ludhiana, Punjab':      (30.90, 75.85),
        'Amritsar, Punjab':      (31.63, 74.87),
        'Guntur, Andhra Pradesh':(16.30, 80.44),
        'Kurnool, Andhra Pradesh':(15.83, 78.04),
        'Coimbatore, Tamil Nadu':(11.00, 76.96),
        'Indore, Madhya Pradesh':(22.72, 75.86),
        'Jaipur, Rajasthan':     (26.91, 75.79),
        'Patna, Bihar':          (25.59, 85.14)
    }
    district = st.sidebar.selectbox(
        "Select District",
        list(district_coords.keys())
    )
    lat, lon = district_coords[district]

# Crop details
st.sidebar.subheader("🌱 Crop Details")
crop = st.sidebar.selectbox(
    "Crop Type",
    ['Paddy','Maize','Wheat','Cotton','Sugarcane',
     'Groundnut','Soybean','Sunflower']
)
sowing_date = st.sidebar.date_input(
    "Sowing Date",
    value=datetime.now() - timedelta(days=45),
    max_value=datetime.now()
)
area = st.sidebar.number_input(
    "Farm Area (hectares)",
    min_value=0.1, max_value=1000.0,
    value=1.0, step=0.5
)

st.sidebar.markdown("---")
analyze = st.sidebar.button(
    "🔍 Analyse My Farm",
    type="primary",
    use_container_width=True
)

# ── MAIN PANEL ────────────────────────────────────────────────
if not analyze:
    # Welcome screen
    st.markdown("""
    ### How it works
    1. **Enter your farm location** — coordinates or district
    2. **Enter crop details** — type and sowing date
    3. **Click Analyse** — system fetches live satellite data

    ### What you get
    - 🌿 **Live NDVI** from latest Sentinel-2 pass
    - 📡 **SAR backscatter** from Sentinel-1 (works through clouds)
    - 💧 **Moisture stress level** for your current growth stage
    - 🚿 **Irrigation advisory** — how much water, when
    - 📈 **NDVI trend** over the last 6 months
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Satellite Revisit", "5 days", "Sentinel-2")
    col2.metric("SAR Coverage", "6 days", "Sentinel-1")
    col3.metric("Coverage", "All India", "Any farm")

else:
    # Run analysis
    with st.spinner(
        f"Fetching live satellite data for "
        f"{lat:.3f}°N, {lon:.3f}°E..."
    ):
        # Fetch satellite data
        sat_data = get_latest_satellite_data(lat, lon)

        # Fetch ETo
        eto_data = get_live_eto(lat, lon)

        # Growth stage
        stage_info = get_growth_stage(
            crop.lower(),
            sowing_date.strftime('%Y-%m-%d')
        )

        # Stress
        ndvi = sat_data.get('NDVI', 0.4)
        stress = classify_stress(
            ndvi=ndvi,
            vci=None,
            sar_vh=sat_data.get('VH', -15),
            growth_stage=stage_info['stage']
        )

        # Advisory
        advisory = generate_irrigation_advisory(
            crop=crop.lower(),
            sowing_date=sowing_date.strftime('%Y-%m-%d'),
            eto_data=eto_data,
            ndvi=ndvi,
            lat=lat,
            lon=lon,
            area_hectares=area
        )

    # ── RESULTS ──────────────────────────────────────────────
    st.success(f"Analysis complete for {lat:.3f}°N, {lon:.3f}°E")
    st.markdown(f"**Data as of:** {datetime.now().strftime('%d %b %Y %H:%M')} IST")

    # Top metrics row
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("NDVI",
              f"{sat_data.get('NDVI','N/A')}",
              "Live Sentinel-2")
    c2.metric("EVI",
              f"{sat_data.get('EVI','N/A')}",
              "Vegetation vigour")
    c3.metric("SAR VH",
              f"{sat_data.get('VH','N/A')} dB",
              "Sentinel-1")
    c4.metric("ETo (daily)",
              f"{eto_data['ETo_daily']} mm",
              "NASA POWER")
    c5.metric("Growth Stage",
              stage_info['stage'],
              f"Day {stage_info['days_after_sow']}")

    st.divider()

    # Three column results
    col1, col2, col3 = st.columns(3)

    # ── STRESS STATUS ─────────────────────────────────────────
    with col1:
        st.subheader("💧 Moisture Stress")
        stress_color = stress['color']

        fig, ax = plt.subplots(figsize=(4,4))
        wedge_size = stress['vci']
        ax.pie(
            [wedge_size, 1-wedge_size],
            colors=[stress_color, '#eeeeee'],
            startangle=90,
            wedgeprops={'width':0.4}
        )
        ax.text(0, 0, stress['severity'],
                ha='center', va='center',
                fontsize=11, fontweight='bold')
        ax.text(0, -0.2, f"VCI: {stress['vci']}",
                ha='center', va='center',
                fontsize=9, color='grey')
        ax.set_title(
            f"Stage: {stress['is_critical_stage'] and '⚠ CRITICAL' or 'Normal'}",
            fontsize=10
        )
        st.pyplot(fig)
        plt.close()

        st.markdown(f"""
        **Severity:** {stress['severity']}
        **Urgency:** {stress['urgency']}
        **Growth Stage:** {stage_info['stage']}
        **Critical Stage:** {'⚠ Yes' if stress['is_critical_stage'] else '✓ No'}
        """)

    # ── IRRIGATION ADVISORY ───────────────────────────────────
    with col2:
        st.subheader("🚿 Irrigation Advisory")

        # Big action display
        st.markdown(
            f"""
            <div style='background:{advisory["color"]};
                        padding:20px;border-radius:10px;
                        text-align:center;color:white;
                        font-size:20px;font-weight:bold'>
                {advisory['action']}
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown("")

        st.metric(
            "Water needed (8 days)",
            f"{advisory['irrigation_mm']} mm"
        )
        st.metric(
            "Volume for your farm",
            f"{advisory['volume_liters']:,.0f} litres",
            f"{area} hectares"
        )
        st.metric(
            "Water deficit",
            f"{advisory['deficit_mm']} mm"
        )
        st.metric(
            "Next check in",
            f"{advisory['next_check_days']} days"
        )

        st.markdown("**Water Balance:**")
        st.markdown(
            f"ETc (demand) = {advisory['ETc_8day']} mm  \n"
            f"Rainfall = {advisory['rainfall_8day']} mm  \n"
            f"Deficit = {advisory['deficit_mm']} mm"
        )

    # ── DATA SOURCES ──────────────────────────────────────────
    with col3:
        st.subheader("📡 Data Sources")

        s2_status = (
            f"✅ {sat_data['s2_count']} images"
            if sat_data['has_optical']
            else "⚠️ Cloud covered — SAR used"
        )
        s1_status = (
            f"✅ {sat_data['s1_count']} images"
            if sat_data['has_sar']
            else "❌ No data"
        )

        st.markdown(f"""
        **Sentinel-2:** {s2_status}
        **Sentinel-1:** {s1_status}
        **NASA POWER:** ✅ {eto_data['source']}
        **CHIRPS Rain:** ✅ Live
        **Resolution:** 10m (optical), 10m (SAR)
        **Latency:** ~2-3 days
        """)

        st.markdown("**Crop Parameters:**")
        st.markdown(f"""
        Crop: {crop}
        Kc (current stage): {stage_info['Kc']}
        ETo daily: {eto_data['ETo_daily']} mm/day
        ETc = {stage_info['Kc']} × {eto_data['ETo_daily']}
            = {round(stage_info['Kc']*eto_data['ETo_daily'],2)} mm/day
        """)

        # Download report
        report = {
            'generated':    datetime.now().isoformat(),
            'location':     {'lat':lat,'lon':lon},
            'crop':         crop,
            'sowing_date':  str(sowing_date),
            'area_ha':      area,
            'satellite':    sat_data,
            'met':          eto_data,
            'stress':       stress,
            'advisory':     advisory,
            'stage':        stage_info
        }
        st.download_button(
            "📥 Download Report (JSON)",
            data=json.dumps(report, indent=2),
            file_name=f"agrosat_report_{lat}_{lon}.json",
            mime="application/json"
        )

    st.divider()

    # ── NDVI TIME-SERIES ──────────────────────────────────────
    st.subheader("📈 NDVI Trend — Last 6 Months")

    with st.spinner("Fetching NDVI history..."):
        point    = ee.Geometry.Point([lon, lat])
        buffer   = point.buffer(2000)
        end_dt   = datetime.now()
        start_dt = end_dt - timedelta(days=180)

        def mask_s2(img):
            qa   = img.select('QA60')
            mask = qa.bitwiseAnd(1<<10).eq(0)\
                     .And(qa.bitwiseAnd(1<<11).eq(0))
            ndvi = img.updateMask(mask).divide(10000)\
                      .normalizedDifference(['B8','B4'])\
                      .rename('NDVI')
            return ndvi.set(
                'system:time_start',
                img.get('system:time_start')
            )

        s2_ts = ee.ImageCollection(
            'COPERNICUS/S2_SR_HARMONIZED'
        ).filterBounds(buffer)\
         .filterDate(
             start_dt.strftime('%Y-%m-%d'),
             end_dt.strftime('%Y-%m-%d')
         ).filter(
             ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',40)
         ).map(mask_s2)

        # Sample NDVI at point for each image
        def sample_ndvi(img):
            val = img.reduceRegion(
                reducer  = ee.Reducer.mean(),
                geometry = buffer,
                scale    = 20
            )
            return ee.Feature(None, {
                'ndvi': val.get('NDVI'),
                'date': img.date().format('YYYY-MM-dd')
            })

        ts_data = s2_ts.map(sample_ndvi)\
                       .filter(
                           ee.Filter.notNull(['ndvi'])
                       ).getInfo()

    if ts_data and ts_data['features']:
        dates = [
            f['properties']['date']
            for f in ts_data['features']
        ]
        ndvis = [
            f['properties']['ndvi']
            for f in ts_data['features']
        ]

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(dates, ndvis,
                'o-', color='#1a9850',
                linewidth=2, markersize=5)
        ax.axhline(y=0.3, color='red',
                   linestyle='--', alpha=0.5,
                   label='Stress threshold')
        ax.fill_between(dates,
                        [0]*len(dates),
                        [0.3]*len(dates),
                        alpha=0.1, color='red')
        ax.set_ylabel('NDVI', fontsize=12)
        ax.set_title(
            f'NDVI Time-Series — {crop} at '
            f'{lat:.3f}°N, {lon:.3f}°E',
            fontsize=13
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    else:
        st.warning(
            "Not enough clear satellite images "
            "in last 6 months for this location. "
            "Possible high cloud cover."
        )

# ── FOOTER ────────────────────────────────────────────────────
st.divider()
st.caption(
    "🛰️ Data: Sentinel-2 + Sentinel-1 (ESA/Copernicus) | "
    "☁️ Met: NASA POWER | 🌧️ Rain: CHIRPS | "
    "📍 Coverage: All India | "
    "ISRO Bharatiya Antariksh Hackathon 2026 — Challenge 6"
)
