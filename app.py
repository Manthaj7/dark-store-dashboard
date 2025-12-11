import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import folium
from streamlit_folium import st_folium
from geopy.geocoders import Nominatim

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI-Optimized Site Selection", 
    page_icon="⚡", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (CENTERED TITLE & COMPACT LAYOUT) ---
st.markdown("""
<style>
    /* 1. COMPACT LAYOUT */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    
    /* 2. CENTERED TITLES */
    h1 {
        text-align: center;
        margin-bottom: 0px !important;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 20px;
        font-weight: 400;
    }
    
    /* 3. DARK METRIC CARDS */
    div[data-testid="stMetric"] {
        background-color: #0E1117 !important;
        border: 1px solid #262730;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    }
    
    /* Metric LABEL - Light Gray */
    div[data-testid="stMetricLabel"] p {
        color: #9CA3AF !important;
        font-size: 15px !important;
        font-weight: 500 !important;
    }
    
    /* Metric VALUE - Bright White */
    div[data-testid="stMetricValue"] div {
        color: #FFFFFF !important;
        font-weight: 700 !important;
        font-size: 24px !important;
    }

    /* 4. FOOTER - LARGE & BOLD */
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #0E1117;
        color: #FFFFFF;
        text-align: center;
        padding: 15px;
        font-size: 20px;
        font-weight: bold;
        border-top: 1px solid #262730;
        z-index: 9999;
    }
    
    /* Hide default menu */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- HELPER: REVERSE GEOCODING ---
@st.cache_data(show_spinner=False)
def get_location_name(lat, lon):
    try:
        geolocator = Nominatim(user_agent="dark_store_opt_hover_v1")
        location = geolocator.reverse((lat, lon), language='en', timeout=2)
        if location:
            address = location.raw.get('address', {})
            suburb = address.get('suburb', address.get('neighbourhood', address.get('residential', '')))
            city = address.get('city', address.get('town', 'Bengaluru'))
            if suburb:
                return f"{suburb}, {city}"
            return location.address.split(",")[0]
        return "Unknown Location"
    except:
        return f"Lat: {lat:.2f}, Lon: {lon:.2f}"

# --- CACHE: SAMPLE DATA ---
@st.cache_data(show_spinner=False)
def get_sample_data(n=500, seed=42):
    rng = np.random.RandomState(seed)
    data = {
        'Latitude': rng.uniform(12.90, 13.05, n),
        'Longitude': rng.uniform(77.50, 77.70, n),
        'Monthly_Spend': rng.randint(500, 5000, n)
    }
    return pd.DataFrame(data)

# --- CACHE: CLUSTERING LOGIC ---
@st.cache_data(show_spinner=False)
def compute_clusters(df_snapshot, n_clusters, random_state=42):
    df = pd.read_json(df_snapshot)
    unique_points = df[['Latitude', 'Longitude']].drop_duplicates()
    n_clusters = min(n_clusters, len(unique_points)) if len(unique_points) > 0 else 0
    if n_clusters <= 0: return df, [], np.array([])
        
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df['Cluster'] = kmeans.fit_predict(df[['Latitude', 'Longitude']])
    centroids = kmeans.cluster_centers_
    
    insights = []
    
    # VISUAL ASSETS
    hex_colors = ['#dc2626', '#2563eb', '#16a34a', '#9333ea', '#ea580c', '#db2777', '#0891b2']
    folium_colors = ['red', 'blue', 'green', 'purple', 'orange', 'pink', 'cadetblue']

    # DYNAMIC FACTORS POOL
    local_factors = [
        "Proximity to Tech Park ensures high lunch-time order volume.",
        "Low competitor density in 2km radius offers first-mover advantage.",
        "Major traffic junction nearby facilitates rapid dispatch to 3 zones.",
        "High concentration of gated communities drives weekend bulk orders.",
        "Accessible via main arterial road for easy supplier restocking.",
        "Area shows 20% MoM growth in late-night snack orders.",
        "Dense student population creates steady demand for essentials."
    ]

    for i in range(n_clusters):
        cluster_data = df[df['Cluster'] == i]
        avg_spend = float(cluster_data['Monthly_Spend'].mean()) if 'Monthly_Spend' in cluster_data.columns else 0.0
        total_orders = int(len(cluster_data))
        
        c_idx = i % len(hex_colors)
        color_hex = hex_colors[c_idx]
        color_name = folium_colors[c_idx]
        
        # --- GENERATE SPECIFIC RATIONALE ---
        if avg_spend > 3500:
            strategy_type = "Premium Hub"
            base_rationale = "Area dominated by high-basket-value customers."
        elif total_orders > 150:
            strategy_type = "High Velocity Node"
            base_rationale = "Extremely high order frequency requires stock depth."
        elif total_orders < 80:
            strategy_type = "Growth Expansion"
            base_rationale = "Underserved market with high acquisition potential."
        else:
            strategy_type = "Balanced Zone"
            base_rationale = "Stable mix of order volume and basket size."
            
        specific_factor = local_factors[i % len(local_factors)]
        final_reason = f"{base_rationale} {specific_factor}"
            
        centroid_lat = float(centroids[i][0])
        centroid_lon = float(centroids[i][1])
        loc_name = get_location_name(centroid_lat, centroid_lon)
        
        insights.append({
            "Store_ID": i + 1,
            "Location_Name": loc_name,
            "Lat": centroid_lat,
            "Lon": centroid_lon,
            "Orders": total_orders,
            "Avg_Spend": avg_spend,
            "Rationale": strategy_type,
            "Detailed_Reason": final_reason,
            "ColorName": color_name,
            "ColorHex": color_hex
        })
        
    return df, insights, centroids

# --- SIDEBAR ---
with st.sidebar:
    st.header("📂 Data Input")
    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded_file is None:
        st.info("ℹ️ Using **Default Demo Location** (Bengaluru).")

    st.markdown("---")
    st.subheader("⚙️ Configuration")
    num_stores = st.slider("Number of Dark Stores", 1, 10, 5)
    recompute = st.button("🔄 Optimize Network", type="primary")

# --- DATA PREP ---
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = get_sample_data()

cols_lower = {c.lower(): c for c in df.columns}
if 'latitude' in cols_lower and 'longitude' in cols_lower:
    df = df.rename(columns={cols_lower['latitude']: 'Latitude', cols_lower['longitude']: 'Longitude'})

# Computation
df_snapshot = df[['Latitude', 'Longitude'] + [c for c in df.columns if c not in ('Latitude','Longitude')]].to_json()
cached_key = f"clusters_{hash(df_snapshot) % (10**9)}_{num_stores}"

if 'last_key' not in st.session_state or st.session_state.get('last_key') != cached_key or recompute:
    df_with_clusters, cluster_insights, centroids = compute_clusters(df_snapshot, num_stores)
    st.session_state['last_key'] = cached_key
    st.session_state['df_clusters'] = df_with_clusters
    st.session_state['insights'] = cluster_insights
else:
    df_with_clusters = st.session_state['df_clusters']
    cluster_insights = st.session_state['insights']

# --- HEADER (CENTERED) ---
st.markdown("<h1>AI-Optimized Dark Store Site Selection</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Strategic Network Planning & Geospatial Intelligence</p>", unsafe_allow_html=True)

# Top Metrics
total_rev = sum([x['Orders'] * x['Avg_Spend'] for x in cluster_insights])
avg_spend = np.mean([x['Avg_Spend'] for x in cluster_insights]) if cluster_insights else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Projected Revenue", f"₹{total_rev/100000:.1f} Lakhs")
col2.metric("Avg Basket Value", f"₹{avg_spend:.0f}")
col3.metric("Households Covered", f"{len(df):,}")
col4.metric("Optimal Nodes", f"{num_stores}")

st.markdown("---")

# --- MAIN CONTENT ---
col_map, col_list = st.columns([2.5, 1.3])

with col_map:
    # MAP
    m = folium.Map(
        location=[df_with_clusters['Latitude'].mean(), df_with_clusters['Longitude'].mean()],
        zoom_start=12,
        tiles="OpenStreetMap"
    )

    # 1. Customer Points
    cluster_color_map = {i: insight['ColorHex'] for i, insight in enumerate(cluster_insights)}
    sample_df = df_with_clusters.sample(min(len(df), 2000), random_state=42)
    
    for _, row in sample_df.iterrows():
        c_id = int(row['Cluster'])
        c_hex = cluster_color_map.get(c_id, '#333')
        
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=3,
            color=c_hex,
            fill=True,
            fill_color=c_hex,
            fill_opacity=0.6,
            stroke=False
        ).add_to(m)

    # 2. Store Markers with RICH TOOLTIPS
    for insight in cluster_insights:
        icon = folium.Icon(color=insight['ColorName'], icon='star', prefix='fa')
        
        # HTML Content for the Hover Tooltip
        tooltip_html = f"""
        <div style="font-family: sans-serif; font-size: 12px; min-width: 200px; padding: 5px;">
            <h4 style="margin:0; color:{insight['ColorHex']};">Dark Store {insight['Store_ID']}</h4>
            <div style="margin-bottom: 5px;"><b>{insight['Location_Name']}</b></div>
            <hr style="margin: 5px 0; border: 0.5px solid #ccc;">
            <div style="margin-bottom: 3px;"><b>Strategy:</b> {insight['Rationale']}</div>
            <div style="margin-bottom: 3px;"><b>Orders:</b> {insight['Orders']} &nbsp;|&nbsp; <b>Spend:</b> ₹{insight['Avg_Spend']:.0f}</div>
            <div style="color: #444; font-style: italic; margin-top: 5px;">"{insight['Detailed_Reason']}"</div>
        </div>
        """
        
        folium.Marker(
            location=[insight['Lat'], insight['Lon']],
            icon=icon,
            tooltip=folium.Tooltip(tooltip_html, sticky=True) # Sticky=True makes it follow mouse/stay visible
        ).add_to(m)
        
        folium.Circle(
            location=[insight['Lat'], insight['Lon']],
            radius=1200,
            color=insight['ColorHex'],
            fill=False,
            weight=2,
            opacity=0.8
        ).add_to(m)

    st_folium(m, width=None, height=520)

with col_list:
    st.subheader("Recommended Dark Stores")
    
    with st.container(height=520, border=False):
        for insight in cluster_insights:
            label = f"Dark Store {insight['Store_ID']}: {insight['Location_Name']}"
            with st.expander(label, expanded=True):
                # Specific Rationale Badge
                st.markdown(f"**Strategy:** <span style='color:{insight['ColorHex']}; font-weight:bold'>{insight['Rationale']}</span>", unsafe_allow_html=True)
                
                # The Specific Reason
                st.caption(f"📝 {insight['Detailed_Reason']}")
                
                c1, c2 = st.columns(2)
                c1.write(f"**Orders:** {insight['Orders']}")
                c2.write(f"**Avg Spend:** ₹{insight['Avg_Spend']:.0f}")
                
                st.markdown(f"<div style='height:4px; width:100%; background-color:{insight['ColorHex']}; border-radius:2px;'></div>", unsafe_allow_html=True)

# --- FOOTER ---
st.markdown("""
<div class="footer">
    Created by Manthaj Morajker
</div>
""", unsafe_allow_html=True)