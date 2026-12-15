import base64
import io
import folium
import leafmap.foliumap as leafmap
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import rioxarray
import streamlit as st

st.set_page_config(layout="wide", page_title="Yolo County Crop NDVI Explorer")

st.title("Seasonal 2024 Crop NDVI Explorer — Yolo County, CA")
st.markdown(
    "Explore how Sentinel-2 **Normalized Difference Vegetation Index (NDVI)** "
    "varies across **Rice, Tomatoes, and Almonds** from April to September 2024. "
    "Use the sidebar controls to filter by crop type and month. View the spatial "
    "distribution on the left, and the quantitative distribution on the right."
)

# --- Sidebar Controls ---
st.sidebar.header("Filter Controls")

crop_options = {"Rice": 1, "Tomatoes": 2, "Almonds": 3}
selected_crop = st.sidebar.selectbox("Select Crop Type", list(crop_options.keys()))
crop_val = crop_options[selected_crop]

month_map = {
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
}
selected_month_name = st.sidebar.select_slider(
    "Select Month (2024 Growing Season)",
    options=list(month_map.keys()),
    value="May",
)
selected_month = month_map[selected_month_name]


# --- Load, Mask & Render Raster to Transparent PNG Overlay ---
@st.cache_data
def prepare_crop_overlay(month, crop_id):
    cdl = rioxarray.open_rasterio("yolo_cdl_30m.tif", masked=True).squeeze()
    cdl = cdl.where(cdl > 0).rio.reproject("EPSG:4326")

    ndvi = rioxarray.open_rasterio(f"yolo_ndvi_30m_{month}.tif", masked=True).squeeze()
    ndvi_matched = ndvi.rio.reproject_match(cdl)
    masked_ndvi = ndvi_matched.where(cdl == crop_id)

    # Geographic bounds for Folium ImageOverlay: [[south, west], [north, east]]
    west, south, east, north = masked_ndvi.rio.bounds()
    bounds = [[south, west], [north, east]]

    # Convert 2D NDVI array to RGBA image with transparent NaNs
    arr = masked_ndvi.values
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0, clip=True)
    cmap = plt.get_cmap("RdYlGn")
    rgba = cmap(norm(np.nan_to_num(arr, nan=0.0)))
    rgba[np.isnan(arr), 3] = 0.0  # Make non-crop/nodata pixels 100% transparent

    # Encode RGBA array as base64 PNG data URL
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    img_url = f"data:image/png;base64,{img_b64}"

    # Extract valid 1D pixel array for statistics/histogram
    valid_vals = arr[~np.isnan(arr)]
    return img_url, bounds, valid_vals


img_data_url, raster_bounds, valid_pixels = prepare_crop_overlay(selected_month, crop_val)

# --- Layout: Map on Left, Stats & Histogram on Right ---
col1, col2 = st.columns([1.4, 1])

with col1:
    st.subheader(f"Spatial Distribution: {selected_crop} ({selected_month_name} 2024)")
    m = leafmap.Map(center=[38.68, -121.90], zoom=10)

    folium.raster_layers.ImageOverlay(
        image=img_data_url,
        bounds=raster_bounds,
        opacity=0.9,
        name=f"{selected_crop} NDVI ({selected_month_name} 2024)",
        interactive=True,
        zindex=1,
    ).add_to(m)

    m.add_colorbar(
        colors=["#a50026", "#f46d43", "#fee08b", "#a6d96a", "#006837"],
        vmin=0.0,
        vmax=1.0,
        caption="NDVI Value",
    )
    m.to_streamlit(height=520)

with col2:
    st.subheader(f"Pixel Distribution: {selected_crop} ({selected_month_name})")

    # Summary Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean NDVI", f"{np.mean(valid_pixels):.3f}")
    m2.metric("Median NDVI", f"{np.median(valid_pixels):.3f}")
    m3.metric("Std Dev", f"{np.std(valid_pixels):.3f}")

    # Histogram of Pixel Values
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(valid_pixels, bins=40, range=(0, 1), color="#2b5c8f", edgecolor="black", alpha=0.85)
    ax.axvline(
        np.mean(valid_pixels),
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {np.mean(valid_pixels):.2f}",
    )
    ax.set_title(f"{selected_crop} NDVI Distribution — {selected_month_name} 2024", fontweight="bold")
    ax.set_xlabel("NDVI Value")
    ax.set_ylabel("Pixel Count (30m pixels)")
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    st.pyplot(fig)


st.divider()
st.header("Explore the charts below for additional visualizations of NDVI distribution for Rice, Tomatoes, and Almonds.")

st.image(
    "ndvi_monthly_means_by_crop.png",
    caption="Monthly Mean NDVI across Rice, Tomatoes, and Almonds (April–September 2024).",
    use_container_width=True,
)

st.image(
    "ndvi_boxplots.png",
    caption="Distribution of 30m NDVI pixel values by crop type and month.",
    use_container_width=True,
)

