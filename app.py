import leafmap.foliumap as leafmap
import matplotlib.pyplot as plt
import numpy as np
import rioxarray
import streamlit as st

st.set_page_config(layout="wide", page_title="Yolo County Crop NDVI Explorer")

st.title("Seasonal 2024 Crop NDVI Explorer — Yolo County, CA")
st.markdown(
    "Explore how Sentinel-2 **Normalized Difference Vegetation Index (NDVI)** "
    "varies across **Rice, Tomatoes, and Almonds** from April to September 2024. "
    "Use the sidebar controls to filter by crop type and month."
    "View the spatial distribution on the left, and the quantitative distribution on the right."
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

# --- Load & Cache Rasters ---
@st.cache_data
def load_and_mask_raster(month, crop_id):
  cdl = rioxarray.open_rasterio("yolo_cdl_30m.tif", masked=True).squeeze()
  cdl = cdl.where(cdl > 0).rio.reproject("EPSG:4326")

  ndvi = rioxarray.open_rasterio(
      f"yolo_ndvi_30m_{month}.tif", masked=True
  ).squeeze()
  ndvi_matched = ndvi.rio.reproject_match(cdl)
  masked_ndvi = ndvi_matched.where(cdl == crop_id)

  # Unique filename per crop + month prevents tile caching bugs
  temp_tif = f"temp_ndvi_{crop_id}_{month}.tif"
  masked_ndvi.rio.to_raster(temp_tif)

  vals = masked_ndvi.values.flatten()
  valid_vals = vals[~np.isnan(vals)]
  return temp_tif, valid_vals


temp_tif_path, valid_pixels = load_and_mask_raster(selected_month, crop_val)

# --- Layout: Map on Left, Stats & Histogram on Right ---
col1, col2 = st.columns([1.4, 1])

with col1:
    st.subheader(f"Spatial Distribution: {selected_crop} ({selected_month_name} 2024)")
    m = leafmap.Map(center=[38.68, -121.90], zoom=10)
    m.add_raster(
        temp_tif_path,
        colormap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        layer_name=f"{selected_crop} NDVI ({selected_month_name} 2024)",
    )
    m.add_colorbar(
        colors=["#a50026", "#f46d43", "#fee08b", "#a6d96a", "#006837"],
        vmin=0.0,
        vmax=1.0,
        caption="NDVI Value",
    )
    m.to_streamlit(height=520)

with col2:
    st.subheader(f"Pixel Distribution: {selected_crop} ({selected_month_name} 2024)")

    # Summary Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean NDVI", f"{np.mean(valid_pixels):.3f}")
    m2.metric("Median NDVI", f"{np.median(valid_pixels):.3f}")
    m3.metric("Std Dev", f"{np.std(valid_pixels):.3f}")

    # Histogram of Pixel Values
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(valid_pixels, bins=40, range=(0, 1), color="#2b5c8f", edgecolor="black", alpha=0.85)
    ax.axvline(np.mean(valid_pixels), color="red", linestyle="--", linewidth=1.5, label=f"Mean: {np.mean(valid_pixels):.2f}")
    ax.set_title(f"{selected_crop} NDVI Distribution — {selected_month_name} 2024", fontweight="bold")
    ax.set_xlabel("NDVI Value")
    ax.set_ylabel("Pixel Count (30m pixels)")
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    st.pyplot(fig)