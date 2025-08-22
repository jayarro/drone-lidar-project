
import pandas as pd
import geopandas as gpd
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import contextily as cx


# DTED data sourced from: https://earthexplorer.usgs.gov/

def get_elevation_and_map(
    df: pd.DataFrame,
    lat_col: str,
    long_col: str,
    timestamp_col: str,
    dted_path: str,
    ):
    """
    Returns (elevation_df, fig) where fig is a static Matplotlib map
    with Esri World Imagery (satellite) as the basemap.
    Returns a dataframe containing DTED elevation matched to specific lat/long points 
    and datetime values from GPS data. 
    """

    # validate inputs
    for col in (lat_col, long_col, timestamp_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    # build GeoDataFrame in WGS84
    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[long_col], df[lat_col]),
        crs="EPSG:4326",
    )

    # calculate elevation data from raw DTED file
    try:
        if dted_path and str(dted_path).lower() != "none":
            with rasterio.open(dted_path) as src:
                coords = [(pt.x, pt.y) for pt in gdf.geometry]
                elevation = [v[0] for v in src.sample(coords)]
        else:
            raise RuntimeError("No DTED path provided.")
    except Exception:
        elevation = np.zeros(len(gdf))

    elevation_df = pd.DataFrame({
        "timestamp": df[timestamp_col].values,
        "elevation": elevation,
        "latitude": df[lat_col].values,
        "longitude": df[long_col].values,
    })

    # define static map (interactive map triggers trust issues in VS Code)
    gdf_3857 = gdf.to_crs(epsg=3857)

    # compute plot bounds and padding
    xmin, ymin, xmax, ymax = gdf_3857.total_bounds
    pad_x = max((xmax - xmin) * 5, 1)  
    pad_y = max((ymax - ymin) * 5, 1)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=130)

    # setting map limits 
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)

    # add satellite imagery
    cx.add_basemap(ax, source=cx.providers.Esri.WorldImagery, crs=gdf_3857.crs, attribution=False)

    # draw flight path and points
    if not gdf_3857.empty:
        xy = np.array([(p.x, p.y) for p in gdf_3857.geometry])
        ax.plot(xy[:, 0], xy[:, 1], color="red", linewidth=2, alpha=0.9)
        gdf_3857.plot(ax=ax, markersize=18, edgecolor="yellow", linewidth=0.8, color="red", alpha=0.85)

    ax.set_axis_off()
    fig.tight_layout()

    return elevation_df, fig