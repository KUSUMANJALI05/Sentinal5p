import pandas as pd
import rasterio
from rasterio.transform import rowcol

df = pd.read_csv("weather_crop_data.csv")  # your custom dataset

def extract(ds, lon, lat):
    row, col = rowcol(ds.transform, lon, lat)
    return float(ds.read(1)[row, col])

no2_ds = rasterio.open("static/no2_mean_global.tif")
so2_ds = rasterio.open("static/so2_mean_global.tif")
o3_ds  = rasterio.open("static/o3_mean_global.tif")

df["NO2"] = df.apply(lambda r: extract(no2_ds, r.lon, r.lat), axis=1)
df["SO2"] = df.apply(lambda r: extract(so2_ds, r.lon, r.lat), axis=1)
df["O3"]  = df.apply(lambda r: extract(o3_ds, r.lon, r.lat), axis=1)

df.to_csv("training_data.csv", index=False)
