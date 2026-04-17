import pandas as pd
import rasterio
from rasterio.transform import rowcol
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("weather_crop_data.csv")

# Load TIF files
no2 = rasterio.open("./static/no2_mean_global.tif")
so2 = rasterio.open("./static/so2_mean_global.tif")
o3  = rasterio.open("./static/o3_mean_global.tif")

no2_data = no2.read(1)
so2_data = so2.read(1)
o3_data  = o3.read(1)

def extract(ds, data, lon, lat):
    row, col = rowcol(ds.transform, lon, lat)
    return float(data[row, col])

# Extract satellite values
df["NO2"] = df.apply(lambda r: extract(no2, no2_data, r["lon"], r["lat"]), axis=1)
df["SO2"] = df.apply(lambda r: extract(so2, so2_data, r["lon"], r["lat"]), axis=1)
df["O3"]  = df.apply(lambda r: extract(o3,  o3_data,  r["lon"], r["lat"]), axis=1)

# ML training
X = df[["NO2", "SO2", "O3", "temp", "humidity"]]
y = df["crop_damage"]

model = RandomForestClassifier(n_estimators=200)
model.fit(X, y)

# Save
joblib.dump(model, "./static/rf_model.pkl")

print("🎉 Model training complete! Saved to static/rf_model.pkl")
