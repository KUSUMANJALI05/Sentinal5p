import pandas as pd
import numpy as np

rows = 500   # Number of samples

# Random latitude/longitude across India
lat = np.random.uniform(8.0, 35.0, rows)
lon = np.random.uniform(68.0, 95.0, rows)

# Realistic weather parameters (India)
temp = np.random.uniform(20, 45, rows)          # °C
humidity = np.random.uniform(20, 95, rows)      # %
rainfall = np.random.uniform(0, 200, rows)      # mm
windspeed = np.random.uniform(0, 40, rows)      # kmph

# Synthetic crop damage risk logic
crop_damage = (
    (temp > 38) |            # too hot
    (humidity < 30) |        # too dry
    (rainfall > 150) |       # heavy rain
    (windspeed > 30)         # high wind
).astype(int)

df = pd.DataFrame({
    "lat": lat,
    "lon": lon,
    "temp": temp,
    "humidity": humidity,
    "rainfall": rainfall,
    "windspeed": windspeed,
    "crop_damage": crop_damage
})

df.to_csv("weather_crop_data.csv", index=False)

print("weather_crop_data.csv generated successfully!")
