from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import rasterio
from rasterio.transform import rowcol
from scipy.ndimage import map_coordinates
import joblib
import numpy as np
from flask import send_file

app = Flask(__name__)
CORS(app)

# -----------------------------
#  Load TIF datasets
# -----------------------------
NO2_PATH = "./static/no2_mean_global.tif"
SO2_PATH = "./static/so2_mean_global.tif"
O3_PATH  = "./static/o3_mean_global.tif"

no2_ds = rasterio.open(NO2_PATH)
so2_ds = rasterio.open(SO2_PATH)
o3_ds  = rasterio.open(O3_PATH)

no2_data = no2_ds.read(1)
so2_data = so2_ds.read(1)
o3_data  = o3_ds.read(1)

# -----------------------------
#  Load ML model (optional)
# -----------------------------
try:
    model = joblib.load("./static/rf_model.pkl")
except Exception:
    model = None


def extract_val(ds, data, lon, lat):
    row, col = rowcol(ds.transform, lon, lat)
    return float(data[row, col])


# -----------------------------
#  Helper: Pollution Index
# -----------------------------
def pollution_index(no2, so2, o3):
    # Rescale realistic S5P values
    no2_n = min(max(no2 / 0.005, 0.0), 1.0)
    so2_n = min(max(so2 / 0.005, 0.0), 1.0)
    o3_n  = min(max(o3  / 0.02, 0.0), 1.0)

    index = 0.5 * no2_n + 0.2 * so2_n + 0.3 * o3_n
    return round(index, 3)


# -----------------------------
#  Crop Profiles
# -----------------------------
CROP_PROFILES = {
    "rice":     {"temp_min":20, "temp_max":35, "hum_min":60, "hum_max":95, "pollution_tolerance": 0.4},
    "wheat":    {"temp_min":10, "temp_max":30, "hum_min":40, "hum_max":75, "pollution_tolerance": 0.6},
    "maize":    {"temp_min":18, "temp_max":36, "hum_min":50, "hum_max":85, "pollution_tolerance": 0.6},
    "soybean":  {"temp_min":15, "temp_max":34, "hum_min":45, "hum_max":80, "pollution_tolerance": 0.5},
    "millet":   {"temp_min":25, "temp_max":42, "hum_min":20, "hum_max":60, "pollution_tolerance": 0.8},
    "cotton":   {"temp_min":20, "temp_max":38, "hum_min":30, "hum_max":80, "pollution_tolerance": 0.7},
    "pulses":   {"temp_min":18, "temp_max":35, "hum_min":30, "hum_max":80, "pollution_tolerance": 0.7}
}


# -----------------------------
#  Crop Suitability Scoring
# -----------------------------
def score_crop_for_conditions(crop_profile, temp, humidity, poll_idx):

    tmin, tmax = crop_profile["temp_min"], crop_profile["temp_max"]
    if tmin <= temp <= tmax:
        t_score = 1.0
    else:
        dist = min(abs(temp - (tmin if temp < tmin else tmax)), 10)
        t_score = max(0.0, 1.0 - dist / 10.0)

    hmin, hmax = crop_profile["hum_min"], crop_profile["hum_max"]
    if hmin <= humidity <= hmax:
        h_score = 1.0
    else:
        dist = min(abs(humidity - (hmin if humidity < hmin else hmax)), 40)
        h_score = max(0.0, 1.0 - dist / 40.0)

    tolerance = crop_profile.get("pollution_tolerance", 0.5)
    pollution_penalty = poll_idx * (1.0 - tolerance)

    base = 0.5 * (t_score + h_score)
    final = base * (1.0 - pollution_penalty)

    return max(0.0, min(final, 1.0))


def recommend_crops(temp, humidity, no2, so2, o3, top_n=3):
    poll_idx = pollution_index(no2, so2, o3)
    results = []

    for crop, profile in CROP_PROFILES.items():
        s = score_crop_for_conditions(profile, temp, humidity, poll_idx)
        results.append({"crop": crop, "score": round(float(s), 3)})

    results = sorted(results, key=lambda x: x["score"], reverse=True)
    return results[:top_n], poll_idx


# -----------------------------
#  API Route
# -----------------------------
@app.route('/api/pollution', methods=['GET'])
def get_pollution():
    try:
        lat = float(request.args.get("lat"))
        lon = float(request.args.get("lon"))

        no2 = extract_val(no2_ds, no2_data, lon, lat)
        so2 = extract_val(so2_ds, so2_data, lon, lat)
        o3  = extract_val(o3_ds, o3_data, lon, lat)

        temp = float(request.args.get("temp", 30.0))
        humidity = float(request.args.get("humidity", 60.0))

        risk_val = None
        if model is not None:
            try:
                feat = np.array([[no2, so2, o3, temp, humidity]])
                pred = model.predict_proba(feat)
                if pred.shape[1] >= 2:
                    risk_val = float(pred[0,1]*100)
                else:
                    risk_val = int(model.predict(feat)[0])
            except:
                risk_val = None

        recommended, poll_idx = recommend_crops(temp, humidity, no2, so2, o3)

        response = {
            "latitude": lat,
            "longitude": lon,
            "no2_value": no2,
            "so2_value": so2,
            "o3_value": o3,
            "temperature": temp,
            "humidity": humidity,
            "pollution_index": poll_idx,
            "recommended_crops": recommended
        }

        if risk_val is not None:
            response["risk"] = risk_val

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -----------------------------
#  HTML Page Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/location")
def location_page():
    return render_template("location.html")


@app.route("/pollution")
def pollution_page():
    return render_template("pollution.html")

@app.route("/precautions")
def precautions_page():
    return render_template("precautions.html")

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

@app.route("/download_report")
def download_report():
    lat = float(request.args.get("lat"))
    lon = float(request.args.get("lon"))

    # Get pollution data
    pollution = get_pollution().get_json()

    # Create PDF
    file_path = "report.pdf"
    c = canvas.Canvas(file_path, pagesize=letter)
    width, height = letter

    y = height - 50
    c.setFont("Helvetica-Bold", 20)
    c.drawString(50, y, "AgriGuard - Smart Report")
    y -= 40

    c.setFont("Helvetica", 12)
    c.drawString(50, y, f"Location: {lat}, {lon}")
    y -= 20

    c.drawString(50, y, f"NO₂: {pollution['no2_value']}")
    y -= 20
    c.drawString(50, y, f"SO₂: {pollution['so2_value']}")
    y -= 20
    c.drawString(50, y, f"O₃: {pollution['o3_value']}")
    y -= 20

    c.drawString(50, y, f"Pollution Index: {pollution['pollution_index']}")
    y -= 40

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Top Recommended Crops:")
    y -= 20

    c.setFont("Helvetica", 12)
    for crop in pollution["recommended_crops"]:
        c.drawString(60, y, f"- {crop['crop']} ({crop['score'] * 100:.1f}% suitability)")
        y -= 20

    y -= 20
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "General Precautions:")
    y -= 20

    precautions = [
        "Maintain routine irrigation schedules.",
        "Monitor crop health weekly.",
        "Avoid unnecessary pesticide usage.",
        "Keep soil moist to reduce dust.",
        "Follow recommended crop guidelines."
    ]

    c.setFont("Helvetica", 12)
    for p in precautions:
        c.drawString(60, y, "- " + p)
        y -= 20

    # Save PDF
    c.save()

    return send_file(file_path, as_attachment=True)

# -----------------------------
#  Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
