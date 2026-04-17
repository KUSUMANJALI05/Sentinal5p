// Simulate pollutant data loading
document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("no2").textContent = "Moderate (25 µg/m³)";
  document.getElementById("so2").textContent = "Low (6 µg/m³)";
  document.getElementById("o3").textContent = "High (45 µg/m³)";
});

function scrollToData() {
  document.getElementById("data").scrollIntoView({ behavior: "smooth" });
}
