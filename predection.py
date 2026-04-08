import numpy as np
import pandas as pd
import folium
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta

# ------------------------------------------------
# SIMULATED SENSOR DATASET (Environmental Factors)
# ------------------------------------------------

data = {
    "location":["T Nagar","Adyar","Velachery","Tambaram","Anna Nagar","Guindy"],

    "lat":[13.0418,13.0067,12.9750,12.9249,13.0850,13.0100],
    "lon":[80.2341,80.2575,80.2200,80.1275,80.2101,80.2209],

    "traffic_index":[9,4,6,7,5,8],
    "industrial_activity":[3,1,2,6,2,5],
    "temperature":[34,32,33,35,33,34],
    "humidity":[70,65,68,72,66,69],
    "wind_speed":[3.2,4.1,3.5,2.8,3.7,3.0],

    "day1":[120,80,90,140,100,110],
    "day2":[130,85,95,150,110,120],
    "day3":[140,90,100,160,115,130],
    "day4":[155,95,110,170,120,140],
    "day5":[170,100,120,185,130,150]
}

df = pd.DataFrame(data)

print("\n================ POLLUTION DATASET ================\n")
print(df)

# ------------------------------------------------
# STATISTICAL SUMMARY
# ------------------------------------------------

print("\n================ STATISTICAL SUMMARY ================\n")

summary = df.describe()

print(summary)

# ------------------------------------------------
# CORRELATION ANALYSIS
# ------------------------------------------------

print("\n================ CORRELATION MATRIX ================\n")

correlation = df[[
    "traffic_index",
    "industrial_activity",
    "temperature",
    "humidity",
    "wind_speed",
    "day5"
]].corr()

print(correlation)

print("\nStrong correlations with AQI:\n")

for col in correlation.columns:
    if col != "day5":
        value = correlation[col]["day5"]
        print(f"{col} → correlation with AQI = {round(value,2)}")

# ------------------------------------------------
# POLYNOMIAL REGRESSION (TIME SERIES)
# ------------------------------------------------

days = np.array([1,2,3,4,5]).reshape(-1,1)
poly = PolynomialFeatures(degree=2)

predictions = []
times = []
reasons = []
trend = []

for index,row in df.iterrows():

    pollution = np.array([
        row["day1"],
        row["day2"],
        row["day3"],
        row["day4"],
        row["day5"]
    ])

    X_poly = poly.fit_transform(days)

    model = LinearRegression()
    model.fit(X_poly,pollution)

    future_day = np.array([[6]])
    future_poly = poly.transform(future_day)

    predicted = model.predict(future_poly)[0]

    predictions.append(predicted)

    # --------------------------
    # TREND ANALYSIS
    # --------------------------

    slope = pollution[-1] - pollution[0]

    if slope > 30:
        trend.append("Rapid Increase")
    elif slope > 10:
        trend.append("Moderate Increase")
    else:
        trend.append("Stable")

    # --------------------------
    # TIME PREDICTION
    # --------------------------

    hours = int(predicted % 24)
    hotspot_time = datetime.now() + timedelta(hours=hours)

    times.append(hotspot_time.strftime("%Y-%m-%d %H:%M"))

    # --------------------------
    # REASON DETECTION
    # --------------------------

    factors = {
        "Traffic Congestion":row["traffic_index"],
        "Industrial Emissions":row["industrial_activity"],
        "High Temperature":row["temperature"]/5,
        "Humidity Inversion":row["humidity"]/10,
        "Low Wind Circulation":5-row["wind_speed"]
    }

    reason = max(factors, key=factors.get)

    reasons.append(reason)

df["predicted_AQI"] = predictions
df["trend"] = trend
df["hotspot_time"] = times
df["reason"] = reasons

# ------------------------------------------------
# HOTSPOT SCORING
# ------------------------------------------------

df["hotspot_score"] = (
    df["predicted_AQI"]
    + df["traffic_index"]*3
    + df["industrial_activity"]*5
    - df["wind_speed"]*4
)

THRESHOLD = 180

df["hotspot"] = df["hotspot_score"] > THRESHOLD

print("\n================ FUTURE HOTSPOT PREDICTIONS ================\n")

print(df[[
    "location",
    "predicted_AQI",
    "hotspot_score",
    "trend",
    "hotspot_time",
    "reason",
    "hotspot"
]])

# ------------------------------------------------
# INTERPRETATION
# ------------------------------------------------

print("\n================ INTERPRETATION ================\n")

for i,row in df.iterrows():

    print(f"Location: {row['location']}")
    print(f"Predicted AQI: {round(row['predicted_AQI'],2)}")

    print(f"Trend: {row['trend']}")
    print(f"Predicted Hotspot Time: {row['hotspot_time']}")
    print(f"Primary Cause: {row['reason']}")

    if row["hotspot"]:
        print("Status: HIGH RISK POLLUTION HOTSPOT")
    else:
        print("Status: Normal Pollution Levels")

    print("------------------------------------------------")

# ------------------------------------------------
# MAP VISUALIZATION
# ------------------------------------------------

m = folium.Map(location=[13.0827,80.2707],zoom_start=11)

for i,row in df.iterrows():

    color = "red" if row["hotspot"] else "green"

    popup = f"""
    Location: {row['location']}
    AQI Prediction: {round(row['predicted_AQI'],2)}
    Hotspot Score: {round(row['hotspot_score'],2)}
    Trend: {row['trend']}
    Time: {row['hotspot_time']}
    Cause: {row['reason']}
    """

    folium.Marker(
        location=[row["lat"],row["lon"]],
        popup=popup,
        icon=folium.Icon(color=color)
    ).add_to(m)

m.save("advanced_pollution_hotspot_analysis.html")

print("\nMap saved as advanced_pollution_hotspot_analysis.html")