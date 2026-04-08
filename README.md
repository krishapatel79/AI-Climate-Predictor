# 🌍 AI Climate Predictor 

A Streamlit web application that combines live weather data with a machine learning model to predict temperatures and provide climate insights for Indian cities.

---

## 📸 Features

- 🌡️ **Live Weather Dashboard** — Real-time temperature, humidity, wind, pressure, visibility, sunrise/sunset via OpenWeatherMap
- 🔮 **AI Temperature Prediction** — GradientBoosting model (R² = 0.94, ±1.6°C error) predicts temperature from current conditions
- 🌫️ **AQI Health Gauge** — Visual arc gauge with pollutant breakdown and health recommendations
- 📅 **5-Day Forecast** — Aggregated daily forecast chart from OpenWeatherMap's 3-hour data
- 📈 **12-Month AI Forecast** — Annual temperature trend predicted by the ML model
- ⚠️ **Risk Assessment** — Flood risk, heat alert, and air quality warnings in real time
- 🖼️ **Animated Weather Backgrounds** — Dynamic HD background images that match current conditions

---

## 🗂️ Project Structure

```
├── app.py                # Streamlit application (main entry point)
├── model.pkl             # Trained GradientBoostingRegressor model
├── climate_data.csv      # 10 years of Indian climate data (2015–2024)
├── model.ipynb           # Model training notebook
└── README.md
```

---

## 📊 Dataset

`climate_data.csv` contains **monthly climate records** for Indian cities spanning 10 years (2015–2024).

| Column        | Description                     | Unit   |
|---------------|---------------------------------|--------|
| `date`        | Monthly timestamp               | —      |
| `temperature` | Average monthly temperature     | °C     |
| `rainfall`    | Monthly rainfall                | mm     |
| `humidity`    | Average relative humidity       | %      |
| `AQI`         | Air Quality Index value         | μg/m³  |
| `year`        | Year extracted from date        | —      |
| `month`       | Month extracted from date       | 1–12   |

---

## 🤖 ML Model

The model is trained in `model.ipynb` and saved as `model.pkl`.

| Property        | Value                        |
|-----------------|------------------------------|
| Algorithm       | `GradientBoostingRegressor`  |
| Features        | `humidity`, `rainfall`, `AQI`, `year`, `month` |
| Target          | `temperature`                |
| Train/Test Split| 80% / 20%                    |
| R² Score        | **0.94**                     |
| MAE             | ~1.6°C                       |
| Cross-Validation| 5-fold CV                    |
| Benchmark model | `RandomForestRegressor`      |

---

## ⚙️ Installation

### Prerequisites

- Python 3.8+
- An [OpenWeatherMap API key](https://openweathermap.org/api) (free tier works)

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-username/ai-climate-predictor.git
cd ai-climate-predictor

# 2. Install dependencies
pip install streamlit scikit-learn pandas numpy matplotlib seaborn joblib requests

# 3. Add your API key
# Open app.py and replace the placeholder on line 35:
API_KEY = "your_openweathermap_api_key_here"

# 4. Run the app
streamlit run app.py
```

---

## 🚀 Usage

1. Open the app in your browser (default: `http://localhost:8501`)
2. Enter an Indian city name in the sidebar (e.g., `Mumbai`, `Delhi`, `Bangalore`)
3. Toggle optional panels — AQI gauge, 5-day forecast, 12-month forecast
4. Click **"Get Climate Data & Predict"**

The app fetches live data, runs the AI model, and displays all metrics, charts, and risk assessments.

---

## 🔑 API Keys

This app uses the [OpenWeatherMap API](https://openweathermap.org/api). You'll need:

| Endpoint               | Used For                          |
|------------------------|-----------------------------------|
| `/data/2.5/weather`    | Current weather conditions        |
| `/data/2.5/air_pollution` | AQI and pollutant data         |
| `/data/2.5/forecast`   | 5-day / 3-hour forecast           |

Get a free API key at [openweathermap.org](https://openweathermap.org/appid). The free tier supports all three endpoints used here.

> ⚠️ **Never commit your API key to version control.** Use environment variables or `st.secrets` for production deployments.

---

## 🧪 Retraining the Model

To retrain on new data:

```bash
jupyter notebook model.ipynb
```

The notebook covers data loading and EDA, feature engineering, training GradientBoosting and RandomForest models, evaluation (R², MAE, RMSE, cross-validation), feature importance analysis, 12-month forecasting, and saving the model via `joblib`.

After running all cells, the updated `model.pkl` is automatically saved and picked up by `app.py`.

---

## 🛠️ Tech Stack

| Layer          | Library / Service                          |
|----------------|--------------------------------------------|
| Frontend       | Streamlit                                  |
| ML Model       | Scikit-learn (GradientBoostingRegressor)   |
| Data           | Pandas, NumPy                              |
| Visualization  | Matplotlib, Seaborn                        |
| Weather API    | OpenWeatherMap                             |
| Model Persistence | Joblib                                  |

---
