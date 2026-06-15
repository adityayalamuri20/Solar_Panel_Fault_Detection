# ☀️ SolarSense
### Real-Time Photovoltaic Fault Detection with an LLM Diagnostic Agent

SolarSense is a real-time solar panel fault detection system that combines hardware sensors, multiple ML algorithms, and a locally-running LLM to detect and explain faults in plain English — no internet required.

---

## 🔧 System Architecture

```
Solar Panel Array (4× mini panels, 2S2P → 12V 200mA)
        │
        ▼
INA219 (Voltage + Current) + DS18B20 (Temperature)
        │
        ▼
ESP32 DevKit V1 → Wi-Fi → HTTP POST (JSON, every 5s)
        │
        ▼
Flask Server (laptop)
        ├──► Rule-Based Algorithm
        ├──► LSTM Model (PyTorch)
        ├──► GRU Model (PyTorch)
        └──► Gemma4 RAG (Ollama + FAISS)
        │
        ▼
Streamlit Dashboard (live, browser-based)
```

---

## ⚡ Faults Detected

| Fault | Voltage | Current | Temperature |
|---|---|---|---|
| Normal | 10–13V | 0.15–0.20A | 30–50°C |
| Soiling | Fine | Drops 30–40% | Normal |
| Partial Shading | Drops | Drops | Normal |
| Hotspot | Drops | Drops | Spikes >70°C |
| Bypass Diode Failure | Crashes <5V | Crashes <0.05A | May spike |

---

## 🤖 Algorithms

### Rule-Based
Threshold logic with priority ordering. Fast, explainable, but fails on overlapping fault signatures.
- Accuracy: **63%**

### LSTM (Long Short-Term Memory)
PyTorch recurrent neural network. Learns fault patterns from time-series sensor data.
- Architecture: hidden_size=24, dropout=0.40, 12 epochs
- Accuracy: **91.9%**

### GRU (Gated Recurrent Unit)
Lighter, faster recurrent architecture. Matches or exceeds LSTM with fewer parameters.
- Architecture: hidden_size=64, dropout=0.20, 20 epochs
- Accuracy: **92.3%**

### Gemma4 RAG (Retrieval Augmented Generation)
Not a classifier — an explainability layer. Retrieves relevant chunks from INA219 and DS18B20 datasheets via FAISS vector search, injects them into a Gemma4 prompt, and returns a plain-English diagnosis with reasoning and recommended action.

---

## 📊 Algorithm Comparison

```
Metric         Rule-Based       LSTM        GRU
----------------------------------------------
Accuracy            63.0%      91.9%      92.3%
Precision           74.8%      92.1%      92.7%
Recall              63.0%      91.8%      92.2%
F1                  62.1%      91.8%      92.2%
----------------------------------------------
Latency           0.000ms    0.001ms    0.000ms
Train Time            N/A      0.9s      0.9s
```

---

## 🗂️ Project Structure

```
SolarSense/
├── generate_realistic_data.py  # Generates 5000-row synthetic dataset with noise
├── solar_data.csv              # Training dataset
├── rule_based.py               # Rule-based classifier
├── lstm_model.py               # LSTM model (standalone)
├── gru_model.py                # GRU model (standalone)
├── compare.py                  # Algorithm comparison table
├── rag.py                      # RAG pipeline (standalone)
├── server.py                   # Flask server — all 4 algorithms integrated
├── dashboard.py                # Streamlit dashboard
├── demo.sh                     # Presentation demo script
├── ina219.pdf                  # INA219 datasheet (used by RAG)
├── DS18B20.pdf                 # DS18B20 datasheet (used by RAG)
└── circuit_diagram.png         # Wiring diagram (Cirkit Designer)
```

---

## 🛠️ Hardware

| Component | Model |
|---|---|
| Microcontroller | ESP32 DevKit V1 (30-pin, DOIT) |
| Current + Voltage | INA219 module (I2C) |
| Temperature | DS18B20 waterproof probe (1-Wire) |
| Solar Panels | 4× mini 6V 100mA 0.5W (2S2P = 12V 200mA) |
| Pull-up Resistor | 4.7kΩ (DS18B20 data line) |
| Load Resistor | 68–111Ω |

---

## 💻 Software Requirements

```bash
pip install flask requests
pip install streamlit plotly pandas numpy
pip install torch
pip install scikit-learn
pip install pypdf sentence-transformers faiss-cpu
```

Also required:
- [Ollama](https://ollama.com) with Gemma4: `ollama pull gemma4`
- Arduino IDE 2.x with ESP32 board package

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/SolarSense.git
cd SolarSense
```

### 2. Install dependencies
```bash
pip install flask requests streamlit plotly pandas numpy torch scikit-learn pypdf sentence-transformers faiss-cpu
```

### 3. Download datasheets
Place `ina219.pdf` and `DS18B20.pdf` in the project folder.
- INA219: https://www.ti.com/lit/ds/symlink/ina219.pdf
- DS18B20: https://www.analog.com/media/en/technical-documentation/data-sheets/DS18B20.pdf

### 4. Generate dataset
```bash
python generate_realistic_data.py
```

### 5. Run the system
```bash
# Terminal 1
ollama serve

# Terminal 2
python server.py

# Terminal 3
streamlit run dashboard.py
```

### 6. Test without ESP32
```bash
curl -X POST http://localhost:5000/data \
  -H "Content-Type: application/json" \
  -d '{"V":11.2,"I":0.08,"P":0.9,"T":42.0,"FF":0.71}'
```

### 7. Run demo script (presentation mode)
```bash
chmod +x demo.sh
./demo.sh
```

---

## 📡 ESP32 Firmware

Update these fields in the firmware before uploading:
```cpp
const char* ssid      = "YourHotspot";
const char* password  = "YourPassword";
const char* serverURL = "http://YOUR_LAPTOP_IP:5000/data";
```

Find your laptop IP on Mac: System Settings → Wi-Fi → Details → IP Address

Upload tip: Hold the **BOOT** button on ESP32 when "Connecting..." appears in Arduino IDE.

---

## 📈 Dashboard

Live Streamlit dashboard shows:
- Real-time sensor metrics (V, I, P, T, FF)
- Classifications from Rule-Based, LSTM, and GRU
- Gemma RAG plain-English explanation
- Algorithm performance bar chart
- LSTM and GRU confusion matrices
- Radar chart across all metrics
- Fault signature reference table

---

## 🐛 Common Issues

| Problem | Fix |
|---|---|
| DS18B20 reads −127°C | Add 4.7kΩ pull-up between DATA and 3V3 |
| INA219 reads 0V | Check SDA→D21, SCL→D22, panel connected to IN+/IN− |
| Port 5000 in use (Mac) | Disable AirPlay Receiver in System Settings |
| Ollama model not found | Run `ollama list` — use exact model name (gemma4) |
| ESP32 won't upload | Hold BOOT button when "Connecting..." appears |
| TensorFlow install fails | Use PyTorch instead — works on Python 3.14 |

---

## 🏫 Project Info

Interdisciplinary semester project — EEE + CS
Dayananda Sagar College of Engineering, Bengaluru

**EEE Pillars covered:**
- Thermal management (DS18B20, hotspot physics)
- Power efficiency (Fill Factor, INA219)
- Voltage regulation (ESP32 3.3V LDO rail)
- Signal integrity (I2C, 1-Wire, Wi-Fi JSON)
- Sensor interfacing (I2C, pull-up resistors)
