# 🎙️ Empathy Engine — Emotion-Aware Text-to-Speech

> *"Give AI a human voice — one that actually feels something."*

The **Empathy Engine** is a Python service that listens to what text *means*, detects the underlying emotion, and then speaks it back with a voice shaped to match: rushing with excitement, softening with sadness, sharpening with frustration.

---

## ✨ Features

| Requirement | Implementation |
|---|---|
| **Text Input** | CLI flag `--text "…"`, interactive REPL, or REST API |
| **Emotion Detection** | 7-class transformer model (joy · sadness · anger · fear · surprise · disgust · neutral) |
| **Vocal Modulation** | Rate (speed), Pitch (semitones), Volume (dB) — all three axes |
| **Emotion → Voice Mapping** | Per-emotion profiles with non-linear intensity scaling |
| **Audio Output** | WAV file saved to `outputs/` |
| **Web UI** | Embedded FastAPI app with live bar-chart and audio player |

### Bonus goals implemented
- **Granular emotions** — 7 distinct states (not just positive/negative/neutral)
- **Intensity scaling** — a mild emotion nudges the voice gently; a strong one pushes it to the full profile
- **Web interface** — FastAPI + single-file HTML/JS with real-time score visualisation
- **Confidence bar chart** — all 7 emotion scores rendered live in the browser

---

## 🏗️ Project Structure

```
empathy_engine/
├── emotion_detector.py   # HuggingFace pipeline + intensity scaler
├── tts_engine.py         # gTTS + pydub audio modulation
├── app.py                # FastAPI web service + embedded HTML UI
├── cli.py                # Command-line interface
├── requirements.txt
├── README.md
└── outputs/              # Generated WAV files (auto-created)
```

---

## ⚙️ Setup

### Prerequisites

- **Python 3.10+**
- **ffmpeg** (required by pydub for audio processing)

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows — download from https://ffmpeg.org/download.html and add to PATH
```

### Install Python dependencies

```bash
# 1. Clone / download the repository
git clone https://github.com/your-username/empathy-engine.git
cd empathy-engine

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** The HuggingFace model (`j-hartmann/emotion-english-distilroberta-base`, ~330 MB)
> is downloaded automatically on first run and cached in `~/.cache/huggingface/`.

---

## 🚀 Running the Application

### Option A — Web UI (recommended)

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser:

1. Type any sentence in the text area.
2. Click **▶ Analyse & Speak**.
3. The service detects the emotion, shows a confidence bar chart, displays the applied vocal parameters, and plays the modulated audio.

#### REST API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/`  | Web UI |
| `POST` | `/analyze` | Return emotion + scores as JSON |
| `POST` | `/synthesize` | Return modulated WAV audio |
| `GET`  | `/health` | Service health check |

**Example — analyse only:**
```bash
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I just found out I got the job!"}' | python -m json.tool
```

**Example — synthesise and save:**
```bash
curl -X POST http://localhost:8000/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "I just found out I got the job!"}' \
  --output happy_output.wav
```

---

### Option B — Command Line

```bash
# Single text
python cli.py --text "I can't believe they cancelled my favourite show."

# Interactive REPL (type and press Enter repeatedly)
python cli.py

# Show all 7 emotion scores
python cli.py --text "Oh wow, that's incredible!" --verbose

# Custom output filename and directory
python cli.py --text "Hello." --output greeting --output-dir my_audio/
```

---

## 🧠 Design Choices

### 1. Emotion Detection Model

**Model:** `j-hartmann/emotion-english-distilroberta-base`  
**Why:** Distilled RoBERTa fine-tuned specifically for 7 emotion categories on multiple datasets (GoEmotions, ISEAR, etc.). It is small enough to run on CPU in < 1 second, yet significantly more nuanced than TextBlob or VADER which only provide positive/negative/neutral polarity.

### 2. Emotion Profiles

Each of the 7 emotions maps to a **base vocal profile** defined in `emotion_detector.py`:

| Emotion  | Rate | Pitch (st) | Volume (dB) | Rationale |
|----------|------|-----------|-------------|-----------|
| Joy      | 1.20× | +3.0 | +2.0 | Energetic, bright, uplifted |
| Sadness  | 0.80× | −3.0 | −3.0 | Heavy, slow, subdued |
| Anger    | 1.25× | −1.0 | +5.0 | Fast, forceful, loud |
| Fear     | 1.15× | +2.0 | −2.0 | Rushed, hushed, tense |
| Surprise | 1.30× | +5.0 | +3.0 | Very fast, high pitch |
| Disgust  | 0.88× | −2.0 | −1.0 | Flat, deliberate |
| Neutral  | 1.00× |  0.0 |  0.0 | Baseline |

### 3. Intensity Scaling

The model's raw confidence score is mapped to an **intensity value** in [0, 1]:

```
intensity = clip( (score − 0.35) / (0.95 − 0.35), 0, 1 )
```

Each vocal parameter is then linearly interpolated between its neutral baseline and full-profile value:

```
final_param = neutral_param + intensity × (profile_param − neutral_param)
```

**Example:** `"This is good"` might produce `joy` at 52 % confidence → intensity ≈ 0.28 → gentle lift.  
`"THIS IS THE BEST DAY EVER!!"` at 94 % confidence → intensity ≈ 0.98 → full modulation applied.

### 4. Audio Modulation (pydub)

Three independent operations are applied in sequence:

1. **Pitch shift** — resampling trick: spawn audio with a scaled frame-rate, then reset to original frame-rate. This changes the perceived tone without permanently altering speed.
2. **Speed** — a second frame-rate manipulation, with a compensation factor that cancels the speed side-effect introduced by step 1, so only pitch changes.
3. **Volume** — simple dB gain via pydub's `+` operator.

No external binary beyond **ffmpeg** is required.

### 5. Why gTTS over pyttsx3?

`pyttsx3` has native speed/volume control but its voice quality varies greatly by OS and the pitch API is not cross-platform. `gTTS` produces consistently natural-sounding speech across all platforms, and `pydub` gives us fine-grained, reproducible post-processing of all three parameters.

---

## 🔮 Possible Enhancements

- **Sentence-level segmentation** — detect per-sentence emotion and stitch audio with varying params.
- **SSML output** — convert modulation params to Google Cloud TTS SSML `<prosody>` tags for even smoother control.
- **Streaming** — return audio as a byte stream instead of a file for real-time applications.
- **Custom voice cloning** — swap gTTS for XTTS-v2 (as shown in the reference `tts.py`) for speaker-consistent voice cloning.
- **GPU acceleration** — pass `device=0` to `EmotionDetector` for faster inference on CUDA hardware.

---

## 📄 License

MIT — see `LICENSE`.
