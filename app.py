"""
app.py  —  FastAPI + embedded UI with live sliders
"""
import uuid, traceback
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from emotion_detector import EmotionDetector
from tts_engine import TTSEngine

_detector = None
_tts      = None

@asynccontextmanager
async def lifespan(app):
    global _detector, _tts
    print("[Empathy Engine] Loading models …")
    _detector = EmotionDetector(device=-1)
    _tts      = TTSEngine(lang="en", output_dir="outputs")
    print("[Empathy Engine] Ready.")
    yield

app = FastAPI(title="Empathy Engine", version="1.0.0", lifespan=lifespan)

class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

class SynthesizeRequest(BaseModel):
    text:      str   = Field(..., min_length=1, max_length=2000)
    rate:      float = Field(1.0,  ge=0.5, le=2.0)
    pitch:     float = Field(0.0,  ge=-6.0, le=6.0)
    volume_db: float = Field(0.0,  ge=-10.0, le=10.0)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    try:
        r  = _detector.detect(req.text)
        sc = _detector.all_scores(req.text)
        return {
            "emotion": r.emotion, "score": r.score,
            "intensity": r.intensity, "description": r.description,
            "vocal_params": {"rate": r.rate, "pitch": r.pitch, "volume_db": r.volume},
            "all_scores": sc,
        }
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    try:
        er       = _detector.detect(req.text)
        er.rate  = req.rate
        er.pitch = req.pitch
        er.volume= req.volume_db
        fname    = f"session_{uuid.uuid4().hex[:8]}_{er.emotion}"
        sr       = _tts.synthesize_with_emotion(req.text, er, filename=fname)
        return FileResponse(
            path=sr.output_path, media_type="audio/wav",
            filename=Path(sr.output_path).name,
            headers={
                "X-Emotion": er.emotion, "X-Intensity": str(er.intensity),
                "X-Rate": str(req.rate), "X-Pitch": str(req.pitch),
                "X-Volume-dB": str(req.volume_db),
            },
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))

# ── Embedded UI ────────────────────────────────────────────────────────────────
HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Empathy Engine</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0c0c12;--card:#14141e;--card2:#1b1b28;--border:#28283c;
  --accent:#7c6af7;--accent2:#a78bfa;--text:#e2e2f0;--sub:#7a7a9a;
  --joy:#f6c90e;--excited:#ff9f0a;--sadness:#5b8dee;--anger:#e85d5d;
  --fear:#9b59b6;--surprise:#00d2c8;--disgust:#8bc34a;--neutral:#90a4ae;
  --track:#1e1e2e;--thumb:#7c6af7;
}
body{font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--text);
  min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:2rem 1rem 5rem}
header{text-align:center;margin-bottom:2rem}
header h1{font-size:2.2rem;font-weight:800;color:var(--accent2)}
header p{color:var(--sub);margin-top:.35rem;font-size:.95rem}
.card{background:var(--card);border:1px solid var(--border);border-radius:16px;
  padding:1.6rem;width:100%;max-width:700px;margin-bottom:1.25rem}
.section-title{font-size:.75rem;text-transform:uppercase;letter-spacing:.09em;
  color:var(--sub);font-weight:700;margin-bottom:.9rem}
textarea{width:100%;min-height:110px;background:#0f0f18;border:1px solid var(--border);
  border-radius:10px;color:var(--text);font-size:1rem;padding:.75rem 1rem;resize:vertical;
  outline:none;transition:border-color .2s;font-family:inherit}
textarea:focus{border-color:var(--accent)}

/* ── Sliders ── */
.sliders{display:flex;flex-direction:column;gap:1.1rem;margin-top:1.1rem}
.slider-row{display:grid;grid-template-columns:90px 1fr 52px;align-items:center;gap:.8rem}
.slider-label{font-size:.82rem;color:var(--sub);font-weight:600;text-align:right}
.slider-val{font-size:.88rem;font-weight:700;color:var(--accent2);
  background:var(--card2);border:1px solid var(--border);border-radius:7px;
  padding:.25rem .45rem;text-align:center;min-width:52px}
input[type=range]{
  -webkit-appearance:none;appearance:none;width:100%;height:6px;
  border-radius:999px;background:var(--track);outline:none;cursor:pointer}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:18px;height:18px;border-radius:50%;
  background:var(--thumb);box-shadow:0 0 6px rgba(124,106,247,.6);
  transition:transform .1s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.25)}
input[type=range]::-moz-range-thumb{width:18px;height:18px;border-radius:50%;
  background:var(--thumb);border:none}

.btn{display:flex;align-items:center;justify-content:center;gap:.5rem;
  background:var(--accent);color:#fff;border:none;border-radius:10px;
  padding:.72rem 1.4rem;font-size:1rem;font-weight:700;cursor:pointer;
  transition:background .2s,transform .1s;width:100%;margin-top:1.1rem}
.btn:hover{background:var(--accent2)}
.btn:active{transform:scale(.98)}
.btn:disabled{opacity:.45;cursor:not-allowed}
#loader{display:none;text-align:center;color:var(--sub);font-size:.88rem;
  padding:.5rem 0;margin-top:.5rem}

/* ── Emotion badge ── */
.emotion-row{display:flex;align-items:center;gap:.9rem;flex-wrap:wrap;margin-bottom:1rem}
.badge{display:inline-block;padding:.32rem .85rem;border-radius:999px;
  font-weight:800;font-size:.85rem;text-transform:uppercase;letter-spacing:.06em}
.intensity-bar-wrap{flex:1;min-width:120px;background:var(--track);
  border-radius:999px;height:8px;overflow:hidden}
.intensity-bar-fill{height:100%;border-radius:999px;background:var(--accent2);
  transition:width .5s ease}

/* ── Scores ── */
.scores{display:flex;flex-direction:column;gap:.5rem}
.score-row{display:flex;align-items:center;gap:.7rem}
.score-label{width:68px;font-size:.78rem;text-align:right;
  color:var(--sub);text-transform:capitalize}
.bar-wrap{flex:1;background:var(--track);border-radius:999px;height:9px;overflow:hidden}
.bar-fill{height:100%;border-radius:999px;transition:width .5s ease}
.score-pct{font-size:.76rem;color:var(--sub);width:36px}

/* ── Applied params display ── */
.param-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:.75rem;margin-top:.9rem}
.param-box{background:var(--card2);border:1px solid var(--border);border-radius:10px;
  padding:.65rem;text-align:center}
.param-box .val{font-size:1.25rem;font-weight:800;color:var(--accent2)}
.param-box .key{font-size:.72rem;color:var(--sub);margin-top:.18rem}

audio{width:100%;margin-top:1rem;border-radius:10px}
.hidden{display:none!important}
.tip{font-size:.76rem;color:var(--sub);margin-top:.3rem;text-align:center}
</style>
</head>
<body>
<header>
  <h1>🎙️ Empathy Engine</h1>
  <p>Emotion-aware TTS — auto-detected parameters, fully adjustable</p>
</header>

<!-- ── Input + Sliders ── -->
<div class="card">
  <div class="section-title">Your Text</div>
  <textarea id="inputText"
    placeholder="Type something… e.g. 'I'm absolutely devastated they cancelled the show.'"></textarea>

  <div class="section-title" style="margin-top:1.3rem">
    Vocal Parameters
    <span id="autoTag"
      style="margin-left:.6rem;font-size:.7rem;background:#28283c;
             padding:.15rem .5rem;border-radius:999px;color:var(--accent2);
             text-transform:none;letter-spacing:0">
      auto-filled on analyse
    </span>
  </div>

  <div class="sliders">
    <!-- Speed -->
    <div class="slider-row">
      <span class="slider-label">⏩ Speed</span>
      <input type="range" id="sliderRate"
        min="0.60" max="1.60" step="0.01" value="1.00"
        oninput="syncVal('sliderRate','valRate', v => v+'×')">
      <span class="slider-val" id="valRate">1.00×</span>
    </div>
    <!-- Pitch -->
    <div class="slider-row">
      <span class="slider-label">🎵 Pitch</span>
      <input type="range" id="sliderPitch"
        min="-4.0" max="4.0" step="0.1" value="0.0"
        oninput="syncVal('sliderPitch','valPitch', v => (v>=0?'+':'')+v+' st')">
      <span class="slider-val" id="valPitch">0.0 st</span>
    </div>
    <!-- Volume -->
    <div class="slider-row">
      <span class="slider-label">🔊 Volume</span>
      <input type="range" id="sliderVol"
        min="-8.0" max="8.0" step="0.5" value="0.0"
        oninput="syncVal('sliderVol','valVol', v => (v>=0?'+':'')+v+' dB')">
      <span class="slider-val" id="valVol">0.0 dB</span>
    </div>
  </div>
  <p class="tip">🤖 Hit "Analyse" to auto-fill sliders from detected emotion, then tweak freely before speaking.</p>

  <div style="display:grid;grid-template-columns:1fr 1fr;gap:.75rem;margin-top:1rem">
    <button class="btn" style="background:var(--card2);border:1px solid var(--border);
      color:var(--accent2)" onclick="doAnalyze()">🔍 Analyse only</button>
    <button class="btn" id="speakBtn" onclick="doSpeak()">▶ Speak</button>
  </div>
  <div id="loader">⏳ Processing…</div>
</div>

<!-- ── Results ── -->
<div class="card hidden" id="resultsCard">
  <div class="section-title">Detected Emotion</div>
  <div class="emotion-row">
    <span class="badge" id="emotionBadge">—</span>
    <div style="flex:1">
      <div id="emotionDesc" style="color:var(--sub);font-size:.85rem;margin-bottom:.4rem"></div>
      <div class="intensity-bar-wrap">
        <div class="intensity-bar-fill" id="intensityBar" style="width:0%"></div>
      </div>
    </div>
    <span id="intensityPct" style="font-size:.8rem;color:var(--sub)"></span>
  </div>

  <div class="section-title">Confidence Scores</div>
  <div class="scores" id="scoresChart"></div>

  <div class="section-title" style="margin-top:1.1rem">Applied Parameters</div>
  <div class="param-grid">
    <div class="param-box"><div class="val" id="pRate">—</div><div class="key">Speed</div></div>
    <div class="param-box"><div class="val" id="pPitch">—</div><div class="key">Pitch (st)</div></div>
    <div class="param-box"><div class="val" id="pVol">—</div><div class="key">Volume (dB)</div></div>
  </div>
</div>

<!-- ── Audio ── -->
<div class="card hidden" id="audioCard">
  <div class="section-title">Audio Output</div>
  <audio id="audioPlayer" controls></audio>
</div>

<script>
const COLORS={
  joy:'var(--joy)',excited:'var(--excited)',sadness:'var(--sadness)',
  anger:'var(--anger)',fear:'var(--fear)',surprise:'var(--surprise)',
  disgust:'var(--disgust)',neutral:'var(--neutral)'
};

function syncVal(sliderId, valId, fmt){
  const v = parseFloat(document.getElementById(sliderId).value).toFixed(
    sliderId==='sliderRate' ? 2 : 1
  );
  document.getElementById(valId).textContent = fmt(v);
}

function setSliders(rate, pitch, vol){
  const sr = document.getElementById('sliderRate');
  const sp = document.getElementById('sliderPitch');
  const sv = document.getElementById('sliderVol');
  sr.value = rate;  syncVal('sliderRate', 'valRate',  v => v+'×');
  sp.value = pitch; syncVal('sliderPitch','valPitch', v => (v>=0?'+':'')+v+' st');
  sv.value = vol;   syncVal('sliderVol',  'valVol',   v => (v>=0?'+':'')+v+' dB');
}

function getSliders(){
  return {
    rate:      parseFloat(document.getElementById('sliderRate').value),
    pitch:     parseFloat(document.getElementById('sliderPitch').value),
    volume_db: parseFloat(document.getElementById('sliderVol').value),
  };
}

function showLoader(on){
  document.getElementById('loader').style.display = on ? 'block' : 'none';
  document.getElementById('speakBtn').disabled = on;
}

async function doAnalyze(){
  const text = document.getElementById('inputText').value.trim();
  if(!text){alert('Please enter some text first.');return;}
  showLoader(true);
  try{
    const res  = await fetch('/analyze',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
    if(!res.ok) throw new Error(await res.text());
    const data = await res.json();
    // Auto-fill sliders
    setSliders(data.vocal_params.rate, data.vocal_params.pitch, data.vocal_params.volume_db);
    showResults(data);
  }catch(e){alert('Error: '+e.message);}
  finally{showLoader(false);}
}

async function doSpeak(){
  const text = document.getElementById('inputText').value.trim();
  if(!text){alert('Please enter some text first.');return;}
  showLoader(true);
  try{
    // First analyse to update results panel
    const ar = await fetch('/analyze',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
    if(!ar.ok) throw new Error(await ar.text());
    const analysis = await ar.json();
    showResults(analysis);

    // Then synthesize with CURRENT slider values
    const params = getSliders();
    const sr = await fetch('/synthesize',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text, ...params})});
    if(!sr.ok) throw new Error(await sr.text());
    const blob = await sr.blob();

    // Show applied params
    document.getElementById('pRate').textContent  = params.rate.toFixed(2)+'×';
    document.getElementById('pPitch').textContent = (params.pitch>=0?'+':'')+params.pitch.toFixed(1);
    document.getElementById('pVol').textContent   = (params.volume_db>=0?'+':'')+params.volume_db.toFixed(1)+' dB';

    // Play audio
    const player = document.getElementById('audioPlayer');
    player.src   = URL.createObjectURL(blob);
    document.getElementById('audioCard').classList.remove('hidden');
    player.play();

  }catch(e){alert('Error: '+e.message);}
  finally{showLoader(false);}
}

function showResults(a){
  document.getElementById('resultsCard').classList.remove('hidden');
  const color = COLORS[a.emotion]||'#ccc';
  const badge = document.getElementById('emotionBadge');
  badge.textContent   = a.emotion;
  badge.style.background = color;
  badge.style.color   = '#000';
  document.getElementById('emotionDesc').textContent = a.description;
  const ipct = Math.round(a.intensity*100);
  document.getElementById('intensityBar').style.width  = ipct+'%';
  document.getElementById('intensityBar').style.background = color;
  document.getElementById('intensityPct').textContent  = ipct+'% intensity';

  // Scores bar chart
  const chart = document.getElementById('scoresChart');
  chart.innerHTML='';
  Object.entries(a.all_scores).forEach(([em,score])=>{
    const pct=(score*100).toFixed(1);
    const c=COLORS[em]||'#888';
    chart.innerHTML+=`<div class="score-row">
      <div class="score-label">${em}</div>
      <div class="bar-wrap"><div class="bar-fill" style="width:${pct}%;background:${c}"></div></div>
      <div class="score-pct">${pct}%</div></div>`;
  });
}
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=HTML_UI)
