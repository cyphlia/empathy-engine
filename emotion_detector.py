"""
emotion_detector.py  —  Subtle emotion profiles, slider-friendly ranges
"""
from transformers import pipeline
from dataclasses import dataclass
import re

# ── Profiles: subtle modulation, volume split between high/low energy ─────────
# rate      : 0.90–1.15 range (barely noticeable shift)
# pitch     : ±1.5 semitones max (minor tonal colour only)
# volume    : high-energy emotions (+3/+4 dB) vs low-energy (-2/-3 dB)
# DSP flags stay for texture but are kept light
EMOTION_PROFILES = {
    "joy": {
        "rate": 1.10, "pitch": +1.5, "volume": +3.0,
        "low_pass": None, "high_pass": 200,
        "tremolo": None, "echo": False,
        "description": "Upbeat, slightly faster, brighter",
    },
    "excited": {
        "rate": 1.15, "pitch": +1.5, "volume": +4.0,
        "low_pass": None, "high_pass": 200,
        "tremolo": None, "echo": False,
        "description": "Energetic, punchy, loud",
    },
    "sadness": {
        "rate": 0.90, "pitch": -1.5, "volume": -3.0,
        "low_pass": 4000, "high_pass": None,
        "tremolo": (3.5, 0.12), "echo": True,
        "description": "Slower, softer, slightly darker",
    },
    "anger": {
        "rate": 1.12, "pitch": -1.0, "volume": +4.0,
        "low_pass": None, "high_pass": 150,
        "tremolo": None, "echo": False,
        "description": "Clipped, loud, slightly faster",
    },
    "fear": {
        "rate": 1.08, "pitch": +1.0, "volume": -2.0,
        "low_pass": None, "high_pass": 300,
        "tremolo": (6.0, 0.20), "echo": False,
        "description": "Quieter, slightly tense",
    },
    "surprise": {
        "rate": 1.12, "pitch": +1.5, "volume": +3.0,
        "low_pass": None, "high_pass": 250,
        "tremolo": None, "echo": False,
        "description": "Quick, slightly higher, energetic",
    },
    "disgust": {
        "rate": 0.92, "pitch": -1.0, "volume": -1.0,
        "low_pass": 3500, "high_pass": None,
        "tremolo": (2.5, 0.10), "echo": False,
        "description": "Flat, slightly slow, low",
    },
}

_LABEL_MAP = {
    "joy": "joy", "sadness": "sadness", "anger": "anger",
    "fear": "fear", "surprise": "surprise", "disgust": "disgust",
    "neutral": "neutral", "happy": "joy", "sad": "sadness",
}

_INTENSIFIERS = [
    "best", "ever", "worst", "amazing", "incredible", "terrible",
    "hate", "love", "obsessed", "devastated", "thrilled", "furious",
    "overjoyed", "ecstatic", "miserable", "over the moon", "so over",
    "cannot believe", "can't believe", "unbelievable", "insane",
    "absolutely", "completely", "totally", "literally",
]

_EXCITED_WORDS = [
    "over the moon", "so excited", "best day", "best news",
    "i'm so", "im so", "this is amazing", "this is incredible",
    "oh my god", "omg", "finally", "i love",
]


_PLEADING_PATTERNS = [
    r"\bplease\b", r"\bdon\'?t kill\b", r"\bspare me\b", r"\bi\'?m begging\b",
    r"\bplease don\'?t\b", r"\bi have a family\b", r"\bgot a family\b",
    r"\bwant to see me\b", r"\blet me live\b", r"\bdon\'?t hurt\b",
    r"\bi\'?m scared\b", r"\bhelp me\b", r"\bsave me\b", r"\bmercy\b",
    r"\bforgive me\b",
]

def _is_pleading(text: str) -> bool:
    t = text.lower()
    matches = sum(1 for p in _PLEADING_PATTERNS if re.search(p, t))
    return matches >= 2


def _surface_boost(text: str):
    boost = 0.0
    t = text.lower()
    caps_words     = re.findall(r'\b[A-Z]{2,}\b', text)
    boost += min(0.15, len(caps_words) * 0.05)
    repeated_punct = re.findall(r'[!?]{2,}', text)
    boost += min(0.10, len(repeated_punct) * 0.05)
    boost += min(0.08, text.count('!') * 0.02)
    for w in _INTENSIFIERS:
        if w in t:
            boost += 0.05
    excited_score = sum(1 for w in _EXCITED_WORDS if w in t)
    force_excited = (excited_score >= 1 and len(caps_words) >= 1) or excited_score >= 2
    return min(0.40, boost), force_excited


@dataclass
class EmotionResult:
    emotion: str
    score: float
    intensity: float
    rate: float
    pitch: float
    volume: float
    low_pass: object
    high_pass: object
    tremolo: object
    echo: bool
    description: str


class EmotionDetector:
    MODEL_ID       = "j-hartmann/emotion-english-distilroberta-base"
    INTENSITY_LOW  = 0.20
    INTENSITY_HIGH = 0.88

    def __init__(self, device=-1):
        print(f"[EmotionDetector] Loading model '{self.MODEL_ID}' …")
        self._pipe = pipeline(
            "text-classification", model=self.MODEL_ID,
            top_k=None, device=device, truncation=True, max_length=512,
        )
        print("[EmotionDetector] Model ready.")

    def detect(self, text: str) -> EmotionResult:
        raw   = self._pipe(text)[0]
        best  = max(raw, key=lambda x: x["score"])
        label = _LABEL_MAP.get(best["label"].lower(), "neutral")
        score = best["score"]
        boost, force_excited = _surface_boost(text)

        # Build a clean score dict for arbitration
        scores = {_LABEL_MAP.get(r["label"].lower(), r["label"].lower()): r["score"] for r in raw}

        if force_excited:
            label = "excited"

        # ── Pleading / desperation override ──────────────────────────
        # Angry-sounding words in a begging context should map to fear
        elif _is_pleading(text):
            # Pick whichever is higher: fear or sadness
            label = "fear" if scores.get("fear", 0) >= scores.get("sadness", 0) else "sadness"
            score = scores.get(label, score)

        # ── Weak anger: let fear/sadness win if they're close ─────────
        elif label == "anger" and score < 0.55:
            fear_sad = scores.get("fear", 0) + scores.get("sadness", 0)
            if fear_sad > score:
                label = "fear" if scores.get("fear", 0) >= scores.get("sadness", 0) else "sadness"
                score = scores.get(label, score)

        elif label == "neutral":
            non_neutral = [r for r in raw if _LABEL_MAP.get(r["label"].lower(), "") != "neutral"]
            if non_neutral:
                runner_up = max(non_neutral, key=lambda x: x["score"])
                label = _LABEL_MAP.get(runner_up["label"].lower(), "joy")
                score = runner_up["score"]
            else:
                label = "joy"

        profile   = EMOTION_PROFILES[label]
        intensity = min(1.0, max(0.40,
            (score - self.INTENSITY_LOW) / (self.INTENSITY_HIGH - self.INTENSITY_LOW) + boost
        ))
        t = max(intensity, 0.50)

        def lerp(base, target):
            return base + t * (target - base)

        return EmotionResult(
            emotion=label,
            score=round(score, 4),
            intensity=round(intensity, 4),
            rate=round(lerp(1.0,  profile["rate"]),   4),
            pitch=round(lerp(0.0, profile["pitch"]),  4),
            volume=round(lerp(0.0, profile["volume"]), 4),
            low_pass=profile["low_pass"],
            high_pass=profile["high_pass"],
            tremolo=profile["tremolo"],
            echo=profile["echo"],
            description=profile["description"],
        )

    def all_scores(self, text: str) -> dict:
        raw = self._pipe(text)[0]
        return {
            _LABEL_MAP.get(r["label"].lower(), r["label"].lower()): round(r["score"], 4)
            for r in sorted(raw, key=lambda x: -x["score"])
        }
