"""
tts_engine.py  —  Empathy Engine TTS with full DSP processing
"""
import io, os, math, array
from dataclasses import dataclass
from pathlib import Path

os.environ["PATH"] += r";C:\ffmpeg-2026-03-12-git-9dc44b43b2-essentials_build\bin"

from gtts import gTTS                  # type: ignore
from pydub import AudioSegment         # type: ignore
from pydub.effects import normalize    # type: ignore

_FFMPEG  = r"C:\ffmpeg-2026-03-12-git-9dc44b43b2-essentials_build\bin\ffmpeg.exe"
_FFPROBE = r"C:\ffmpeg-2026-03-12-git-9dc44b43b2-essentials_build\bin\ffprobe.exe"
if os.path.isfile(_FFMPEG):
    AudioSegment.converter = _FFMPEG
    AudioSegment.ffmpeg    = _FFMPEG
    AudioSegment.ffprobe   = _FFPROBE
    print(f"[TTS] ffmpeg OK: {_FFMPEG}")
else:
    print(f"[TTS] WARNING: ffmpeg not found at {_FFMPEG}")


# ── DSP helpers ────────────────────────────────────────────────────────────────

def _pitch_and_speed(audio: AudioSegment, pitch_semitones: float, rate: float) -> AudioSegment:
    """Apply pitch shift then independent speed change."""
    # Step 1: pitch via resampling
    if pitch_semitones != 0:
        factor   = 2.0 ** (pitch_semitones / 12.0)
        new_rate = int(audio.frame_rate * factor)
        audio    = audio._spawn(audio.raw_data, overrides={"frame_rate": new_rate})
        audio    = audio.set_frame_rate(44100)

    # Step 2: speed via frame-rate trick (pitch already fixed above)
    if rate != 1.0:
        new_rate = int(audio.frame_rate * rate)
        audio    = audio._spawn(audio.raw_data, overrides={"frame_rate": new_rate})
        audio    = audio.set_frame_rate(44100)

    return audio


def _low_pass(audio: AudioSegment, cutoff_hz: int) -> AudioSegment:
    """Simple single-pole IIR low-pass filter (pure Python, no scipy needed)."""
    samples = audio.get_array_of_samples()
    rc  = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt  = 1.0 / audio.frame_rate
    alpha = dt / (rc + dt)
    prev  = 0.0
    out   = array.array(samples.typecode)
    ch    = audio.channels
    for i, s in enumerate(samples):
        if i % ch == 0:
            prev = prev + alpha * (s - prev)
            out.append(int(prev))
        else:
            out.append(s)
    return audio._spawn(out)


def _high_pass(audio: AudioSegment, cutoff_hz: int) -> AudioSegment:
    """Simple single-pole IIR high-pass filter."""
    samples = audio.get_array_of_samples()
    rc      = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt      = 1.0 / audio.frame_rate
    alpha   = rc / (rc + dt)
    prev_in = 0.0
    prev_out= 0.0
    out     = array.array(samples.typecode)
    ch      = audio.channels
    for i, s in enumerate(samples):
        if i % ch == 0:
            new_out  = alpha * (prev_out + s - prev_in)
            prev_in  = s
            prev_out = new_out
            out.append(int(max(-32768, min(32767, new_out))))
        else:
            out.append(s)
    return audio._spawn(out)


def _tremolo(audio: AudioSegment, rate_hz: float, depth: float) -> AudioSegment:
    """Amplitude modulation (tremolo): depth in [0,1], rate_hz = wobble speed."""
    samples  = audio.get_array_of_samples()
    fr       = audio.frame_rate
    ch       = audio.channels
    out      = array.array(samples.typecode)
    for i, s in enumerate(samples):
        t     = (i // ch) / fr
        mod   = 1.0 - depth * (0.5 - 0.5 * math.cos(2 * math.pi * rate_hz * t))
        out.append(int(max(-32768, min(32767, s * mod))))
    return audio._spawn(out)


def _echo(audio: AudioSegment, delay_ms=180, decay=0.35) -> AudioSegment:
    """Simple single-tap echo/reverb."""
    delay_samples = int(audio.frame_rate * delay_ms / 1000) * audio.channels
    samples       = audio.get_array_of_samples()
    out           = array.array(samples.typecode, samples)
    for i in range(delay_samples, len(out)):
        echoed  = int(samples[i - delay_samples] * decay)
        mixed   = out[i] + echoed
        out[i]  = int(max(-32768, min(32767, mixed)))
    return audio._spawn(out)


# ── Data class ─────────────────────────────────────────────────────────────────

@dataclass
class SynthesisResult:
    output_path: str
    duration_ms: int
    emotion: str
    rate: float
    pitch: float
    volume_db: float


# ── TTSEngine ──────────────────────────────────────────────────────────────────

class TTSEngine:
    def __init__(self, lang="en", output_dir="outputs", slow=False):
        self.lang       = lang
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.slow       = slow

    def synthesize(self, text, rate=1.0, pitch=0.0, volume_db=0.0,
                   low_pass=None, high_pass=None, tremolo=None, echo=False,
                   emotion="neutral", filename=None):

        # ── 1. Generate base speech ────────────────────────────────────
        tts = gTTS(text=text, lang=self.lang, slow=self.slow)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        audio = AudioSegment.from_file(buf, format="mp3")
        audio = audio.set_frame_rate(44100).set_channels(1).set_sample_width(2)

        # ── 2. Pitch + speed ───────────────────────────────────────────
        audio = _pitch_and_speed(audio, pitch, rate)

        # ── 3. Frequency shaping ───────────────────────────────────────
        if low_pass:
            audio = _low_pass(audio, int(low_pass))
        if high_pass:
            audio = _high_pass(audio, int(high_pass))

        # ── 4. Tremolo ─────────────────────────────────────────────────
        if tremolo:
            audio = _tremolo(audio, tremolo[0], tremolo[1])

        # ── 5. Echo ────────────────────────────────────────────────────
        if echo:
            audio = _echo(audio)

        # ── 6. Volume ──────────────────────────────────────────────────
        if volume_db != 0:
            audio = audio + volume_db

        # ── 7. Normalise & export ──────────────────────────────────────
        audio    = normalize(audio)
        fname    = filename or f"{emotion}_{hash(text) & 0xFFFF:04x}"
        out_path = self.output_dir / f"{fname}.wav"
        audio.export(str(out_path), format="wav")

        return SynthesisResult(str(out_path), len(audio), emotion, rate, pitch, volume_db)

    def synthesize_with_emotion(self, text, emotion_result, filename=None):
        return self.synthesize(
            text,
            rate=emotion_result.rate,
            pitch=emotion_result.pitch,
            volume_db=emotion_result.volume,
            low_pass=emotion_result.low_pass,
            high_pass=emotion_result.high_pass,
            tremolo=emotion_result.tremolo,
            echo=emotion_result.echo,
            emotion=emotion_result.emotion,
            filename=filename,
        )
