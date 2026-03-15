"""
cli.py
------
Command-line interface for the Empathy Engine.

Usage examples
--------------
# Interactive mode (prompts for text):
    python cli.py

# Single-shot text:
    python cli.py --text "I can't believe I missed my flight!"

# Show all emotion scores:
    python cli.py --text "Something wonderful just happened." --verbose

# Save to a specific file:
    python cli.py --text "Hello world." --output greet.wav
"""

import argparse
import os
import sys

# ANSI colours
RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
GREEN  = "\033[92m"
PINK   = "\033[95m"
RED    = "\033[91m"
BLUE   = "\033[94m"

EMOTION_COLORS = {
    "joy":      "\033[93m",   # yellow
    "sadness":  "\033[94m",   # blue
    "anger":    "\033[91m",   # red
    "fear":     "\033[95m",   # magenta
    "surprise": "\033[96m",   # cyan
    "disgust":  "\033[92m",   # green
    "neutral":  "\033[37m",   # white
}


def _banner():
    print(f"\n{CYAN}{BOLD}{'═'*52}{RESET}")
    print(f"{CYAN}{BOLD}   🎙  Empathy Engine  —  Emotion-Aware TTS{RESET}")
    print(f"{CYAN}{BOLD}{'═'*52}{RESET}\n")


def _print_result(emotion_result, synth_result, verbose: bool):
    ec = EMOTION_COLORS.get(emotion_result.emotion, RESET)
    print(f"\n{BOLD}Detected Emotion :{RESET} {ec}{BOLD}{emotion_result.emotion.upper()}{RESET}")
    print(f"  Confidence       : {emotion_result.score * 100:.1f}%")
    print(f"  Intensity        : {emotion_result.intensity * 100:.0f}%")
    print(f"  Profile          : {emotion_result.description}")

    print(f"\n{BOLD}Vocal Parameters :{RESET}")
    print(f"  Rate   (speed)   : {emotion_result.rate:.2f}×")
    print(f"  Pitch  (shift)   : {emotion_result.pitch:+.1f} semitones")
    print(f"  Volume (gain)    : {emotion_result.volume:+.1f} dB")

    if verbose:
        print(f"\n{BOLD}All Scores :{RESET}")
        from emotion_detector import EMOTION_PROFILES
        for em, score in sorted(
            emotion_result.__class__.__dataclass_fields__.items()   # placeholder
        ):
            pass  # verbose scores filled below

    print(f"\n{GREEN}{BOLD}Audio saved to :{RESET} {synth_result.output_path}")
    print(f"  Duration         : {synth_result.duration_ms / 1000:.2f}s\n")


def _print_all_scores(all_scores: dict):
    print(f"\n{BOLD}All Emotion Scores:{RESET}")
    bar_width = 30
    for emotion, score in sorted(all_scores.items(), key=lambda x: -x[1]):
        ec    = EMOTION_COLORS.get(emotion, RESET)
        filled = int(score * bar_width)
        bar    = "█" * filled + "░" * (bar_width - filled)
        print(f"  {ec}{emotion:10s}{RESET}  {bar}  {score * 100:5.1f}%")
    print()


def run_cli():
    parser = argparse.ArgumentParser(
        description="Empathy Engine — Emotion-Aware Text-to-Speech",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--text", "-t", type=str, default=None,
        help="Text to synthesise (if omitted, enter interactive mode)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output WAV filename (without extension). Default: auto-generated.",
    )
    parser.add_argument(
        "--lang", "-l", type=str, default="en",
        help="Language code for gTTS (default: en)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show all emotion scores",
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory for output WAV files (default: outputs/)",
    )
    args = parser.parse_args()

    _banner()

    # Lazy import (avoid loading models until actually needed)
    from emotion_detector import EmotionDetector
    from tts_engine import TTSEngine

    print(f"{YELLOW}Loading emotion model…{RESET}")
    detector = EmotionDetector(device=-1)
    tts      = TTSEngine(lang=args.lang, output_dir=args.output_dir)
    print(f"{GREEN}Models ready.{RESET}\n")

    def process(text: str):
        print(f"{CYAN}Analysing:{RESET} "{text[:80]}{"…" if len(text) > 80 else ""}"")
        emotion_result = detector.detect(text)

        if args.verbose:
            all_scores = detector.all_scores(text)
            _print_all_scores(all_scores)

        synth_result = tts.synthesize_with_emotion(
            text, emotion_result, filename=args.output
        )
        _print_result(emotion_result, synth_result, args.verbose)
        return synth_result

    # ── Single-shot mode ────────────────────────────────────────────────
    if args.text:
        process(args.text)
        return

    # ── Interactive loop ────────────────────────────────────────────────
    print(f"  {YELLOW}Interactive mode{RESET} — type your text and press Enter.")
    print(f"  Type {BOLD}exit{RESET} or {BOLD}quit{RESET} to leave.\n")

    while True:
        try:
            text = input(f"{PINK}You >{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{CYAN}Goodbye!{RESET}")
            break

        if not text:
            continue
        if text.lower() in {"exit", "quit", "q"}:
            print(f"{CYAN}Goodbye!{RESET}")
            break

        process(text)


if __name__ == "__main__":
    run_cli()
