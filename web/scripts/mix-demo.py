"""Mixes the voice, music and sound effects, and writes the finished video and its poster to public/demo.

Sounds come from voiceover/sounds; CREDITS.md there lists each source and license. Needs numpy and ffmpeg.
Usage: python scripts/mix-demo.py <work dir from film-voiceover.mjs>
"""

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

RATE = 48_000
WORK = Path(sys.argv[1])
VOICE_DIR = Path(__file__).resolve().parent.parent / "voiceover"
SOUNDS = VOICE_DIR / "sounds"
DEMO_DIR = VOICE_DIR.parent / "public" / "demo"
PLAN = json.loads((WORK / "cues.json").read_text())
SIZE = int(PLAN["length"] * RATE)

# A still of the site with nothing mid-move, used before the video loads.
POSTER_AT = 21.45

# The track swells about 13 seconds in. This start puts that swell on "So I built Kulambo".
MUSIC_START = 1.6
# Levels are relative to the voice, in dB.
MUSIC_UNDER_VOICE = -13
MUSIC_ALONE = -7

# Cue: file, peak level (dB below full scale), playback speed, part of the file to use (seconds), seconds before the cue.
EFFECTS = {
    "click": ("click1.wav", -15, 1, None, 0.02),
    "tick": ("select_002.ogg", -25, 1, None, 0),
    "pop": ("drop_002.ogg", -21, 1, None, 0),
    "drop": ("drop_004.ogg", -17, 0.7, None, 0),
    "peak": ("bong_001.ogg", -14, 0.5, None, 0),
    "done": ("confirmation_001.ogg", -20, 1, None, 0),
    "sweep": ("whoosh2_0.wav", -22, 1, (0.4, 2.4), 0.4),
}


def gain(db: float) -> float:
    return 10 ** (db / 20)


def load(path: Path, channels: int, filters: str = "anull") -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-af", filters, "-ar", str(RATE), "-ac", str(channels), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(float).reshape(-1, channels).T


def place(track: np.ndarray, sound: np.ndarray, at: float) -> None:
    start = max(0, int(at * RATE))
    sound = sound[:, : max(0, SIZE - start)]
    track[:, start : start + sound.shape[1]] += sound


def loudness(sound: np.ndarray, seconds: float) -> np.ndarray:
    """RMS over a sliding window, one value per 10 ms."""
    hop = RATE // 100
    frames = SIZE // hop
    power = np.mean(sound[:, : frames * hop].reshape(sound.shape[0], frames, hop) ** 2, axis=(0, 2))
    window = max(1, int(seconds * 100))
    return np.sqrt(np.convolve(power, np.ones(window) / window, "same"))


def stretch(values: np.ndarray) -> np.ndarray:
    return np.interp(np.arange(SIZE), np.arange(len(values)) * (RATE // 100), values)


def duck(voice: np.ndarray) -> np.ndarray:
    """Music level: low while someone speaks, slow to return so it does not pump between words."""
    speaking = loudness(voice, 0.01) > 0.012
    held = np.convolve(speaking, np.ones(90), "full")[: len(speaking)] > 0
    ahead = np.concatenate([held[25:], np.zeros(25, bool)])
    target = np.where(held | ahead, gain(MUSIC_UNDER_VOICE), gain(MUSIC_ALONE))
    level = np.empty(len(target))
    value = gain(MUSIC_ALONE)
    for i, goal in enumerate(target):
        value += (goal - value) * (0.09 if goal < value else 0.022)
        level[i] = value
    return stretch(level)


def load_music(reference: float) -> np.ndarray:
    track = np.zeros((2, SIZE))
    place(track, load(SOUNDS / "013_Another_August.mp3", 2), MUSIC_START)
    level = loudness(track, 3)
    typical = np.median(level[level > 0.001])
    # Halves the track's swings, so quiet passages stay audible under the voice.
    ride = np.clip(typical / np.maximum(level, 1e-4), 0.25, 9) ** 0.5
    return track * stretch(ride) * reference / typical


def load_effect(name: str) -> tuple[np.ndarray, float]:
    file, db, speed, part, early = EFFECTS[name]
    sound = load(SOUNDS / file, 1, f"asetrate={int(44_100 * speed)},aresample={RATE}" if speed != 1 else "anull")
    if part:
        sound = sound[:, int(part[0] * RATE) : int(part[1] * RATE)]
        ramp = np.sin(np.linspace(0, np.pi, sound.shape[1])) ** 2
        sound = sound * ramp
    return np.repeat(sound * gain(db) / np.max(np.abs(sound)), 2, axis=0), early


def save(name: str, track: np.ndarray) -> None:
    with wave.open(str(WORK / name), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((np.clip(track, -1, 1).T * 32767).astype("<i2").tobytes())


voice = np.zeros((2, SIZE))
place(voice, np.repeat(load(VOICE_DIR / "voiceover.flac", 1, "highpass=f=70"), 2, axis=0), PLAN["leadIn"])
spoken = loudness(voice, 0.4)
voice_level = np.sqrt(np.mean(spoken[spoken > 0.012] ** 2))

fade = np.ones(SIZE)
fade[-3 * RATE :] = np.cos(np.linspace(0, np.pi / 2, 3 * RATE)) ** 2
music = load_music(voice_level) * duck(voice) * fade

effects = np.zeros((2, SIZE))
for cue in PLAN["cues"]:
    sound, early = load_effect(cue["sound"])
    place(effects, sound, cue["time"] - early)

for name, track in (("voice.wav", voice), ("music.wav", music), ("effects.wav", effects)):
    save(name, track)
save("mix.wav", 0.8 * (voice + music + effects))

subprocess.run(
    ["ffmpeg", "-v", "error", "-y", "-i", WORK / "picture.mp4", "-i", WORK / "mix.wav", "-map", "0:v", "-map", "1:a"]
    + ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", str(RATE), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
    + ["-shortest", "-movflags", "+faststart", DEMO_DIR / "kulambo-demo.mp4"],
    check=True,
)
subprocess.run(
    ["ffmpeg", "-v", "error", "-y", "-ss", str(POSTER_AT), "-i", WORK / "picture.mp4", "-frames:v", "1", "-q:v", "3"]
    + [DEMO_DIR / "poster.jpg"],
    check=True,
)
print(f"Mixed {PLAN['length']:.1f}s, {len(PLAN['cues'])} cues")
