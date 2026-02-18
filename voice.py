import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
from faster_whisper import WhisperModel
from gtts import gTTS
import os
import tempfile
import subprocess


# ---------------------------
# Initialize Whisper
# ---------------------------

model = WhisperModel("base", compute_type="int8")


# ---------------------------
# Record Audio
# ---------------------------

def record_audio(duration=5, sample_rate=16000):
    print("🎙️ Recording... Speak now.")
    audio = sd.rec(int(duration * sample_rate),
                   samplerate=sample_rate,
                   channels=1,
                   dtype='int16')
    sd.wait()
    print("✅ Recording complete.")

    temp_file = "input.wav"
    wav.write(temp_file, sample_rate, audio)
    return temp_file


# ---------------------------
# Speech to Text
# ---------------------------

def speech_to_text(audio_path):
    segments, _ = model.transcribe(audio_path)

    transcript = ""
    for segment in segments:
        transcript += segment.text

    print("📝 Transcribed:", transcript)
    return transcript.strip()


# ---------------------------
# Text to Speech (Mac-safe)
# ---------------------------

def text_to_speech(text, lang="hi"):
    tts = gTTS(text=text, lang=lang)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        temp_audio = fp.name

    tts.save(temp_audio)

    # macOS audio playback
    subprocess.run(["afplay", temp_audio])

    os.remove(temp_audio)