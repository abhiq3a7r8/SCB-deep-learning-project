
import whisper
import torch
import sounddevice as sd
import numpy as np

from silero_vad import load_silero_vad, get_speech_timestamps

from config import LANGUAGE, TRANSCRIPT, WHISPER_MODEL

# =====================================
# CONFIGURATION
# =====================================

SAMPLE_RATE = 16000
CHUNK_DURATION = 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================
# LOAD MODELS
# =====================================

print(f"Loading Whisper ({WHISPER_MODEL})...")
model = whisper.load_model(WHISPER_MODEL, device=DEVICE)

print("Loading Silero VAD...")
vad_model = load_silero_vad()

print("Ready:", DEVICE)

# =====================================
# AUDIO CAPTURE
# =====================================

def record_audio():
    audio = sd.rec(
        int(CHUNK_DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    return audio.flatten()


# =====================================
# SPEECH DETECTION
# =====================================

def detect_speech(audio):

    rms = np.sqrt(np.mean(audio ** 2))

    if rms < 0.005:
        return False

    audio_tensor = torch.from_numpy(audio)

    timestamps = get_speech_timestamps(
        audio_tensor,
        vad_model,
        sampling_rate=SAMPLE_RATE,
        threshold=0.5,
        min_speech_duration_ms=250,
        min_silence_duration_ms=300
    )

    return len(timestamps) > 0


# =====================================
# TRANSCRIPTION
# =====================================

def transcribe(audio):

    result = model.transcribe(
        audio,
        language=LANGUAGE,
        task="transcribe",
        temperature=0.0,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        logprob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        fp16=(DEVICE == "cuda")
    )

    text = result["text"].strip()

    # Reject empty or suspiciously repetitive output
    words = text.lower().split()

    if len(words) >= 8:
        unique_ratio = len(set(words)) / len(words)

        if unique_ratio < 0.35:
            print("Rejected repetitive hallucination")
            return ""

    return text


# =====================================
# MAIN LOOP
# =====================================

print("\nListening... Press Ctrl+C to stop.\n")

try:
    while True:

        audio = record_audio()

        if not detect_speech(audio):
            print("No speech detected")
            continue

        text = transcribe(audio)

        if text:
            print("Transcript:", text)

            with open(TRANSCRIPT, "a", encoding="utf-8") as f:
                f.write(text + "\n")

except KeyboardInterrupt:
    print("\nRecording stopped.")
