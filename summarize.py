
import json
import sys
import time
from datetime import datetime

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import (
    SNAPSHOT_DIR,
    SUMMARY_INTERVAL,
    TITLE_MODEL,
    TOPICS,
    TRANSCRIPT,
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading topic generation model...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(TITLE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(TITLE_MODEL).to(device)
    model.eval()

    print(f"Topic model loaded on {device}", flush=True)

    processed_lines = 0

    while True:
        time.sleep(SUMMARY_INTERVAL)

        if not TRANSCRIPT.exists():
            continue

        lines = TRANSCRIPT.read_text(
            encoding="utf-8"
        ).splitlines()

        new_lines = lines[processed_lines:]

        if not new_lines:
            continue

        # Only consume complete transcript lines
        processed_lines = len(lines)

        segment = " ".join(line.strip() for line in new_lines if line.strip())

        if not segment:
            continue

        print("Generating lecture topic...", flush=True)

        inputs = tokenizer(
            "Identify the main lecture topic from this transcript. "
            "Return only a concise topic label of 3 to 8 words. "
            "Do not explain or summarize.\n\n"
            + segment,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(device)

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=24,
                num_beams=4,
                early_stopping=True,
            )

        topic = tokenizer.decode(
            output[0],
            skip_special_tokens=True
        ).strip()

        if not topic:
            continue

        # Find the most recent classroom snapshot
        snapshots = sorted(SNAPSHOT_DIR.glob("*.jpg"))

        snapshot = str(snapshots[-1]) if snapshots else ""

        record = {
            "timestamp": datetime.now().isoformat(),
            "topic": topic,
            "snapshot": snapshot,
        }

        with TOPICS.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        print(f"Topic generated: {topic}", flush=True)


if __name__ == "__main__":
    main()
