
import atexit
import base64
import json
import shutil
import subprocess
import sys
import time

import pandas as pd
import streamlit as st

from config import (
    BASE,
    SNAPSHOT,
    SNAPSHOT_DIR,
    TOPICS,
    TRANSCRIPT,
    SUMMARY_INTERVAL,
)

WORKERS = {
    "Video": "inference.py",
    "Audio": "transcribe.py",
    "Topics": "summarize.py",
}


# ==========================================
# PROCESS MANAGEMENT
# ==========================================

@st.cache_resource
def processes():
    procs = {}
    atexit.register(stop, procs)
    return procs


def running(proc):
    return proc.poll() is None


def start(procs):
    if any(running(p) for p in procs.values()):
        return False

    stop(procs)

    for path in (SNAPSHOT, TRANSCRIPT, TOPICS):
        path.unlink(missing_ok=True)

    shutil.rmtree(SNAPSHOT_DIR, ignore_errors=True)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    for name, script in WORKERS.items():
        procs[name] = subprocess.Popen(
            [sys.executable, str(BASE / script)],
            cwd=str(BASE),
        )

    return True


def stop(procs):
    for proc in procs.values():
        if running(proc):
            proc.terminate()

    for proc in procs.values():
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    procs.clear()


def read(path):
    return (
        path.read_text(encoding="utf-8").strip()
        if path.exists()
        else ""
    )


# ==========================================
# TIMER
# ==========================================

def format_time(seconds):
    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02}:{minutes:02}:{seconds:02}"


# ==========================================
# PAGE
# ==========================================

st.set_page_config(
    page_title="BDA-LAB-01",
    layout="wide",
)

procs = processes()

if "lecture_start" not in st.session_state:
    st.session_state.lecture_start = None

if "lecture_elapsed" not in st.session_state:
    st.session_state.lecture_elapsed = 0


# ==========================================
# HEADER AND TIMER
# ==========================================

header, timer = st.columns([4, 1])

with header:
    st.title("BDA-LAB-01")

with timer:

    @st.fragment(run_every=1)
    def lecture_timer():

        if st.session_state.lecture_start is not None:
            elapsed = (
                time.monotonic()
                - st.session_state.lecture_start
            )
        else:
            elapsed = st.session_state.lecture_elapsed

        st.metric(
            "Lecture Duration",
            format_time(elapsed),
        )

    lecture_timer()


# ==========================================
# CONTROLS
# ==========================================

left, right = st.columns(2)

if left.button(
    "Start Lecture",
    type="primary",
    width="stretch",
):
    if start(procs):
        st.session_state.lecture_start = time.monotonic()
        st.session_state.lecture_elapsed = 0
        st.rerun()
    else:
        st.warning("Lecture is already running.")

if right.button(
    "Stop Lecture",
    width="stretch",
):
    if st.session_state.lecture_start is not None:
        st.session_state.lecture_elapsed = (
            time.monotonic()
            - st.session_state.lecture_start
        )

    st.session_state.lecture_start = None

    stop(procs)
    st.rerun()


# ==========================================
# LIVE DASHBOARD
# ==========================================

@st.fragment(run_every=0.3)
def dashboard():

    for name, proc in list(procs.items()):
        if not running(proc):
            st.error(
                f"{name} worker exited "
                f"(code {proc.returncode}). See terminal."
            )

    video, audio = st.columns(2)

    with video:
        st.subheader("Classroom Feed")

        if SNAPSHOT.exists():
            st.image(
                SNAPSHOT.read_bytes(),
                width="stretch",
            )
        else:
            st.info("Waiting for camera...")

    with audio:
        st.subheader("Live Transcription")

        with st.container(height=360, autoscroll=True):
            st.text(
                read(TRANSCRIPT) or "Waiting for audio..."
            )


dashboard()


# ==========================================
# TOPIC HISTORY
# ==========================================

st.divider()
st.subheader("Lecture Topics")

st.caption(
    f"New topic generated every {SUMMARY_INTERVAL} seconds."
)


def load_topics():

    records = []

    if not TOPICS.exists():
        return records

    with TOPICS.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return records


@st.fragment(run_every=1)
def topic_history():

    records = load_topics()

    # SEARCH
    search = st.text_input(
        "Search lecture topics",
        placeholder="Search topics...",
        key="topic_search",
    ).strip().lower()

    if records:

        rows = []

        for record in reversed(records):

            topic = record.get("topic", "")

            # FILTER
            if search and search not in topic.lower():
                continue

            snapshot = record.get("snapshot", "")

            image_data = ""

            if snapshot:
                try:
                    with open(snapshot, "rb") as file:
                        image_bytes = file.read()

                    encoded = base64.b64encode(
                        image_bytes
                    ).decode("utf-8")

                    image_data = (
                        f"data:image/jpeg;base64,{encoded}"
                    )

                except (OSError, ValueError):
                    pass

            rows.append({
                "Topic": topic,
                "Snapshot": image_data,
            })

        if rows:

            df = pd.DataFrame(rows)

            st.dataframe(
                df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Topic": st.column_config.TextColumn(
                        "Topic",
                        width="large",
                    ),
                    "Snapshot": st.column_config.ImageColumn(
                        "Snapshot",
                        width="medium",
                    ),
                },
            )

            st.caption(
                f"Showing {len(rows)} of {len(records)} topics."
            )

        else:
            st.info("No matching lecture topics found.")

    else:
        st.info(
            "Topics will appear here automatically "
            "as the lecture progresses."
        )


topic_history()