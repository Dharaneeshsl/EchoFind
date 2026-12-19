"""Streamlit interface for trained EchoFind catalog retrieval."""
from io import BytesIO
import json
from pathlib import Path

import soundfile as sf
import streamlit as st

import config
from audio_processing import AUDIO_EXTENSIONS, CLIP_SAMPLES, add_noise, load_audio
from retrieval import AudioRetrievalSystem

st.set_page_config(page_title="EchoFind", layout="wide")
st.title("EchoFind")
st.caption("Identify a music clip against an indexed audio catalog using a trained SimCLR encoder.")

weights_path = Path(config.WEIGHTS_DIR) / "encoder.pth"
index_path = Path(config.RESULTS_DIR) / "retrieval_index.pkl"


@st.cache_resource
def load_system(weights, index, weights_modified, index_modified):
    system = AudioRetrievalSystem(weights)
    system.load_index(index)
    return system


identify, metrics = st.tabs(["Identify audio", "Model metrics"])
with identify:
    if not weights_path.is_file():
        st.info("A trained encoder is required. Run `python start_training.py` or provide `encoder.pth`.")
    elif not index_path.is_file():
        st.info("Run `python build_index.py` to create the local audio catalog.")
    else:
        try:
            system = load_system(
                weights_path, index_path, weights_path.stat().st_mtime_ns, index_path.stat().st_mtime_ns,
            )
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not load the model or catalog. {error}")
        else:
            st.caption(f"{len(system.database):,} tracks indexed")
            mode = st.radio("Query source", ["Upload a clip", "Test a catalog track"], horizontal=True)
            query = None
            selected = None
            if mode == "Upload a clip":
                uploaded = st.file_uploader(
                    "Audio clip", type=[ext[1:] for ext in AUDIO_EXTENSIONS if ext != ".m4a"],
                )
                if uploaded is not None:
                    query = uploaded.getvalue()
                    st.audio(query, format=uploaded.type)
            else:
                audio_files = [
                    track for track in system.database if (Path(config.DATA_DIR) / track).is_file()
                ]
                if audio_files:
                    selected = st.selectbox("Catalog track", audio_files)
                    noise = st.slider("Background noise standard deviation", 0.0, 0.1, 0.02, 0.005)
                    try:
                        clean = load_audio(Path(config.DATA_DIR) / selected)[0, :CLIP_SAMPLES].numpy()
                        buffer = BytesIO()
                        sf.write(buffer, add_noise(clean, noise), config.SAMPLE_RATE, format="WAV")
                        query = buffer.getvalue()
                        st.audio(query, format="audio/wav")
                    except ValueError as error:
                        st.error(str(error))
                else:
                    st.info("The original catalog audio is needed to preview and test a track.")
            if st.button("Identify clip", disabled=query is None):
                try:
                    matches = system.predict_track(BytesIO(query), top_k=5)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.table([
                        {"Track": track, "Cosine similarity": round(score, 4)}
                        for track, score in matches
                    ])
                    if selected and matches[0][0] == selected:
                        st.success("The selected track ranked first.")

with metrics:
    for label, name in [
        ("Training history", "history.json"),
        ("Retrieval benchmark", "retrieval_benchmark.json"),
        ("Genre linear probe", "evaluation_results.json"),
        ("Ablation", "ablation_results.json"),
    ]:
        with st.expander(label):
            report = Path(config.RESULTS_DIR) / name
            if report.is_file():
                st.json(json.loads(report.read_text(encoding="utf-8")))
            else:
                st.caption("No results have been recorded for this report.")
