"""Streamlit-App für das hierarchische Bio-Vision-Modell.

Die App bietet folgende Funktionen:
- V1 (multi-channel) trainieren
- V2 trainieren
- Rekonstruktion eines Bildes anhand einer Vorlage aus dem Dateiupload
- Generierung neuer Bilder
"""

from __future__ import annotations

import contextlib
import io
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from bio_vision_hierarchy_rgb_multiv1_temporal import (
    generate,
    reconstruct_image,
    train_v1_multi,
    train_v2,
)


st.set_page_config(page_title="Bio Vision Hierarchie", layout="wide")
st.title("Bio Vision Hierarchie – Training, Rekonstruktion & Generierung")


def run_with_logs(func, args: Namespace) -> str:
    """Führt eine der CLI-Funktionen aus und sammelt stdout für die Anzeige."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        func(args)
    return buffer.getvalue()


def write_uploaded_file(uploaded_file) -> Path | None:
    if uploaded_file is None:
        return None
    suffix = Path(uploaded_file.name).suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return Path(tmp.name)


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def show_logs(logs: str) -> None:
    st.text_area("Protokoll", logs, height=200)


sidebar_mode = st.sidebar.radio(
    "Modus wählen",
    (
        "V1 trainieren",
        "V2 trainieren",
        "Rekonstruktion",
        "Generierung",
    ),
)


if sidebar_mode == "V1 trainieren":
    st.header("V1-Training (Y, Cb, Cr)")
    st.write(
        "Für das Training werden RGB-Bilder im Ordner `data/` benötigt."
        " Die Standardparameter entsprechen den CLI-Vorgaben."
    )

    epochs = st.number_input("Epochen", min_value=1, value=8)
    patch = st.number_input("Patchgröße", min_value=4, value=8, step=1)
    y_dict = st.number_input("Wörterbuchgröße Y", min_value=4, value=256, step=4)
    cb_dict = st.number_input("Wörterbuchgröße Cb", min_value=4, value=64, step=4)
    cr_dict = st.number_input("Wörterbuchgröße Cr", min_value=4, value=64, step=4)
    v1_k_y = st.number_input("k-WTA Y", min_value=1, value=8)
    v1_k_cb = st.number_input("k-WTA Cb", min_value=1, value=4)
    v1_k_cr = st.number_input("k-WTA Cr", min_value=1, value=4)
    lr = st.number_input("Lernrate", min_value=0.0001, value=0.5, step=0.05)
    patches = st.number_input("Patches pro Epoche", min_value=100, value=2000, step=100)
    seed = st.number_input("Seed", value=42, step=1)
    max_size = st.number_input("Maximale Bildgröße", min_value=128, value=640, step=64)

    with st.expander("Fortgeschrittene Optionen"):
        zca_eps = st.number_input("ZCA eps (Y)", min_value=1e-6, value=1e-3, step=1e-3, format="%.6f")
        zca_eps_chroma = st.number_input(
            "ZCA eps (Chroma)", min_value=1e-6, value=2e-3, step=1e-3, format="%.6f"
        )
        zca_patches = st.number_input("ZCA-Patches", min_value=1000, value=20000, step=1000)
        beta_y = st.number_input("DNA-Beta Y", min_value=0.0, value=0.5, step=0.1)
        beta_cb = st.number_input("DNA-Beta Cb", min_value=0.0, value=0.3, step=0.1)
        beta_cr = st.number_input("DNA-Beta Cr", min_value=0.0, value=0.3, step=0.1)
        eta = st.number_input("DNA-Lernrate", min_value=0.0, value=0.01, step=0.01)
        tads = st.number_input("Anzahl TADs", min_value=0, value=4, step=1)
        gamma = st.number_input("DNA-Gamma", min_value=0.5, value=1.2, step=0.1)
        tad_boost = st.number_input("TAD-Boost", min_value=1.0, value=1.5, step=0.1)
        methyl_lr = st.number_input("Methyl-LR", min_value=0.0, value=0.01, step=0.01)
        methyl_decay = st.number_input("Methyl-Decay", min_value=0.0, value=0.001, step=0.001, format="%.6f")
        tau = st.number_input("Tau", min_value=0.0, value=0.3, step=0.05)
        evap = st.number_input("Pheromon-Evap", min_value=0.0, value=0.05, step=0.01)
        deposit = st.number_input("Pheromon-Deposit", min_value=0.0, value=0.5, step=0.05)
        phi = st.number_input("Phi (Topologie/Pheromon-Mix)", min_value=0.0, value=0.5, step=0.05)
        viz = st.checkbox("Zwischenstände der Wörterbücher speichern", value=False)
        lr_y_override = st.checkbox("Individuelle Lernrate für Y")
        lr_cb_override = st.checkbox("Individuelle Lernrate für Cb")
        lr_cr_override = st.checkbox("Individuelle Lernrate für Cr")
        lr_y = st.number_input("LR Y", min_value=0.0001, value=lr, step=0.05) if lr_y_override else None
        lr_cb = (
            st.number_input("LR Cb", min_value=0.0001, value=lr, step=0.05) if lr_cb_override else None
        )
        lr_cr = (
            st.number_input("LR Cr", min_value=0.0001, value=lr, step=0.05) if lr_cr_override else None
        )
        use_dna = st.checkbox("DNA-Topologie verwenden", value=True)
        use_methyl = st.checkbox("Methyl-Netz verwenden", value=True)
        use_phero = st.checkbox("Pheromon-Netz verwenden", value=True)

    if st.button("V1 trainieren"):
        args = Namespace(
            epochs=int(epochs),
            patch=int(patch),
            y_dict=int(y_dict),
            cb_dict=int(cb_dict),
            cr_dict=int(cr_dict),
            v1_k_y=int(v1_k_y),
            v1_k_cb=int(v1_k_cb),
            v1_k_cr=int(v1_k_cr),
            lr=float(lr),
            lr_y=lr_y,
            lr_cb=lr_cb,
            lr_cr=lr_cr,
            patches=int(patches),
            seed=int(seed),
            max_size=int(max_size),
            zca_eps=float(zca_eps),
            zca_eps_chroma=float(zca_eps_chroma),
            zca_patches=int(zca_patches),
            no_dna=not use_dna,
            no_methyl=not use_methyl,
            no_phero=not use_phero,
            beta_y=float(beta_y),
            beta_cb=float(beta_cb),
            beta_cr=float(beta_cr),
            eta=float(eta),
            tads=int(tads),
            gamma=float(gamma),
            tad_boost=float(tad_boost),
            methyl_lr=float(methyl_lr),
            methyl_decay=float(methyl_decay),
            tau=float(tau),
            evap=float(evap),
            deposit=float(deposit),
            phi=float(phi),
            viz=bool(viz),
        )
        with st.spinner("Training läuft..."):
            logs = run_with_logs(train_v1_multi, args)
        show_logs(logs)

elif sidebar_mode == "V2 trainieren":
    st.header("V2-Training")
    st.write("Voraussetzung: trainierte V1-Modelle (mindestens Y). Bilder erwartet im Ordner `data/`.")

    s1_patch = st.number_input("V1 Patchgröße", min_value=4, value=8, step=1)
    s1_stride = st.number_input("V1 Stride", min_value=1, value=4, step=1)
    v2_patch = st.number_input("V2 Patchgröße", min_value=1, value=4, step=1)
    dict_size = st.number_input("V2 Wörterbuchgröße", min_value=4, value=256, step=4)
    k = st.number_input("k-WTA V2", min_value=1, value=8)
    lr = st.number_input("Lernrate V2", min_value=0.0001, value=0.5, step=0.05)
    epochs = st.number_input("Epochen", min_value=1, value=6)
    patches = st.number_input("Patches pro Epoche", min_value=100, value=4000, step=100)
    seed = st.number_input("Seed", value=123, step=1)
    max_size = st.number_input("Maximale Bildgröße", min_value=128, value=640, step=64)
    v1_k_y = st.number_input("k-WTA V1 (Y)", min_value=1, value=8)
    beta_y = st.number_input("DNA-Beta V1 (Y)", min_value=0.0, value=0.5, step=0.1)

    with st.expander("Fortgeschrittene Optionen"):
        beta_v2 = st.number_input("DNA-Beta V2", min_value=0.0, value=0.5, step=0.1)
        eta = st.number_input("DNA-Lernrate", min_value=0.0, value=0.01, step=0.01)
        tads = st.number_input("Anzahl TADs", min_value=0, value=4, step=1)
        gamma = st.number_input("DNA-Gamma", min_value=0.5, value=1.2, step=0.1)
        tad_boost = st.number_input("TAD-Boost", min_value=1.0, value=1.5, step=0.1)
        methyl_lr = st.number_input("Methyl-LR", min_value=0.0, value=0.01, step=0.01)
        methyl_decay = st.number_input("Methyl-Decay", min_value=0.0, value=0.001, step=0.001, format="%.6f")
        tau = st.number_input("Tau", min_value=0.0, value=0.3, step=0.05)
        evap = st.number_input("Pheromon-Evap", min_value=0.0, value=0.05, step=0.01)
        deposit = st.number_input("Pheromon-Deposit", min_value=0.0, value=0.5, step=0.05)
        phi = st.number_input("Phi", min_value=0.0, value=0.5, step=0.05)
        use_dna = st.checkbox("DNA-Topologie verwenden", value=True)
        use_methyl = st.checkbox("Methyl-Netz verwenden", value=True)
        use_phero = st.checkbox("Pheromon-Netz verwenden", value=True)

    if st.button("V2 trainieren"):
        args = Namespace(
            s1_patch=int(s1_patch),
            s1_stride=int(s1_stride),
            v2_patch=int(v2_patch),
            dict=int(dict_size),
            k=int(k),
            lr=float(lr),
            epochs=int(epochs),
            patches=int(patches),
            seed=int(seed),
            max_size=int(max_size),
            no_dna=not use_dna,
            no_methyl=not use_methyl,
            no_phero=not use_phero,
            beta_v2=float(beta_v2),
            eta=float(eta),
            tads=int(tads),
            gamma=float(gamma),
            tad_boost=float(tad_boost),
            methyl_lr=float(methyl_lr),
            methyl_decay=float(methyl_decay),
            tau=float(tau),
            evap=float(evap),
            deposit=float(deposit),
            phi=float(phi),
            v1_k_y=int(v1_k_y),
            beta_y=float(beta_y),
        )
        with st.spinner("V2-Training läuft..."):
            logs = run_with_logs(train_v2, args)
        show_logs(logs)

elif sidebar_mode == "Rekonstruktion":
    st.header("Bild rekonstruieren")
    uploaded = st.file_uploader("Vorlage wählen", type=["png", "jpg", "jpeg", "bmp"])
    patch = st.number_input("Patchgröße", min_value=4, value=8, step=1)
    stride = st.number_input("Stride (Y)", min_value=1, value=4, step=1)
    stride_chroma = st.number_input("Stride (Chroma)", min_value=1, value=8, step=1)
    v1_k_y = st.number_input("k-WTA Y", min_value=1, value=8)
    v1_k_cb = st.number_input("k-WTA Cb", min_value=1, value=4)
    v1_k_cr = st.number_input("k-WTA Cr", min_value=1, value=4)
    beta_y = st.number_input("DNA-Beta Y", min_value=0.0, value=0.5, step=0.1)
    beta_cb = st.number_input("DNA-Beta Cb", min_value=0.0, value=0.3, step=0.1)
    beta_cr = st.number_input("DNA-Beta Cr", min_value=0.0, value=0.3, step=0.1)
    window = st.selectbox("Fenster", ["hann", "box"], index=0)
    tp_len = st.number_input("Temporal-Pooling Länge", min_value=1, value=1, step=1)
    tp_mode = st.selectbox("Temporal-Pooling Modus", ["max", "avg"], index=0)
    jitter_deg = st.number_input("Jitter Grad", min_value=0.0, value=4.0, step=0.5)
    jitter_px = st.number_input("Jitter Pixel", min_value=0, value=2, step=1)
    seed = st.number_input("Seed", value=7, step=1)

    if st.button("Rekonstruieren", disabled=uploaded is None):
        input_path = write_uploaded_file(uploaded)
        if input_path is None:
            st.error("Bitte zuerst eine Vorlage hochladen.")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_out:
                out_path = Path(tmp_out.name)
            args = Namespace(
                image=input_path,
                patch=int(patch),
                stride=int(stride),
                stride_chroma=int(stride_chroma),
                v1_k_y=int(v1_k_y),
                v1_k_cb=int(v1_k_cb),
                v1_k_cr=int(v1_k_cr),
                beta_y=float(beta_y),
                beta_cb=float(beta_cb),
                beta_cr=float(beta_cr),
                window=window,
                tp_len=int(tp_len),
                tp_mode=tp_mode,
                jitter_deg=float(jitter_deg),
                jitter_px=int(jitter_px),
                seed=int(seed),
                out=str(out_path),
            )
            with st.spinner("Rekonstruktion läuft..."):
                logs = run_with_logs(reconstruct_image, args)
            show_logs(logs)
            rec_img = read_image(out_path)
            st.image(rec_img, caption="Rekonstruiertes Bild", use_column_width=True)
            st.download_button(
                "Rekonstruktion herunterladen",
                data=out_path.read_bytes(),
                file_name="reconstruct.png",
                mime="image/png",
            )

elif sidebar_mode == "Generierung":
    st.header("Bild generieren")
    n = st.number_input("Rastergröße n", min_value=1, value=6, step=1)
    patch = st.number_input("Patchgröße (V1)", min_value=4, value=8, step=1)
    v1_k_y = st.number_input("k-WTA V1", min_value=1, value=8)
    v2_k = st.number_input("k-WTA V2", min_value=1, value=8)
    alpha = st.number_input("Aktivierungsstärke", min_value=0.0, value=1.0, step=0.1)
    seed = st.number_input("Seed", value=777, step=1)
    phi = st.number_input("Phi", min_value=0.0, value=0.5, step=0.05)
    beta_y = st.number_input("DNA-Beta V1", min_value=0.0, value=0.5, step=0.1)
    beta_v2 = st.number_input("DNA-Beta V2", min_value=0.0, value=0.5, step=0.1)

    if st.button("Generieren"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_out:
            out_path = Path(tmp_out.name)
        args = Namespace(
            n=int(n),
            patch=int(patch),
            v1_k_y=int(v1_k_y),
            v2_k=int(v2_k),
            alpha=float(alpha),
            seed=int(seed),
            phi=float(phi),
            beta_y=float(beta_y),
            beta_v2=float(beta_v2),
            out=str(out_path),
        )
        with st.spinner("Generierung läuft..."):
            logs = run_with_logs(generate, args)
        show_logs(logs)
        gen_img = read_image(out_path)
        st.image(gen_img, caption="Generiertes Bild", use_column_width=True)
        st.download_button(
            "Bild herunterladen",
            data=out_path.read_bytes(),
            file_name="synth.png",
            mime="image/png",
        )
