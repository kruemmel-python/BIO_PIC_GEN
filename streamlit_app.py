"""Streamlit UI für die hierarchischen Bio-Vision-Modelle."""
from __future__ import annotations

import io
import json
import tempfile
from argparse import Namespace
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import traceback

import streamlit as st
from PIL import Image
import numpy as np

from bio_vision_hierarchy_rgb_multiv1_temporal import (
    generate,
    reconstruct_image,
    train_v1_multi,
    train_v2,
)

st.set_page_config(page_title="Bio Vision Hierarchy", layout="wide")
st.title("Bio Vision Hierarchy – Interaktive Steuerung")
st.write(
    "Verwalte Training (V1/V2), Rekonstruktion und Generierung der hierarchischen Bio-Vision-Modelle direkt im Browser."
)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


PROFILE_DIR = Path(".profiles")


def _profile_file(kind: str) -> Path:
    return PROFILE_DIR / f"{kind}_profiles.json"


def _load_profiles(kind: str) -> dict[str, dict]:
    path = _profile_file(kind)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        st.warning(f"Profile für {kind} konnten nicht geladen werden (beschädigte Datei?).")
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}


def _save_profiles(kind: str, profiles: dict[str, dict]) -> None:
    PROFILE_DIR.mkdir(exist_ok=True)
    path = _profile_file(kind)
    path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")


def _ensure_defaults(kind: str, defaults: dict[str, object]) -> None:
    for key, value in defaults.items():
        state_key = f"{kind}_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = value


def _current_settings(kind: str, defaults: dict[str, object]) -> dict[str, object]:
    settings: dict[str, object] = {}
    for key, default in defaults.items():
        state_key = f"{kind}_{key}"
        settings[key] = st.session_state.get(state_key, default)
    return settings


def _apply_profile(kind: str, defaults: dict[str, object], profiles: dict[str, dict], name: str) -> None:
    data = defaults if name == "Standard" else profiles.get(name)
    if data is None:
        st.warning(f"Profil '{name}' nicht gefunden.")
        return
    for key, default in defaults.items():
        state_key = f"{kind}_{key}"
        st.session_state[state_key] = data.get(key, default)


def _apply_profile_mapping(
    *,
    profiles: dict[str, dict],
    defaults: dict[str, object],
    profile_name: str,
    mapping: dict[str, str],
) -> dict[str, object] | None:
    """Überträgt Werte eines Profils auf andere Session-State-Keys."""

    data = defaults if profile_name == "Standard" else profiles.get(profile_name)
    if data is None:
        return None
    for source_key, target_state in mapping.items():
        if source_key in data:
            st.session_state[target_state] = data[source_key]
    return data


def _render_profile_controls(kind: str, defaults: dict[str, object], *, title: str) -> None:
    _ensure_defaults(kind, defaults)
    profiles = _load_profiles(kind)

    select_state_key = f"{kind}_profile_select"
    options = ["Standard"] + sorted(name for name in profiles if name != "Standard")
    current = st.session_state.get(select_state_key, "Standard")
    if current not in options:
        current = "Standard"

    selected = st.selectbox(
        f"Profil auswählen ({title})", options, index=options.index(current)
    )
    st.session_state[select_state_key] = selected

    new_name = st.text_input(
        "Profil speichern als", key=f"{kind}_profile_save_as", placeholder="Name eingeben"
    ).strip()

    col_load, col_save, col_delete = st.columns(3)

    if col_load.button("Profil laden", key=f"{kind}_profile_load"):
        _apply_profile(kind, defaults, profiles, selected)
        st.success(f"Profil '{selected}' geladen.")

    if col_save.button("Profil speichern/aktualisieren", key=f"{kind}_profile_save"):
        target = new_name or selected
        if not target:
            st.warning("Bitte einen Profilnamen angeben.")
        else:
            profiles[target] = _current_settings(kind, defaults)
            _save_profiles(kind, profiles)
            st.session_state[select_state_key] = target
            selected = target
            st.success(f"Profil '{target}' gespeichert.")

    if col_delete.button("Profil löschen", key=f"{kind}_profile_delete"):
        if selected == "Standard":
            st.warning("Das Standardprofil kann nicht gelöscht werden.")
        elif selected not in profiles:
            st.warning(f"Profil '{selected}' nicht gefunden.")
        else:
            profiles.pop(selected, None)
            _save_profiles(kind, profiles)
            st.session_state[select_state_key] = "Standard"
            selected = "Standard"
            st.success(f"Profil '{selected}' gelöscht.")


V1_DEFAULTS: dict[str, object] = {
    "data_dir": "data/v1",
    "epochs": 8,
    "patch": 8,
    "y_dict": 256,
    "cb_dict": 64,
    "cr_dict": 64,
    "k_y": 8,
    "k_cb": 4,
    "k_cr": 4,
    "lr": 0.5,
    "patches": 2000,
    "seed": 42,
    "max_size": 640,
    "zca_patches": 20000,
    "zca_eps": 1e-3,
    "zca_eps_chroma": 2e-3,
    "beta_y": 0.5,
    "beta_cb": 0.3,
    "beta_cr": 0.3,
    "eta": 0.01,
    "tads": 4,
    "gamma": 1.2,
    "tad_boost": 1.5,
    "methyl_lr": 0.01,
    "methyl_decay": 0.001,
    "tau": 0.3,
    "evap": 0.05,
    "deposit": 0.5,
    "phi": 0.5,
    "use_dna": True,
    "use_methyl": True,
    "use_phero": True,
    "viz": False,
}


V2_DEFAULTS: dict[str, object] = {
    "data_dir": "data/v2",
    "s1_patch": 8,
    "s1_stride": 4,
    "v2_patch": 4,
    "dict_size": 256,
    "k": 8,
    "lr": 0.5,
    "epochs": 6,
    "patches": 4000,
    "seed": 123,
    "max_size": 640,
    "beta_v2": 0.5,
    "beta_y": 0.5,
    "eta": 0.01,
    "tads": 4,
    "gamma": 1.2,
    "tad_boost": 1.5,
    "methyl_lr": 0.01,
    "methyl_decay": 0.001,
    "tau": 0.3,
    "evap": 0.05,
    "deposit": 0.5,
    "phi": 0.5,
    "v1_k_y": 8,
    "use_dna": True,
    "use_methyl": True,
    "use_phero": True,
}


REC_DEFAULTS: dict[str, object] = {
    "patch": 8,
    "stride": 4,
    "stride_chroma": 4,
    "v1_k_y": 8,
    "v1_k_cb": 4,
    "v1_k_cr": 4,
    "beta_y": 0.5,
    "beta_cb": 0.3,
    "beta_cr": 0.3,
    "window": "hann",
    "tp_len": 1,
    "tp_mode": "max",
    "jitter_deg": 4.0,
    "jitter_px": 2,
    "seed": 7,
    "anti_grid": True,
}


GEN_DEFAULTS: dict[str, object] = {
    "n": 6,
    "patch": 8,
    "v1k": 8,
    "v2k": 8,
    "alpha": 1.0,
    "seed": 777,
    "phi": 0.5,
    "beta_y": 0.5,
    "beta_v2": 0.5,
    "anti_grid": True,
    "profile_v1": "Standard",
    "profile_v2": "Standard",
}


def run_with_logs(fn, args: Namespace) -> tuple[str, str, bool]:
    """Führt eine Funktion aus und sammelt stdout/stderr + Fehlerstatus."""

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    success = True

    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        try:
            fn(args)
        except Exception:  # noqa: BLE001 - wir wollen Tracebacks loggen
            success = False
            traceback.print_exc()

    stdout = stdout_buf.getvalue()
    stderr = stderr_buf.getvalue()
    return stdout, stderr, success


def ensure_log_state(key: str) -> None:
    if key not in st.session_state:
        st.session_state[key] = {"stdout": "", "stderr": "", "success": None}


def update_log_state(key: str, stdout: str, stderr: str, success: bool) -> None:
    ensure_log_state(key)
    st.session_state[key].update({"stdout": stdout, "stderr": stderr, "success": success})


def render_logs(key: str, stdout_label: str, stderr_label: str) -> None:
    logs = st.session_state.get(key)
    if not logs:
        return

    if logs.get("stdout"):
        st.text_area(stdout_label, logs["stdout"], height=240, key=f"{key}_stdout")
    if logs.get("stderr"):
        st.text_area(stderr_label, logs["stderr"], height=240, key=f"{key}_stderr")


def warn_if_empty(data_dir: str, *, context: str) -> None:
    folder = Path(data_dir)
    if not folder.exists():
        st.warning(f"{context}: Ordner {folder} existiert nicht.")
        return

    files = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if not files:
        st.warning(f"{context}: Keine Bilddateien in {folder} gefunden.")


def load_optional_image(path: Path) -> Image.Image | None:
    if not path.exists():
        return None
    try:
        img = Image.open(path)
        return img.copy()
    except Exception:
        return None


def render_training_v1() -> None:
    st.subheader("V1 Training (Y / Cb / Cr)")
    _render_profile_controls("v1", V1_DEFAULTS, title="V1 Training")
    data_dir = st.text_input("Trainingsordner", value=st.session_state["v1_data_dir"], key="v1_data_dir")
    st.caption("Hinweis: Bitte lege V1-Trainingsbilder in einem eigenen Ordner (z. B. data/v1) ab.")
    warn_if_empty(data_dir, context="V1 Training")

    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input(
            "Epochen",
            min_value=1,
            max_value=100,
            value=st.session_state["v1_epochs"],
            key="v1_epochs",
        )
        patch = st.number_input(
            "Patch-Größe",
            min_value=4,
            max_value=32,
            value=st.session_state["v1_patch"],
            key="v1_patch",
        )
        k_y = st.number_input(
            "k-WTA Y",
            min_value=1,
            max_value=64,
            value=st.session_state["v1_k_y"],
            key="v1_k_y",
        )
        k_cb = st.number_input(
            "k-WTA Cb",
            min_value=1,
            max_value=64,
            value=st.session_state["v1_k_cb"],
            key="v1_k_cb",
        )
    with col2:
        y_dict = st.number_input(
            "Wörterbuchgröße Y",
            min_value=16,
            max_value=2048,
            value=st.session_state["v1_y_dict"],
            key="v1_y_dict",
        )
        cb_dict = st.number_input(
            "Wörterbuchgröße Cb",
            min_value=8,
            max_value=1024,
            value=st.session_state["v1_cb_dict"],
            key="v1_cb_dict",
        )
        cr_dict = st.number_input(
            "Wörterbuchgröße Cr",
            min_value=8,
            max_value=1024,
            value=st.session_state["v1_cr_dict"],
            key="v1_cr_dict",
        )
        k_cr = st.number_input(
            "k-WTA Cr",
            min_value=1,
            max_value=64,
            value=st.session_state["v1_k_cr"],
            key="v1_k_cr",
        )
    with col3:
        lr = st.number_input(
            "Lernrate",
            min_value=0.0001,
            max_value=2.0,
            value=float(st.session_state["v1_lr"]),
            step=0.05,
            key="v1_lr",
        )
        patches = st.number_input(
            "Patches pro Epoche",
            min_value=100,
            max_value=100000,
            value=st.session_state["v1_patches"],
            step=100,
            key="v1_patches",
        )
        seed = st.number_input(
            "Seed",
            min_value=0,
            max_value=1_000_000,
            value=st.session_state["v1_seed"],
            key="v1_seed",
        )

    with st.expander("Erweiterte Optionen"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            max_size = st.number_input(
                "Max. Bildgröße",
                min_value=64,
                max_value=2048,
                value=st.session_state["v1_max_size"],
                step=32,
                key="v1_max_size",
            )
            zca_patches = st.number_input(
                "ZCA-Patches",
                min_value=1000,
                max_value=200000,
                value=st.session_state["v1_zca_patches"],
                step=1000,
                key="v1_zca_patches",
            )
            zca_eps = st.number_input(
                "ZCA eps Y",
                min_value=1e-5,
                max_value=1e-1,
                value=float(st.session_state["v1_zca_eps"]),
                format="%.5f",
                key="v1_zca_eps",
            )
        with col_b:
            zca_eps_chroma = st.number_input(
                "ZCA eps Chrominanz",
                min_value=1e-5,
                max_value=1e-1,
                value=float(st.session_state["v1_zca_eps_chroma"]),
                format="%.5f",
                key="v1_zca_eps_chroma",
            )
            beta_y = st.number_input(
                "Topologie-Beta Y",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state["v1_beta_y"]),
                step=0.05,
                key="v1_beta_y",
            )
            beta_cb = st.number_input(
                "Topologie-Beta Cb",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state["v1_beta_cb"]),
                step=0.05,
                key="v1_beta_cb",
            )
        with col_c:
            beta_cr = st.number_input(
                "Topologie-Beta Cr",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state["v1_beta_cr"]),
                step=0.05,
                key="v1_beta_cr",
            )
            eta = st.number_input(
                "DNA Eta",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v1_eta"]),
                step=0.01,
                key="v1_eta",
            )
            phi = st.number_input(
                "Phi (DNA/Pheromon)",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v1_phi"]),
                step=0.05,
                key="v1_phi",
            )

        col_d, col_e, col_f = st.columns(3)
        with col_d:
            tads = st.number_input(
                "TADs",
                min_value=0,
                max_value=32,
                value=st.session_state["v1_tads"],
                key="v1_tads",
            )
            gamma = st.number_input(
                "Gamma",
                min_value=0.5,
                max_value=3.0,
                value=float(st.session_state["v1_gamma"]),
                step=0.1,
                key="v1_gamma",
            )
            tad_boost = st.number_input(
                "TAD-Boost",
                min_value=1.0,
                max_value=4.0,
                value=float(st.session_state["v1_tad_boost"]),
                step=0.1,
                key="v1_tad_boost",
            )
        with col_e:
            methyl_lr = st.number_input(
                "Methyl LR",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v1_methyl_lr"]),
                step=0.01,
                key="v1_methyl_lr",
            )
            methyl_decay = st.number_input(
                "Methyl Decay",
                min_value=0.0,
                max_value=0.1,
                value=float(st.session_state["v1_methyl_decay"]),
                step=0.001,
                key="v1_methyl_decay",
            )
            tau = st.number_input(
                "Methyl Tau",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v1_tau"]),
                step=0.05,
                key="v1_tau",
            )
        with col_f:
            evap = st.number_input(
                "Pheromon-Evap",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v1_evap"]),
                step=0.01,
                key="v1_evap",
            )
            deposit = st.number_input(
                "Pheromon-Deposit",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state["v1_deposit"]),
                step=0.05,
                key="v1_deposit",
            )
            viz = st.checkbox(
                "Zwischenvisualisierungen speichern",
                value=bool(st.session_state["v1_viz"]),
                key="v1_viz",
            )

        col_flags = st.columns(3)
        use_dna = col_flags[0].checkbox(
            "DNA aktiv", value=bool(st.session_state["v1_use_dna"]), key="v1_use_dna"
        )
        use_methyl = col_flags[1].checkbox(
            "Methyl aktiv", value=bool(st.session_state["v1_use_methyl"]), key="v1_use_methyl"
        )
        use_phero = col_flags[2].checkbox(
            "Pheromon aktiv", value=bool(st.session_state["v1_use_phero"]), key="v1_use_phero"
        )

    if st.button("V1 Training starten", type="primary"):
        args = Namespace(
            epochs=int(epochs),
            patch=int(patch),
            y_dict=int(y_dict),
            cb_dict=int(cb_dict),
            cr_dict=int(cr_dict),
            v1_k_y=int(k_y),
            v1_k_cb=int(k_cb),
            v1_k_cr=int(k_cr),
            lr=float(lr),
            lr_y=None,
            lr_cb=None,
            lr_cr=None,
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
            data_dir=data_dir,
        )
        with st.status("Training läuft …", expanded=True) as status:
            status.write(f"Lade Daten aus {data_dir} …")
            stdout, stderr, success = run_with_logs(train_v1_multi, args)
            label = "V1 Training abgeschlossen" if success else "V1 Training fehlgeschlagen"
            status.update(label=label, state="complete" if success else "error")
        update_log_state("v1_logs", stdout, stderr, success)

    logs = st.session_state.get("v1_logs")
    if logs:
        if logs.get("success") is True:
            st.success("V1 Training abgeschlossen.")
        elif logs.get("success") is False:
            st.error("V1 Training fehlgeschlagen. Details siehe Logs.")
    render_logs("v1_logs", "stdout (V1 Training)", "stderr (V1 Training)")


def render_training_v2() -> None:
    st.subheader("V2 Training")
    _render_profile_controls("v2", V2_DEFAULTS, title="V2 Training")
    data_dir = st.text_input(
        "Trainingsordner (V2)", value=st.session_state["v2_data_dir"], key="v2_data_dir"
    )
    st.caption("Hinweis: Nutze einen separaten Ordner für V2-Trainingsbilder (z. B. data/v2).")
    warn_if_empty(data_dir, context="V2 Training")

    col1, col2, col3 = st.columns(3)
    with col1:
        s1_patch = st.number_input(
            "S1 Patch",
            min_value=4,
            max_value=32,
            value=st.session_state["v2_s1_patch"],
            key="v2_s1_patch",
        )
        s1_stride = st.number_input(
            "S1 Stride",
            min_value=1,
            max_value=16,
            value=st.session_state["v2_s1_stride"],
            key="v2_s1_stride",
        )
        v2_patch = st.number_input(
            "V2 Patch",
            min_value=1,
            max_value=16,
            value=st.session_state["v2_v2_patch"],
            key="v2_v2_patch",
        )
    with col2:
        dict_size = st.number_input(
            "V2 Wörterbuchgröße",
            min_value=16,
            max_value=2048,
            value=st.session_state["v2_dict_size"],
            key="v2_dict_size",
        )
        k = st.number_input(
            "k-WTA",
            min_value=1,
            max_value=128,
            value=st.session_state["v2_k"],
            key="v2_k",
        )
        lr = st.number_input(
            "Lernrate",
            min_value=0.0001,
            max_value=2.0,
            value=float(st.session_state["v2_lr"]),
            step=0.05,
            key="v2_lr",
        )
    with col3:
        epochs = st.number_input(
            "Epochen",
            min_value=1,
            max_value=200,
            value=st.session_state["v2_epochs"],
            key="v2_epochs",
        )
        patches = st.number_input(
            "Patches pro Epoche",
            min_value=100,
            max_value=200000,
            value=st.session_state["v2_patches"],
            step=100,
            key="v2_patches",
        )
        seed = st.number_input(
            "Seed",
            min_value=0,
            max_value=1_000_000,
            value=st.session_state["v2_seed"],
            key="v2_seed",
        )

    with st.expander("Erweiterte Optionen V2"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            max_size = st.number_input(
                "Max. Bildgröße",
                min_value=64,
                max_value=2048,
                value=st.session_state["v2_max_size"],
                step=32,
                key="v2_max_size",
            )
            beta_v2 = st.number_input(
                "Topologie-Beta V2",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state["v2_beta_v2"]),
                step=0.05,
                key="v2_beta_v2",
            )
            beta_y = st.number_input(
                "Beta V1 beim Decoding",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state["v2_beta_y"]),
                step=0.05,
                key="v2_beta_y",
            )
        with col_b:
            eta = st.number_input(
                "DNA Eta",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v2_eta"]),
                step=0.01,
                key="v2_eta",
            )
            tads = st.number_input(
                "TADs",
                min_value=0,
                max_value=32,
                value=st.session_state["v2_tads"],
                key="v2_tads",
            )
            gamma = st.number_input(
                "Gamma",
                min_value=0.5,
                max_value=3.0,
                value=float(st.session_state["v2_gamma"]),
                step=0.1,
                key="v2_gamma",
            )
        with col_c:
            tad_boost = st.number_input(
                "TAD-Boost",
                min_value=1.0,
                max_value=4.0,
                value=float(st.session_state["v2_tad_boost"]),
                step=0.1,
                key="v2_tad_boost",
            )
            methyl_lr = st.number_input(
                "Methyl LR",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v2_methyl_lr"]),
                step=0.01,
                key="v2_methyl_lr",
            )
            methyl_decay = st.number_input(
                "Methyl Decay",
                min_value=0.0,
                max_value=0.1,
                value=float(st.session_state["v2_methyl_decay"]),
                step=0.001,
                key="v2_methyl_decay",
            )

        col_d, col_e, col_f = st.columns(3)
        with col_d:
            tau = st.number_input(
                "Methyl Tau",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v2_tau"]),
                step=0.05,
                key="v2_tau",
            )
            evap = st.number_input(
                "Pheromon-Evap",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v2_evap"]),
                step=0.01,
                key="v2_evap",
            )
        with col_e:
            deposit = st.number_input(
                "Pheromon-Deposit",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state["v2_deposit"]),
                step=0.05,
                key="v2_deposit",
            )
            phi = st.number_input(
                "Phi",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["v2_phi"]),
                step=0.05,
                key="v2_phi",
            )
        with col_f:
            v1_k_y = st.number_input(
                "k-WTA V1 (zum Laden)",
                min_value=1,
                max_value=64,
                value=st.session_state["v2_v1_k_y"],
                key="v2_v1_k_y",
            )
            use_dna = st.checkbox(
                "DNA aktiv", value=bool(st.session_state["v2_use_dna"]), key="v2_use_dna"
            )
            use_methyl = st.checkbox(
                "Methyl aktiv", value=bool(st.session_state["v2_use_methyl"]), key="v2_use_methyl"
            )
            use_phero = st.checkbox(
                "Pheromon aktiv", value=bool(st.session_state["v2_use_phero"]), key="v2_use_phero"
            )

    if st.button("V2 Training starten", type="primary"):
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
            data_dir=data_dir,
        )
        with st.status("Training läuft …", expanded=True) as status:
            status.write(f"Lade Daten aus {data_dir} …")
            stdout, stderr, success = run_with_logs(train_v2, args)
            label = "V2 Training abgeschlossen" if success else "V2 Training fehlgeschlagen"
            status.update(label=label, state="complete" if success else "error")
        update_log_state("v2_logs", stdout, stderr, success)

    logs = st.session_state.get("v2_logs")
    if logs:
        if logs.get("success") is True:
            st.success("V2 Training abgeschlossen.")
        elif logs.get("success") is False:
            st.error("V2 Training fehlgeschlagen. Details siehe Logs.")
    render_logs("v2_logs", "stdout (V2 Training)", "stderr (V2 Training)")


def render_reconstruction() -> None:
    st.subheader("Rekonstruktion aus Vorlage")
    _render_profile_controls("rec", REC_DEFAULTS, title="Rekonstruktion")
    uploaded = st.file_uploader("Vorlagenbild auswählen", type=["png", "jpg", "jpeg", "bmp"])

    col1, col2, col3 = st.columns(3)
    with col1:
        patch = st.number_input(
            "Patch",
            min_value=4,
            max_value=32,
            value=st.session_state["rec_patch"],
            key="rec_patch",
        )
        stride = st.number_input(
            "Stride Y",
            min_value=1,
            max_value=16,
            value=st.session_state["rec_stride"],
            key="rec_stride",
        )
        stride_chroma = st.number_input(
            "Stride Chrominanz",
            min_value=1,
            max_value=32,
            value=st.session_state["rec_stride_chroma"],
            key="rec_stride_chroma",
        )
    with col2:
        v1_k_y = st.number_input(
            "k-WTA Y",
            min_value=1,
            max_value=64,
            value=st.session_state["rec_v1_k_y"],
            key="rec_v1_k_y",
        )
        v1_k_cb = st.number_input(
            "k-WTA Cb",
            min_value=1,
            max_value=64,
            value=st.session_state["rec_v1_k_cb"],
            key="rec_v1_k_cb",
        )
        v1_k_cr = st.number_input(
            "k-WTA Cr",
            min_value=1,
            max_value=64,
            value=st.session_state["rec_v1_k_cr"],
            key="rec_v1_k_cr",
        )
    with col3:
        beta_y = st.number_input(
            "Beta Y",
            min_value=0.0,
            max_value=2.0,
            value=float(st.session_state["rec_beta_y"]),
            step=0.05,
            key="rec_beta_y",
        )
        beta_cb = st.number_input(
            "Beta Cb",
            min_value=0.0,
            max_value=2.0,
            value=float(st.session_state["rec_beta_cb"]),
            step=0.05,
            key="rec_beta_cb",
        )
        beta_cr = st.number_input(
            "Beta Cr",
            min_value=0.0,
            max_value=2.0,
            value=float(st.session_state["rec_beta_cr"]),
            step=0.05,
            key="rec_beta_cr",
        )

    col4, col5, col6 = st.columns(3)
    window_options = ["hann", "box"]
    current_window = st.session_state.get("rec_window", REC_DEFAULTS["window"])
    if current_window not in window_options:
        window_options.insert(0, current_window)
    with col4:
        window = st.selectbox(
            "Fenster",
            window_options,
            index=window_options.index(current_window),
            key="rec_window",
        )
        tp_len = st.number_input(
            "Temporal-Pooling Länge",
            min_value=1,
            max_value=11,
            value=st.session_state["rec_tp_len"],
            key="rec_tp_len",
        )
    tp_mode_options = ["max", "avg"]
    current_tp_mode = st.session_state.get("rec_tp_mode", REC_DEFAULTS["tp_mode"])
    if current_tp_mode not in tp_mode_options:
        tp_mode_options.insert(0, current_tp_mode)
    with col5:
        tp_mode = st.selectbox(
            "Pooling-Modus",
            tp_mode_options,
            index=tp_mode_options.index(current_tp_mode),
            key="rec_tp_mode",
        )
        jitter_deg = st.number_input(
            "Jitter Grad",
            min_value=0.0,
            max_value=45.0,
            value=float(st.session_state["rec_jitter_deg"]),
            step=0.5,
            key="rec_jitter_deg",
        )
    with col6:
        jitter_px = st.number_input(
            "Jitter Pixel",
            min_value=0,
            max_value=10,
            value=st.session_state["rec_jitter_px"],
            key="rec_jitter_px",
        )
        seed = st.number_input(
            "Seed",
            min_value=0,
            max_value=1_000_000,
            value=st.session_state["rec_seed"],
            key="rec_seed",
        )
    anti_grid = st.checkbox(
        "Anti-Grid-Filter aktiv",
        value=bool(st.session_state["rec_anti_grid"]),
        key="rec_anti_grid",
    )

    if st.button("Rekonstruktion starten", type="primary"):
        if uploaded is None:
            st.error("Bitte zuerst ein Vorlagenbild hochladen.")
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                input_path = Path(tmpdir) / uploaded.name
                input_path.write_bytes(uploaded.read())
                output_path = Path(tmpdir) / "reconstruct.png"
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
                    out=str(output_path),
                    anti_grid=bool(anti_grid),
                )
                with st.status("Rekonstruktion läuft …", expanded=True) as status:
                    status.write("Starte Pipeline …")
                    stdout, stderr, success = run_with_logs(reconstruct_image, args)
                    label = "Rekonstruktion abgeschlossen" if success else "Rekonstruktion fehlgeschlagen"
                    status.update(label=label, state="complete" if success else "error")
                update_log_state("rec_logs", stdout, stderr, success)
                if output_path.exists():
                    rec_img = Image.open(output_path).copy()
                    st.image(rec_img, caption="Rekonstruktion", use_column_width=True)
                    buf = io.BytesIO()
                    rec_img.save(buf, format="PNG")
                    st.download_button("Rekonstruktion herunterladen", buf.getvalue(), file_name="reconstruct.png")
                    y_candidates = [
                        output_path.with_name(output_path.stem + suffix)
                        for suffix in ("_y.png", "_Y.png", "_lum.png")
                    ]
                    for candidate in y_candidates:
                        y_img = load_optional_image(candidate)
                        if y_img is None:
                            continue
                        st.image(y_img, caption="Rekonstruktion (Y-Kanal)", use_column_width=True)
                        y_buf = io.BytesIO()
                        y_img.save(y_buf, format="PNG")
                        st.download_button(
                            f"Y-Rekonstruktion herunterladen ({candidate.name})",
                            y_buf.getvalue(),
                            file_name=candidate.name,
                            key=f"rec_y_dl_{candidate.name}",
                        )
                        break

    logs = st.session_state.get("rec_logs")
    if logs:
        if logs.get("success") is True:
            st.success("Rekonstruktion abgeschlossen.")
        elif logs.get("success") is False:
            st.error("Rekonstruktion fehlgeschlagen. Details siehe Logs.")
    render_logs("rec_logs", "stdout (Rekonstruktion)", "stderr (Rekonstruktion)")

def render_generation() -> None:
    st.subheader("Generierung")
    _ensure_defaults("gen", GEN_DEFAULTS)

    meta_path = Path("v2_meta.npz")
    meta_data: dict[str, np.ndarray] = {}
    snapshot_dir: Path | None = None

    def _meta_scalar(value: object) -> object:
        if isinstance(value, np.ndarray):
            if value.shape == ():
                return value.item()
            return value.reshape(-1)[0]
        return value

    if meta_path.exists():
        try:
            with np.load(meta_path, allow_pickle=False) as meta_npz:
                meta_data = {k: meta_npz[k] for k in meta_npz.files}
            if "v1_snapshot" in meta_data:
                raw = _meta_scalar(meta_data["v1_snapshot"])
                snapshot_dir = Path(str(raw))
        except Exception as exc:  # noqa: BLE001 - nur UI-Hinweis
            st.warning(f"V2-Metadaten konnten nicht gelesen werden: {exc}")
            meta_data = {}
            snapshot_dir = None

    v1_profiles = _load_profiles("v1")
    v2_profiles = _load_profiles("v2")

    with st.expander("Profile aus Training übernehmen", expanded=False):
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            v1_options = ["Standard"] + sorted(name for name in v1_profiles if name != "Standard")
            current_v1 = st.session_state.get("gen_profile_v1", "Standard")
            if current_v1 not in v1_options:
                current_v1 = "Standard"
                st.session_state["gen_profile_v1"] = "Standard"
            selected_v1 = st.selectbox(
                "V1-Profil", v1_options, index=v1_options.index(current_v1), key="gen_profile_v1"
            )
            st.caption("Übernimmt Patch, k-WTA und Beta aus dem gewählten V1-Profil.")
            if st.button("V1-Profil übernehmen", key="gen_apply_v1_profile"):
                data = _apply_profile_mapping(
                    profiles=v1_profiles,
                    defaults=V1_DEFAULTS,
                    profile_name=selected_v1,
                    mapping={
                        "patch": "gen_patch",
                        "k_y": "gen_v1k",
                        "beta_y": "gen_beta_y",
                    },
                )
                if data is None:
                    st.warning(f"Profil '{selected_v1}' konnte nicht geladen werden.")
                else:
                    st.success(f"V1-Einstellungen aus Profil '{selected_v1}' übernommen.")
        with col_v2:
            v2_options = ["Standard"] + sorted(name for name in v2_profiles if name != "Standard")
            current_v2 = st.session_state.get("gen_profile_v2", "Standard")
            if current_v2 not in v2_options:
                current_v2 = "Standard"
                st.session_state["gen_profile_v2"] = "Standard"
            selected_v2 = st.selectbox(
                "V2-Profil", v2_options, index=v2_options.index(current_v2), key="gen_profile_v2"
            )
            st.caption(
                "Übernimmt k-Werte und Modulationsparameter aus dem gewählten V2-Profil"
                " (inkl. Beta Y, falls gesetzt)."
            )
            if st.button("V2-Profil übernehmen", key="gen_apply_v2_profile"):
                data = _apply_profile_mapping(
                    profiles=v2_profiles,
                    defaults=V2_DEFAULTS,
                    profile_name=selected_v2,
                    mapping={
                        "k": "gen_v2k",
                        "beta_v2": "gen_beta_v2",
                        "phi": "gen_phi",
                        "beta_y": "gen_beta_y",
                        "v1_k_y": "gen_v1k",
                    },
                )
                if data is None:
                    st.warning(f"Profil '{selected_v2}' konnte nicht geladen werden.")
                else:
                    st.success(f"V2-Einstellungen aus Profil '{selected_v2}' übernommen.")

    col1, col2, col3 = st.columns(3)
    with col1:
        n = st.number_input(
            "Patch-Gitter (n x n)",
            min_value=1,
            max_value=32,
            value=int(st.session_state["gen_n"]),
            key="gen_n",
        )
        patch = st.number_input(
            "Patchgröße",
            min_value=4,
            max_value=32,
            value=int(st.session_state["gen_patch"]),
            key="gen_patch",
        )
    with col2:
        v1_k_y = st.number_input(
            "k-WTA V1",
            min_value=1,
            max_value=64,
            value=int(st.session_state["gen_v1k"]),
            key="gen_v1k",
        )
        v2_k = st.number_input(
            "k-WTA V2",
            min_value=1,
            max_value=64,
            value=int(st.session_state["gen_v2k"]),
            key="gen_v2k",
        )
    with col3:
        alpha = st.number_input(
            "Aktivierungs-Skala",
            min_value=0.1,
            max_value=5.0,
            value=float(st.session_state["gen_alpha"]),
            step=0.1,
            key="gen_alpha",
        )
        seed = st.number_input(
            "Seed",
            min_value=0,
            max_value=1_000_000,
            value=int(st.session_state["gen_seed"]),
            key="gen_seed",
        )

    col4, col5 = st.columns(2)
    with col4:
        phi = st.number_input(
            "Phi",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["gen_phi"]),
            step=0.05,
            key="gen_phi",
        )
        beta_y = st.number_input(
            "Beta Y",
            min_value=0.0,
            max_value=2.0,
            value=float(st.session_state["gen_beta_y"]),
            step=0.05,
            key="gen_beta_y",
        )
    with col5:
        beta_v2 = st.number_input(
            "Beta V2",
            min_value=0.0,
            max_value=2.0,
            value=float(st.session_state["gen_beta_v2"]),
            step=0.05,
            key="gen_beta_v2",
        )
    anti_grid = st.checkbox(
        "Anti-Grid-Filter aktiv", value=bool(st.session_state["gen_anti_grid"]), key="gen_anti_grid"
    )

    v1_dict_path = Path("v1_y_dictionary.npy")
    snapshot_in_use = False
    if snapshot_dir is not None:
        candidate = snapshot_dir / "v1_y_dictionary.npy"
        if candidate.exists():
            v1_dict_path = candidate
            snapshot_in_use = True
        else:
            st.warning(
                f"V1-Snapshot für V2 ({candidate}) nicht gefunden. Es wird das aktuelle V1 verwendet."
            )

    actual_patch = None
    actual_atoms = None
    if v1_dict_path.exists():
        try:
            dic = np.load(v1_dict_path, mmap_mode="r")
            feats = int(dic.shape[0])
            actual_atoms = int(dic.shape[1])
            inferred = int(round(float(np.sqrt(feats))))
            if inferred * inferred == feats:
                actual_patch = inferred
            else:
                st.warning(
                    "Patchgröße des V1-Wörterbuchs konnte nicht eindeutig bestimmt werden."
                )
        except Exception as exc:  # noqa: BLE001 - reine UI-Info
            st.warning(f"V1-Wörterbuch konnte nicht gelesen werden: {exc}")
        finally:
            try:
                del dic  # type: ignore[name-defined]
            except Exception:
                pass
    elif snapshot_in_use:
        st.warning(f"V1-Snapshot {v1_dict_path} konnte nicht geladen werden.")

    if snapshot_in_use:
        st.info(f"V2 nutzt einen V1-Snapshot aus '{snapshot_dir}'.")

    meta_m1 = None
    meta_s1_patch = None
    if meta_data:
        try:
            if "m1" in meta_data:
                meta_m1 = int(_meta_scalar(meta_data["m1"]))
        except Exception:
            meta_m1 = None
        try:
            if "s1_patch" in meta_data:
                meta_s1_patch = int(_meta_scalar(meta_data["s1_patch"]))
        except Exception:
            meta_s1_patch = None

    if (
        meta_m1 is not None
        and actual_atoms is not None
        and meta_m1 != actual_atoms
    ):
        st.warning(
            f"V2 erwartet ein V1-Wörterbuch mit {meta_m1} Atomen, aktuell geladen sind {actual_atoms}."
        )

    if meta_s1_patch is not None and actual_patch is not None and meta_s1_patch != actual_patch:
        st.warning(
            f"V2 wurde mit Patchgröße {meta_s1_patch} trainiert, aktuell geladen ist {actual_patch}."
        )

    patch_for_size = int(actual_patch or patch)
    size_line = (
        f"- V1-only Ausgabe: {int(n * patch_for_size)} × {int(n * patch_for_size)} px"
    )
    if actual_patch and actual_patch != int(patch):
        size_line += f" (tatsächliche Patchgröße: {actual_patch})"
    size_info = [size_line]
    v2_exists = Path("v2_dictionary.npy").exists()
    if v2_exists and meta_data:
        try:
            v2_patch_val = int(_meta_scalar(meta_data.get("v2_patch", patch_for_size)))
            s1_patch_val = int(_meta_scalar(meta_data.get("s1_patch", patch_for_size)))
            size_info.append(
                f"- Mit V2: {int(n * v2_patch_val * s1_patch_val)} × {int(n * v2_patch_val * s1_patch_val)} px"
            )
        except Exception as exc:  # noqa: BLE001 - nur Hinweis für UI
            st.warning(f"V2-Metadaten konnten nicht gelesen werden: {exc}")
    info_md = "\n".join(size_info)
    st.markdown(f"**Ausgabegrößen**\n{info_md}")
    if not v2_exists:
        st.warning("v2_dictionary.npy fehlt – es wird automatisch die V1-only-Generierung verwendet.")

    if st.button("Generierung starten", type="primary"):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "synth.png"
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
                out=str(output_path),
                anti_grid=bool(anti_grid),
            )
            with st.status("Generierung läuft …", expanded=True) as status:
                status.write("Bereite Synthese vor …")
                stdout, stderr, success = run_with_logs(generate, args)
                label = "Generierung abgeschlossen" if success else "Generierung fehlgeschlagen"
                status.update(label=label, state="complete" if success else "error")
            update_log_state("gen_logs", stdout, stderr, success)
            if output_path.exists():
                gen_img = Image.open(output_path)
                st.image(gen_img, caption="Generiertes Bild", use_column_width=True)
                buf = io.BytesIO()
                gen_img.save(buf, format="PNG")
                st.download_button("Bild herunterladen", buf.getvalue(), file_name="synth.png")

    logs = st.session_state.get("gen_logs")
    if logs:
        if logs.get("success") is True:
            st.success("Generierung abgeschlossen.")
        elif logs.get("success") is False:
            st.error("Generierung fehlgeschlagen. Details siehe Logs.")
    render_logs("gen_logs", "stdout (Generierung)", "stderr (Generierung)")

def main() -> None:
    tab_v1, tab_v2, tab_rec, tab_gen = st.tabs([
        "V1 Training",
        "V2 Training",
        "Rekonstruktion",
        "Generierung",
    ])

    with tab_v1:
        render_training_v1()
    with tab_v2:
        render_training_v2()
    with tab_rec:
        render_reconstruction()
    with tab_gen:
        render_generation()


if __name__ == "__main__":
    main()
