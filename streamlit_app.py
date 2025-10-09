"""Streamlit UI für die hierarchischen Bio-Vision-Modelle."""
from __future__ import annotations

import io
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
    data_dir = st.text_input("Trainingsordner", "data/v1")
    st.caption("Hinweis: Bitte lege V1-Trainingsbilder in einem eigenen Ordner (z. B. data/v1) ab.")
    warn_if_empty(data_dir, context="V1 Training")

    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input("Epochen", min_value=1, max_value=100, value=8)
        patch = st.number_input("Patch-Größe", min_value=4, max_value=32, value=8)
        v1_k_y = st.number_input("k-WTA Y", min_value=1, max_value=64, value=8)
        v1_k_cb = st.number_input("k-WTA Cb", min_value=1, max_value=64, value=4)
    with col2:
        y_dict = st.number_input("Wörterbuchgröße Y", min_value=16, max_value=2048, value=256)
        cb_dict = st.number_input("Wörterbuchgröße Cb", min_value=8, max_value=1024, value=64)
        cr_dict = st.number_input("Wörterbuchgröße Cr", min_value=8, max_value=1024, value=64)
        v1_k_cr = st.number_input("k-WTA Cr", min_value=1, max_value=64, value=4)
    with col3:
        lr = st.number_input("Lernrate", min_value=0.0001, max_value=2.0, value=0.5, step=0.05)
        patches = st.number_input("Patches pro Epoche", min_value=100, max_value=100000, value=2000, step=100)
        seed = st.number_input("Seed", min_value=0, max_value=1_000_000, value=42)

    with st.expander("Erweiterte Optionen"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            max_size = st.number_input("Max. Bildgröße", min_value=64, max_value=2048, value=640, step=32)
            zca_patches = st.number_input("ZCA-Patches", min_value=1000, max_value=200000, value=20000, step=1000)
            zca_eps = st.number_input("ZCA eps Y", min_value=1e-5, max_value=1e-1, value=1e-3, format="%.5f")
        with col_b:
            zca_eps_chroma = st.number_input(
                "ZCA eps Chrominanz", min_value=1e-5, max_value=1e-1, value=2e-3, format="%.5f"
            )
            beta_y = st.number_input("Topologie-Beta Y", min_value=0.0, max_value=2.0, value=0.5, step=0.05)
            beta_cb = st.number_input("Topologie-Beta Cb", min_value=0.0, max_value=2.0, value=0.3, step=0.05)
        with col_c:
            beta_cr = st.number_input("Topologie-Beta Cr", min_value=0.0, max_value=2.0, value=0.3, step=0.05)
            eta = st.number_input("DNA Eta", min_value=0.0, max_value=1.0, value=0.01, step=0.01)
            phi = st.number_input("Phi (DNA/Pheromon)", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

        col_d, col_e, col_f = st.columns(3)
        with col_d:
            tads = st.number_input("TADs", min_value=0, max_value=32, value=4)
            gamma = st.number_input("Gamma", min_value=0.5, max_value=3.0, value=1.2, step=0.1)
            tad_boost = st.number_input("TAD-Boost", min_value=1.0, max_value=4.0, value=1.5, step=0.1)
        with col_e:
            methyl_lr = st.number_input("Methyl LR", min_value=0.0, max_value=1.0, value=0.01, step=0.01)
            methyl_decay = st.number_input("Methyl Decay", min_value=0.0, max_value=0.1, value=0.001, step=0.001)
            tau = st.number_input("Methyl Tau", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
        with col_f:
            evap = st.number_input("Pheromon-Evap", min_value=0.0, max_value=1.0, value=0.05, step=0.01)
            deposit = st.number_input("Pheromon-Deposit", min_value=0.0, max_value=2.0, value=0.5, step=0.05)
            viz = st.checkbox("Zwischenvisualisierungen speichern", value=False)

        col_flags = st.columns(3)
        use_dna = col_flags[0].checkbox("DNA aktiv", value=True)
        use_methyl = col_flags[1].checkbox("Methyl aktiv", value=True)
        use_phero = col_flags[2].checkbox("Pheromon aktiv", value=True)

    if st.button("V1 Training starten", type="primary"):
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
    data_dir = st.text_input("Trainingsordner (V2)", "data/v2", key="v2_data_dir")
    st.caption("Hinweis: Nutze einen separaten Ordner für V2-Trainingsbilder (z. B. data/v2).")
    warn_if_empty(data_dir, context="V2 Training")

    col1, col2, col3 = st.columns(3)
    with col1:
        s1_patch = st.number_input("S1 Patch", min_value=4, max_value=32, value=8)
        s1_stride = st.number_input("S1 Stride", min_value=1, max_value=16, value=4)
        v2_patch = st.number_input("V2 Patch", min_value=1, max_value=16, value=4)
    with col2:
        dict_size = st.number_input("V2 Wörterbuchgröße", min_value=16, max_value=2048, value=256)
        k = st.number_input("k-WTA", min_value=1, max_value=128, value=8)
        lr = st.number_input("Lernrate", min_value=0.0001, max_value=2.0, value=0.5, step=0.05, key="v2_lr")
    with col3:
        epochs = st.number_input("Epochen", min_value=1, max_value=200, value=6)
        patches = st.number_input("Patches pro Epoche", min_value=100, max_value=200000, value=4000, step=100)
        seed = st.number_input("Seed", min_value=0, max_value=1_000_000, value=123)

    with st.expander("Erweiterte Optionen V2"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            max_size = st.number_input("Max. Bildgröße", min_value=64, max_value=2048, value=640, step=32, key="v2_max")
            beta_v2 = st.number_input("Topologie-Beta V2", min_value=0.0, max_value=2.0, value=0.5, step=0.05)
            beta_y = st.number_input("Beta V1 beim Decoding", min_value=0.0, max_value=2.0, value=0.5, step=0.05)
        with col_b:
            eta = st.number_input("DNA Eta", min_value=0.0, max_value=1.0, value=0.01, step=0.01, key="v2_eta")
            tads = st.number_input("TADs", min_value=0, max_value=32, value=4, key="v2_tads")
            gamma = st.number_input("Gamma", min_value=0.5, max_value=3.0, value=1.2, step=0.1, key="v2_gamma")
        with col_c:
            tad_boost = st.number_input("TAD-Boost", min_value=1.0, max_value=4.0, value=1.5, step=0.1, key="v2_boost")
            methyl_lr = st.number_input("Methyl LR", min_value=0.0, max_value=1.0, value=0.01, step=0.01, key="v2_mlr")
            methyl_decay = st.number_input("Methyl Decay", min_value=0.0, max_value=0.1, value=0.001, step=0.001, key="v2_mdec")

        col_d, col_e, col_f = st.columns(3)
        with col_d:
            tau = st.number_input("Methyl Tau", min_value=0.0, max_value=1.0, value=0.3, step=0.05, key="v2_tau")
            evap = st.number_input("Pheromon-Evap", min_value=0.0, max_value=1.0, value=0.05, step=0.01, key="v2_evap")
        with col_e:
            deposit = st.number_input("Pheromon-Deposit", min_value=0.0, max_value=2.0, value=0.5, step=0.05, key="v2_dep")
            phi = st.number_input("Phi", min_value=0.0, max_value=1.0, value=0.5, step=0.05, key="v2_phi")
        with col_f:
            v1_k_y = st.number_input("k-WTA V1 (zum Laden)", min_value=1, max_value=64, value=8, key="v2_v1k")
            use_dna = st.checkbox("DNA aktiv", value=True, key="v2_dna")
            use_methyl = st.checkbox("Methyl aktiv", value=True, key="v2_methyl")
            use_phero = st.checkbox("Pheromon aktiv", value=True, key="v2_phero")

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
    uploaded = st.file_uploader("Vorlagenbild auswählen", type=["png", "jpg", "jpeg", "bmp"])

    col1, col2, col3 = st.columns(3)
    with col1:
        patch = st.number_input("Patch", min_value=4, max_value=32, value=8, key="rec_patch")
        stride = st.number_input("Stride Y", min_value=1, max_value=16, value=4)
        stride_chroma = st.number_input("Stride Chrominanz", min_value=1, max_value=32, value=4)
    with col2:
        v1_k_y = st.number_input("k-WTA Y", min_value=1, max_value=64, value=8, key="rec_k_y")
        v1_k_cb = st.number_input("k-WTA Cb", min_value=1, max_value=64, value=4, key="rec_k_cb")
        v1_k_cr = st.number_input("k-WTA Cr", min_value=1, max_value=64, value=4, key="rec_k_cr")
    with col3:
        beta_y = st.number_input("Beta Y", min_value=0.0, max_value=2.0, value=0.5, step=0.05, key="rec_beta_y")
        beta_cb = st.number_input("Beta Cb", min_value=0.0, max_value=2.0, value=0.3, step=0.05, key="rec_beta_cb")
        beta_cr = st.number_input("Beta Cr", min_value=0.0, max_value=2.0, value=0.3, step=0.05, key="rec_beta_cr")

    col4, col5, col6 = st.columns(3)
    with col4:
        window = st.selectbox("Fenster", ["hann", "box"], index=0)
        tp_len = st.number_input("Temporal-Pooling Länge", min_value=1, max_value=11, value=1)
    with col5:
        tp_mode = st.selectbox("Pooling-Modus", ["max", "avg"], index=0)
        jitter_deg = st.number_input("Jitter Grad", min_value=0.0, max_value=45.0, value=4.0, step=0.5)
    with col6:
        jitter_px = st.number_input("Jitter Pixel", min_value=0, max_value=10, value=2)
        seed = st.number_input("Seed", min_value=0, max_value=1_000_000, value=7, key="rec_seed")
    anti_grid = st.checkbox("Anti-Grid-Filter aktiv", value=True)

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
    col1, col2, col3 = st.columns(3)
    with col1:
        n = st.number_input("Patch-Gitter (n x n)", min_value=1, max_value=32, value=6)
        patch = st.number_input("Patchgröße", min_value=4, max_value=32, value=8, key="gen_patch")
    with col2:
        v1_k_y = st.number_input("k-WTA V1", min_value=1, max_value=64, value=8, key="gen_v1k")
        v2_k = st.number_input("k-WTA V2", min_value=1, max_value=64, value=8, key="gen_v2k")
    with col3:
        alpha = st.number_input("Aktivierungs-Skala", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
        seed = st.number_input("Seed", min_value=0, max_value=1_000_000, value=777, key="gen_seed")

    col4, col5 = st.columns(2)
    with col4:
        phi = st.number_input("Phi", min_value=0.0, max_value=1.0, value=0.5, step=0.05, key="gen_phi")
        beta_y = st.number_input("Beta Y", min_value=0.0, max_value=2.0, value=0.5, step=0.05, key="gen_beta_y")
    with col5:
        beta_v2 = st.number_input("Beta V2", min_value=0.0, max_value=2.0, value=0.5, step=0.05, key="gen_beta_v2")
    anti_grid = st.checkbox("Anti-Grid-Filter aktiv", value=True, key="gen_anti_grid")

    size_info = [f"- V1-only Ausgabe: {int(n * patch)} × {int(n * patch)} px"]
    v2_exists = Path("v2_dictionary.npy").exists()
    if v2_exists and Path("v2_meta.npz").exists():
        try:
            meta = np.load("v2_meta.npz")
            v2_patch = int(meta["v2_patch"])
            s1_patch = int(meta["s1_patch"])
            size_info.append(
                f"- Mit V2: {int(n * v2_patch * s1_patch)} × {int(n * v2_patch * s1_patch)} px"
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
