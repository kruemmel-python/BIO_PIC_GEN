#!/usr/bin/env python3
"""
Hierarchische Bio-Vision (V1→V2) mit mehrkanaligem V1 (Y, Cb, Cr) + zeitlichem Invarianz-Pooling
------------------------------------------------------------------------------------------------
- V1 pro Kanal (Y, Cb, Cr): separates ZCA + Wörterbuch + k-WTA + (optional) DNA/Methyl/Pheromon
- V2 (optional) wie zuvor auf V1(Y)-Aktivierungen
- TemporalPooling: über T Frames (oder künstliche Jitter) werden Encodes gepoolt (max/avg)

CLI-Überblick:
  # V1 (multi-channel) trainieren
  python bio_vision_hierarchy_rgb_multiv1_temporal.py train_v1_multi --epochs 8 --y_dict 256 --cb_dict 64 --cr_dict 64 --viz

  # V2 auf V1(Y) trainieren (optional, wie bisher)
  python bio_vision_hierarchy_rgb_multiv1_temporal.py train_v2 --s1_patch 8 --s1_stride 4 --v2_patch 4 --dict 256 --k 8 --viz

  # Einzelbild rekonstruieren (multi-V1) mit Hann & optional TemporalPooling via Jitter
  python bio_vision_hierarchy_rgb_multiv1_temporal.py reconstruct data/img.jpg --stride 4 --window hann --tp_len 5 --tp_mode max --jitter_deg 4 --jitter_px 2

  # Sequenz rekonstruieren (Ordner mit Frames), temporales Pooling über echte Nachbarframes
  python bio_vision_hierarchy_rgb_multiv1_temporal.py reconstruct_seq data/seq01 --out_dir out_seq --tp_len 5 --tp_mode avg

  # Generieren (über V1(Y) oder V2→V1(Y), Chrominanz neutral)
  python bio_vision_hierarchy_rgb_multiv1_temporal.py generate --n 6 --v1_k_y 8 --out synth.png
"""

from __future__ import annotations

import argparse
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Iterable

import numpy as np
from PIL import Image, ImageOps

# ============================ Farb-Helfer (YCbCr) ============================

def rgb_to_ycbcr(im: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ycbcr = im.convert("YCbCr")
    Y, Cb, Cr = ycbcr.split()
    Y = np.asarray(Y, dtype=np.float32) / 255.0
    Cb = np.asarray(Cb, dtype=np.float32) / 255.0
    Cr = np.asarray(Cr, dtype=np.float32) / 255.0
    return Y, Cb, Cr

def merge_ycbcr_to_rgb(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray) -> Image.Image:
    Y8  = (np.clip(Y,  0.0, 1.0) * 255).astype(np.uint8)
    Cb8 = (np.clip(Cb, 0.0, 1.0) * 255).astype(np.uint8)
    Cr8 = (np.clip(Cr, 0.0, 1.0) * 255).astype(np.uint8)
    ycbcr = Image.merge("YCbCr", (Image.fromarray(Y8), Image.fromarray(Cb8), Image.fromarray(Cr8)))
    return ycbcr.convert("RGB")

def load_rgb_images(folder: Path, max_size: int = 640) -> list[Image.Image]:
    ims: list[Image.Image] = []
    for p in sorted(folder.glob("*")):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        im = Image.open(p).convert("RGB")
        w, h = im.size
        scale = max(w, h) / max_size if max(w, h) > max_size else 1.0
        if scale > 1:
            im = im.resize((int(w/scale), int(h/scale)), Image.BILINEAR)
        ims.append(im)
    if not ims:
        raise FileNotFoundError(f"Keine Bilder gefunden in: {folder}")
    return ims

def save_image_rgb(arr: np.ndarray, path: Path) -> None:
    arr = np.clip(arr, 0.0, 1.0)
    Image.fromarray((arr * 255).astype(np.uint8), mode="RGB").save(path)


def anti_grid_filter(img: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Einfache Tiefpass-Glättung zur Reduktion von Patch-Gittern."""

    if strength <= 0.0:
        return img

    def _smooth2d(channel: np.ndarray) -> np.ndarray:
        pad = np.pad(channel, 1, mode="edge")
        smooth = (
            pad[:-2, :-2]
            + pad[:-2, 1:-1]
            + pad[:-2, 2:]
            + pad[1:-1, :-2]
            + pad[1:-1, 1:-1]
            + pad[1:-1, 2:]
            + pad[2:, :-2]
            + pad[2:, 1:-1]
            + pad[2:, 2:]
        ) / 9.0
        return smooth.astype(np.float32, copy=False)

    if img.ndim == 2:
        smooth = _smooth2d(img.astype(np.float32, copy=False))
        return ((1.0 - strength) * img) + (strength * smooth)

    if img.ndim == 3:
        channels = [anti_grid_filter(img[..., c], strength) for c in range(img.shape[2])]
        return np.stack(channels, axis=-1)

    return img

# ============================ Utilities: Patch-IO & Fenster ============================

def sample_patches_gray(imgs: list[np.ndarray], n_patches: int, patch: int, rng: np.random.Generator) -> np.ndarray:
    X = np.empty((n_patches, patch * patch), dtype=np.float32)
    for i in range(n_patches):
        im = imgs[rng.integers(0, len(imgs))]
        h, w = im.shape
        y = rng.integers(0, h - patch + 1)
        x = rng.integers(0, w - patch + 1)
        crop = im[y:y+patch, x:x+patch]
        X[i] = crop.reshape(-1)
    return X

def hann2d(patch: int) -> np.ndarray:
    h = np.hanning(patch).astype(np.float32)
    w2d = np.outer(h, h).astype(np.float32)
    w2d /= (w2d.max() + 1e-6)
    return w2d

# ============================ ZCA ============================

@dataclass
class ZCA:
    mu: np.ndarray
    W: np.ndarray
    W_inv: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, eps: float = 1e-3) -> "ZCA":
        mu = X.mean(axis=0, keepdims=True)
        Xc = X - mu
        C = (Xc.T @ Xc) / max(1, Xc.shape[0])
        lam, E = np.linalg.eigh(C.astype(np.float64))
        lam = np.maximum(lam, 0.0)
        D_inv = np.diag(1.0 / np.sqrt(lam + eps))
        D     = np.diag(np.sqrt(lam + eps))
        W     = (E @ D_inv @ E.T).astype(np.float32)
        W_inv = (E @ D @ E.T).astype(np.float32)
        return cls(mu=mu.squeeze(0).astype(np.float32), W=W, W_inv=W_inv)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu[None, :]) @ self.W

    def inverse(self, Xw: np.ndarray) -> np.ndarray:
        return (Xw @ self.W_inv) + self.mu[None, :]

# ============================ k-WTA ============================

def k_wta(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return np.zeros_like(a)
    idx = np.argpartition(-a, kth=min(k, a.shape[1]-1), axis=1)[:, :k]
    out = np.zeros_like(a)
    rows = np.arange(a.shape[0])[:, None]
    out[rows, idx] = a[rows, idx]
    return out

# ============================ DNA/Methyl/Pheromon ============================

@dataclass
class DNATopology:
    C: np.ndarray
    eta: float
    beta: float
    gamma: float
    tad_boost: float

    @staticmethod
    def _base_contacts(m: int, gamma: float) -> np.ndarray:
        i = np.arange(m)[:, None]; j = np.arange(m)[None, :]
        dist = np.abs(i - j).astype(np.float32)
        C = 1.0 / ((1.0 + dist) ** gamma)
        np.fill_diagonal(C, C.diagonal() + 1.0)
        C /= C.sum(axis=1, keepdims=True)
        return C.astype(np.float32)

    @classmethod
    def create(cls, m: int, *, tads: int = 4, gamma: float = 1.2, tad_boost: float = 1.5,
               eta: float = 0.01, beta: float = 0.5, seed: int | None = 42) -> "DNATopology":
        rng = np.random.default_rng(seed)
        C = cls._base_contacts(m, gamma)
        for _ in range(max(tads, 0)):
            length = rng.integers(low=max(8, m//16), high=max(10, m//4))
            start = rng.integers(0, max(1, m - length))
            end = start + length
            C[start:end, start:end] *= tad_boost
        C /= C.sum(axis=1, keepdims=True)
        return cls(C=C.astype(np.float32), eta=eta, beta=beta, gamma=gamma, tad_boost=tad_boost)

    def support(self, A: np.ndarray) -> np.ndarray:
        return A @ self.C

    def hebbian_update(self, A: np.ndarray) -> None:
        if self.eta <= 0.0:
            return
        B = max(1, A.shape[0])
        A_bin = (A > 0).astype(np.float32)
        co = (A_bin.T @ A_bin) / float(B)
        if co.max() > 0:
            co /= co.max()
        self.C = (1.0 - self.eta) * self.C + self.eta * co
        np.fill_diagonal(self.C, self.C.diagonal() + 0.01)
        self.C /= self.C.sum(axis=1, keepdims=True)  # << hier war der Bug


@dataclass
class MethylNet:
    m: np.ndarray
    methyl_lr: float
    decay: float
    tau: float

    @classmethod
    def create(cls, m: int, methyl_lr: float = 0.01, decay: float = 0.001, tau: float = 0.3) -> "MethylNet":
        return cls(m=np.zeros((m,), dtype=np.float32), methyl_lr=methyl_lr, decay=decay, tau=tau)

    def modulate(self, a: np.ndarray) -> np.ndarray:
        return a * (1.0 + self.tau * self.m[None, :])

    def update(self, A: np.ndarray) -> None:
        act = (A > 0).astype(np.float32).mean(axis=0)
        self.m = (1.0 - self.decay) * self.m + self.methyl_lr * act
        self.m = np.clip(self.m, 0.0, 1.0)

@dataclass
class PheroNet:
    P: np.ndarray
    evap: float
    deposit: float

    @classmethod
    def create(cls, m: int, evap: float = 0.05, deposit: float = 0.5) -> "PheroNet":
        P = np.full((m, m), 1.0/m, dtype=np.float32)
        np.fill_diagonal(P, 1.5/m)
        P /= P.sum(axis=1, keepdims=True)
        return cls(P=P, evap=evap, deposit=deposit)

    def update(self, A: np.ndarray, reward: float) -> None:
        A_bin = (A > 0).astype(np.float32)
        co = (A_bin.T @ A_bin).astype(np.float32)
        if co.max() > 0:
            co /= co.max()
        self.P = (1.0 - self.evap) * self.P + self.deposit * max(0.0, reward) * co
        self.P /= (self.P.sum(axis=1, keepdims=True) + 1e-6)

    def mixed_contacts(self, C: np.ndarray, phi: float) -> np.ndarray:
        M = (1.0 - phi) * C + phi * self.P
        M /= (M.sum(axis=1, keepdims=True) + 1e-6)
        return M

# ============================ Wörterbuch (generisch) ============================

@dataclass
class Dictionary:
    D: np.ndarray
    lr: float
    k: int
    topo: DNATopology | None = None
    methyl: MethylNet | None = None
    phero: PheroNet | None = None
    phi: float = 0.5
    last_rmse: float = 1.0

    @staticmethod
    def init(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
        D = rng.normal(0, 0.01, size=(n, m)).astype(np.float32)
        D /= (np.linalg.norm(D, axis=0, keepdims=True) + 1e-8)
        return D

    @classmethod
    def create(cls, n: int, m: int, lr: float, k: int,
               topo: DNATopology | None, methyl: MethylNet | None, phero: PheroNet | None,
               phi: float, seed: int | None = None) -> "Dictionary":
        rng = np.random.default_rng(seed)
        return cls(D=cls.init(n, m, rng), lr=lr, k=k, topo=topo, methyl=methyl, phero=phero, phi=phi)

    def _contacts_eff(self) -> np.ndarray | None:
        if self.topo is None and self.phero is None:
            return None
        C = self.topo.C if self.topo is not None else None
        if self.phero is not None and C is not None:
            return self.phero.mixed_contacts(C, self.phi)
        if self.phero is not None and C is None:
            return self.phero.P
        return C

    def encode(self, X: np.ndarray) -> np.ndarray:
        # Voraktivierung
        a = X @ self.D
        # ReLU stabilisiert Energie (keine negativen Gewinner)
        a = np.maximum(a, 0.0)

        # Topologie- und Modulations-Support
        Ceff = self._contacts_eff()
        if Ceff is not None and self.topo is not None and self.topo.beta > 0.0:
            a = a + self.topo.beta * (a @ Ceff)
        if self.methyl is not None and self.methyl.tau > 0.0:
            a = self.methyl.modulate(a)

        # Nach Modulation erneut rectifizieren (keine negativen Leaks)
        a = np.maximum(a, 0.0)

        # k-WTA
        return k_wta(a, self.k)

    def decode(self, A: np.ndarray) -> np.ndarray:
        return A @ self.D.T

    def step_oja(self, X: np.ndarray) -> float:
        A = self.encode(X)
        X_hat = self.decode(A)
        E = X - X_hat
        rmse = float(np.sqrt((E**2).mean()))

        # Adaptives LR-Annealing bei Verschlechterung
        if rmse > self.last_rmse + 1e-3:
            self.lr = max(1e-4, 0.8 * self.lr)

        # Oja-Update spaltenweise
        B, n = X.shape
        _, m = A.shape
        for j in range(m):
            y = A[:, j:j+1]
            if np.allclose(y, 0.0):
                continue
            grad = (y * (X - y * self.D[:, j])).mean(axis=0)
            self.D[:, j] += self.lr * grad
            self.D[:, j] /= (np.linalg.norm(self.D[:, j]) + 1e-8)

        # Hebb/Modulatoren/Pheromone
        if self.topo is not None:
            self.topo.hebbian_update(A)
        if self.methyl is not None:
            self.methyl.update(A)
        if self.phero is not None:
            self.phero.update(A, reward=max(0.0, self.last_rmse - rmse))

        self.last_rmse = rmse
        return rmse

# ============================ Temporal Pooling ============================

@dataclass
class TemporalPooler:
    """Poolt mehrere Encodes (z. B. Frames / Jitter) zu einem invarianten Code."""
    mode: str = "max"  # "max" oder "avg"

    def pool(self, encodes: list[np.ndarray]) -> np.ndarray:
        assert len(encodes) > 0
        X = np.stack(encodes, axis=0)  # (T, B, m)
        match self.mode:
            case "max":
                return X.max(axis=0)
            case "avg":
                return X.mean(axis=0)
            case _:
                raise ValueError("Unbekannter Pooling-Modus")

# ============================ Multi-V1 Kanal-Container ============================

@dataclass
class V1Channel:
    """Ein Kanal (Y oder Cb oder Cr) mit eigenem ZCA + Wörterbuch."""
    patch: int
    zca: ZCA
    dic: Dictionary

    def encode_map(self, plane: np.ndarray, stride: int, tp: TemporalPooler | None = None,
                   jitters: list[tuple[float,int,int]] | None = None) -> tuple[np.ndarray, int, int]:
        """Encodiert ein 2D-Plane in ein Aktivierungsraster (H*W, m)."""
        h, w = plane.shape
        if h < self.patch or w < self.patch:
            raise ValueError("Plane kleiner als Patch-Größe.")
        H = (h - self.patch) // stride + 1
        W = (w - self.patch) // stride + 1
        if H <= 0 or W <= 0:
            raise ValueError("Ungültige Kombination aus Patch-Größe und Stride für das gegebene Bild.")

        def windows_to_codes(windows: np.ndarray) -> np.ndarray:
            patches = windows.reshape(-1, self.patch * self.patch).astype(np.float32, copy=False)
            Xw = self.zca.transform(patches)
            return self.dic.encode(Xw)

        base_windows = np.lib.stride_tricks.sliding_window_view(plane, (self.patch, self.patch))
        base_windows = base_windows[::stride, ::stride]
        if base_windows.shape[0] < H or base_windows.shape[1] < W:
            raise ValueError("Bild liefert zu wenige Fenster für die berechnete Karte.")
        base_windows = base_windows[:H, :W]
        base_encode = windows_to_codes(base_windows)
        if tp is None or (jitters is None or len(jitters) == 0):
            return base_encode, H, W

        encs = [base_encode]
        for deg, dx, dy in jitters:
            im = Image.fromarray((np.clip(plane, 0, 1)*255).astype(np.uint8), mode="L")
            if abs(deg) > 0.1:
                im = im.rotate(deg, resample=Image.BILINEAR, expand=False, center=(im.width//2, im.height//2))
            if dx or dy:
                im = ImageOps.expand(im, border=(max(0,dx), max(0,dy), max(0,-dx), max(0,-dy)), fill=0)
                im = im.crop((max(0,dx), max(0,dy), max(0,dx)+plane.shape[1], max(0,dy)+plane.shape[0]))
            arr = np.asarray(im, dtype=np.float32) / 255.0
            windows = np.lib.stride_tricks.sliding_window_view(arr, (self.patch, self.patch))
            windows = windows[::stride, ::stride]
            if windows.shape[0] < H or windows.shape[1] < W:
                raise ValueError("Jitter erzeugt kleinere Karte als erwartet.")
            encs.append(windows_to_codes(windows[:H, :W]))
        A_pool = tp.pool(encs)
        return A_pool, H, W

    def decode_map(self, A: np.ndarray, H: int, W: int, stride: int, window: str = "hann") -> np.ndarray:
        """Dekodiert ein Aktivierungsraster zurück in die Kanalebene (2D)."""
        h = (H - 1) * stride + self.patch
        w = (W - 1) * stride + self.patch
        out = np.zeros((h, w), dtype=np.float32)
        wsum = np.zeros_like(out)
        win = hann2d(self.patch) if window == "hann" else np.ones((self.patch, self.patch), dtype=np.float32)

        decoded = self.dic.decode(A.astype(np.float32, copy=False))
        patches = self.zca.inverse(decoded).reshape(H, W, self.patch, self.patch)
        patches = np.clip(patches, 0.0, 1.0)
        weighted = patches * win[None, None, :, :]

        stride_y, stride_x = out.strides
        view_shape = (H, W, self.patch, self.patch)
        out_view = np.lib.stride_tricks.as_strided(
            out,
            shape=view_shape,
            strides=(stride * stride_y, stride * stride_x, stride_y, stride_x),
            writeable=True,
        )
        wsum_view = np.lib.stride_tricks.as_strided(
            wsum,
            shape=view_shape,
            strides=(stride * stride_y, stride * stride_x, stride_y, stride_x),
            writeable=True,
        )

        out_view[...] += weighted
        wsum_view[...] += win[None, None, :, :]

        out /= (wsum + 1e-8)
        return np.clip(out, 0.0, 1.0)

# ============================ V2 (optional, wie zuvor – nur Y) ============================

def sample_activation_patches(A: np.ndarray, H: int, W: int, v2_patch: int, n_patches: int,
                              rng: np.random.Generator) -> np.ndarray:
    m = A.shape[1]
    grid = A.reshape(H, W, m)
    X = np.empty((n_patches, v2_patch * v2_patch * m), dtype=np.float32)
    for i in range(n_patches):
        y = rng.integers(0, H - v2_patch + 1)
        x = rng.integers(0, W - v2_patch + 1)
        patch = grid[y:y+v2_patch, x:x+v2_patch, :].reshape(-1)
        X[i] = patch
    X -= X.mean(axis=0, keepdims=True)
    X /= (X.std(axis=0, keepdims=True) + 1e-6)
    return X

# ============================ Fit & Train: Multi-V1 ============================

def fit_zca_plane(planes: list[np.ndarray], patch: int, n_patches: int, eps: float, rng: np.random.Generator) -> ZCA:
    X = sample_patches_gray(planes, n_patches, patch, rng)
    return ZCA.fit(X, eps=eps)

def train_v1_multi(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    ims = load_rgb_images(Path(args.data_dir), max_size=args.max_size)
    Y_list, Cb_list, Cr_list = [], [], []
    for im in ims:
        Y, Cb, Cr = rgb_to_ycbcr(im)
        Y_list.append(Y); Cb_list.append(Cb); Cr_list.append(Cr)

    # --- ZCA je Kanal ---
    zca_y  = fit_zca_plane(Y_list,  args.patch, args.zca_patches, args.zca_eps, rng)
    zca_cb = fit_zca_plane(Cb_list, args.patch, args.zca_patches//2, args.zca_eps_chroma, rng)
    zca_cr = fit_zca_plane(Cr_list, args.patch, args.zca_patches//2, args.zca_eps_chroma, rng)
    np.save("v1_y_zca_mu.npy", zca_y.mu);  np.save("v1_y_zca_W.npy", zca_y.W);  np.save("v1_y_zca_Winv.npy", zca_y.W_inv)
    np.save("v1_cb_zca_mu.npy", zca_cb.mu);np.save("v1_cb_zca_W.npy", zca_cb.W);np.save("v1_cb_zca_Winv.npy", zca_cb.W_inv)
    np.save("v1_cr_zca_mu.npy", zca_cr.mu);np.save("v1_cr_zca_W.npy", zca_cr.W);np.save("v1_cr_zca_Winv.npy", zca_cr.W_inv)

    # --- Modelle je Kanal ---
    def mk_dic(mdict: int, k: int, topo_beta: float, seed_off: int,
               lr_override: float | None = None) -> tuple[Dictionary, DNATopology|None, MethylNet|None, PheroNet|None]:
        topo = DNATopology.create(m=mdict, tads=args.tads, gamma=args.gamma, tad_boost=args.tad_boost,
                                  eta=args.eta, beta=topo_beta, seed=args.seed+seed_off) if not args.no_dna else None
        methyl = MethylNet.create(m=mdict, methyl_lr=args.methyl_lr, decay=args.methyl_decay, tau=args.tau) \
                 if not args.no_methyl else None
        phero  = PheroNet.create(m=mdict, evap=args.evap, deposit=args.deposit) \
                 if not args.no_phero else None
        lr_eff = lr_override if (lr_override is not None) else args.lr
        D = Dictionary.create(n=args.patch*args.patch, m=mdict, lr=lr_eff, k=k,
                              topo=topo, methyl=methyl, phero=phero, phi=args.phi, seed=args.seed+seed_off)
        return D, topo, methyl, phero

    dic_y,  topo_y,  methyl_y,  phero_y  = mk_dic(args.y_dict,  args.v1_k_y,  args.beta_y,  0, args.lr_y)
    dic_cb, topo_cb, methyl_cb, phero_cb = mk_dic(args.cb_dict, args.v1_k_cb, args.beta_cb, 1, args.lr_cb)
    dic_cr, topo_cr, methyl_cr, phero_cr = mk_dic(args.cr_dict, args.v1_k_cr, args.beta_cr, 2, args.lr_cr)

    # --- Training je Kanal ---
    def train_channel(planes: list[np.ndarray], zca: ZCA, dic: Dictionary, name: str) -> None:
        for ep in range(1, args.epochs+1):
            Xraw = sample_patches_gray(planes, args.patches, args.patch, rng)
            Xw = zca.transform(Xraw)
            Xw -= Xw.mean(axis=0, keepdims=True)
            Xw /= (Xw.std(axis=0, keepdims=True) + 1e-6)
            rmse = dic.step_oja(Xw)
            msg = f"[{name} Ep {ep:03d}] RMSE(white)={rmse:.4f}"
            if args.viz:
                try:
                    cols = int(math.ceil(math.sqrt(dic.D.shape[1]))); rows = int(math.ceil(dic.D.shape[1]/cols))
                    D_pix = (zca.inverse(dic.D.T).T).astype(np.float32)
                    img = tiles(D_pix, (rows, cols), args.patch)
                    Image.fromarray((np.clip(img,0,1)*255).astype(np.uint8), mode="L").save(f"v1_{name}_dict_ep{ep:03d}.png")
                    msg += f" | v1_{name}_dict_ep{ep:03d}.png"
                except Exception:
                    pass
            print(msg)

    # Hilfsvisualisierung
    def tiles(columns: np.ndarray, grid: Tuple[int,int], patch: int) -> np.ndarray:
        rows, cols = grid
        img = np.zeros((rows*patch, cols*patch), dtype=np.float32)
        k = 0
        for r in range(rows):
            for c in range(cols):
                if k >= columns.shape[1]: break
                tile = columns[:, k].reshape(patch, patch)
                tmin, tmax = tile.min(), tile.max()
                if tmax > tmin: tile = (tile - tmin) / (tmax - tmin)
                img[r*patch:(r+1)*patch, c*patch:(c+1)*patch] = tile; k += 1
        return img

    train_channel(Y_list,  zca_y,  dic_y,  "Y")
    train_channel(Cb_list, zca_cb, dic_cb, "Cb")
    train_channel(Cr_list, zca_cr, dic_cr, "Cr")

    # speichern
    np.save("v1_y_dictionary.npy",  dic_y.D.astype(np.float32))
    np.save("v1_cb_dictionary.npy", dic_cb.D.astype(np.float32))
    np.save("v1_cr_dictionary.npy", dic_cr.D.astype(np.float32))
    if topo_y  is not None:  np.save("v1_y_contacts.npy",  topo_y.C.astype(np.float32))
    if topo_cb is not None:  np.save("v1_cb_contacts.npy", topo_cb.C.astype(np.float32))
    if topo_cr is not None:  np.save("v1_cr_contacts.npy", topo_cr.C.astype(np.float32))
    if methyl_y  is not None: np.save("v1_y_methyl.npy",  methyl_y.m.astype(np.float32))
    if methyl_cb is not None: np.save("v1_cb_methyl.npy", methyl_cb.m.astype(np.float32))
    if methyl_cr is not None: np.save("v1_cr_methyl.npy", methyl_cr.m.astype(np.float32))
    if phero_y  is not None:  np.save("v1_y_phero.npy",  phero_y.P.astype(np.float32))
    if phero_cb is not None:  np.save("v1_cb_phero.npy", phero_cb.P.astype(np.float32))
    if phero_cr is not None:  np.save("v1_cr_phero.npy", phero_cr.P.astype(np.float32))
    print("V1 multi gespeichert (Dic/ZCA je Kanal).")

# ============================ Laden Multi-V1 ============================

def load_v1_channel(
    prefix: str,
    patch: int,
    k: int,
    beta_def: float = 0.5,
    *,
    base_dir: str | Path = ".",
) -> V1Channel:
    base = Path(base_dir)
    D_path = base / f"{prefix}_dictionary.npy"
    mu_path = base / f"{prefix}_zca_mu.npy"
    W_path = base / f"{prefix}_zca_W.npy"
    Winv_path = base / f"{prefix}_zca_Winv.npy"

    D = np.load(D_path).astype(np.float32)
    mu = np.load(mu_path)
    W = np.load(W_path)
    Winv = np.load(Winv_path)

    # Patch-Größe aus dem Wörterbuch ableiten (robuster gegen falsche CLI-Parameter).
    n_feats = D.shape[0]
    patch_inferred = int(round(math.sqrt(n_feats)))
    if patch_inferred * patch_inferred != n_feats:
        raise ValueError(
            f"{prefix}: Wörterbuch mit {n_feats} Features kann keiner quadratischen Patch-Größe zugeordnet werden."
        )
    if patch != patch_inferred:
        print(
            f"Warnung: {prefix} wurde mit Patch {patch_inferred} trainiert, Argument {patch} wird ignoriert."
        )
    patch = patch_inferred

    if mu.shape[0] != n_feats or W.shape[0] != n_feats or W.shape[1] != n_feats:
        raise ValueError(
            f"{prefix}: ZCA-Parameter passen nicht zur Patch-Größe ({mu.shape[0]} ≠ {n_feats})."
        )

    zca = ZCA(mu=mu, W=W, W_inv=Winv)
    topo = methyl = phero = None
    contacts_path = base / f"{prefix}_contacts.npy"
    if contacts_path.exists():
        C = np.load(contacts_path).astype(np.float32)
        topo = DNATopology(C=C, eta=0.0, beta=beta_def, gamma=1.2, tad_boost=1.5)
    methyl_path = base / f"{prefix}_methyl.npy"
    if methyl_path.exists():
        m = np.load(methyl_path).astype(np.float32)
        methyl = MethylNet(m=m, methyl_lr=0.0, decay=0.0, tau=0.3)
    phero_path = base / f"{prefix}_phero.npy"
    if phero_path.exists():
        P = np.load(phero_path).astype(np.float32)
        phero = PheroNet(P=P, evap=0.0, deposit=0.0)
    dic = Dictionary(D=D, lr=0.0, k=k, topo=topo, methyl=methyl, phero=phero, phi=0.5)
    return V1Channel(patch=patch, zca=zca, dic=dic)

# ============================ Rekonstruktion (Einzelbild / Sequenz) ============================

def reconstruct_image(args: argparse.Namespace) -> None:
    im = Image.open(args.image).convert("RGB")
    Y, Cb, Cr = rgb_to_ycbcr(im)

    # V1 je Kanal laden
    patch = args.patch
    v1Y  = load_v1_channel("v1_y",  patch, args.v1_k_y, args.beta_y)
    v1Cb = load_v1_channel("v1_cb", patch, args.v1_k_cb, args.beta_cb)
    v1Cr = load_v1_channel("v1_cr", patch, args.v1_k_cr, args.beta_cr)

    # Temporal Pooling (optionale Jitter)
    tp = TemporalPooler(args.tp_mode) if args.tp_len > 1 else None
    rng = np.random.default_rng(args.seed)
    def make_jitters(T: int) -> list[tuple[float,int,int]]:
        if T <= 1: return []
        outs = []
        for _ in range(T):
            deg = rng.uniform(-args.jitter_deg, args.jitter_deg)
            dx  = int(rng.integers(-args.jitter_px, args.jitter_px+1))
            dy  = int(rng.integers(-args.jitter_px, args.jitter_px+1))
            outs.append((deg, dx, dy))
        return outs

    jit = make_jitters(args.tp_len)

    # Encode & Decode pro Kanal
    A_y, Hy, Wy = v1Y.encode_map(Y, args.stride, tp=tp, jitters=jit)
    Y_rec = v1Y.decode_map(A_y, Hy, Wy, stride=args.stride, window=args.window)

    A_cb, Hcb, Wcb = v1Cb.encode_map(Cb, args.stride_chroma, tp=tp, jitters=jit)
    Cb_rec = v1Cb.decode_map(A_cb, Hcb, Wcb, stride=args.stride_chroma, window=args.window)

    A_cr, Hcr, Wcr = v1Cr.encode_map(Cr, args.stride_chroma, tp=tp, jitters=jit)
    Cr_rec = v1Cr.decode_map(A_cr, Hcr, Wcr, stride=args.stride_chroma, window=args.window)

    out = np.asarray(merge_ycbcr_to_rgb(Y_rec, Cb_rec, Cr_rec), dtype=np.float32) / 255.0
    if getattr(args, "anti_grid", False):
        out = anti_grid_filter(out)
    save_image_rgb(out, Path(args.out))
    print(f"Rekonstruktion gespeichert: {args.out}")

def reconstruct_sequence(args: argparse.Namespace) -> None:
    frames = load_rgb_images(Path(args.seq_dir), max_size=args.max_size)
    # V1 laden
    patch = args.patch
    v1Y  = load_v1_channel("v1_y",  patch, args.v1_k_y, args.beta_y)
    v1Cb = load_v1_channel("v1_cb", patch, args.v1_k_cb, args.beta_cb)
    v1Cr = load_v1_channel("v1_cr", patch, args.v1_k_cr, args.beta_cr)
    tp = TemporalPooler(args.tp_mode) if args.tp_len > 1 else None

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Sequenzweise Pooling: pro Frame die Nachbarschaft [t - T//2, …, t + T//2]
    T = args.tp_len
    half = T // 2
    for idx in range(len(frames)):
        # Nachbarn wählen
        ids = range(max(0, idx-half), min(len(frames), idx+half+1))
        Ys, Cbs, Crs = [], [], []
        for j in ids:
            Y, Cb, Cr = rgb_to_ycbcr(frames[j])
            Ys.append(Y); Cbs.append(Cb); Crs.append(Cr)

        def pool_encode(channel: V1Channel, planes: list[np.ndarray], stride: int) -> tuple[np.ndarray,int,int]:
            if tp is None or len(planes) == 1:
                return channel.encode_map(planes[len(planes)//2], stride)  # Mittelpunkt
            encs = []
            for pl in planes:
                A, H, W = channel.encode_map(pl, stride)
                encs.append(A)
            A_pool = tp.pool(encs)
            return A_pool, H, W

        A_y, Hy, Wy = pool_encode(v1Y, Ys, args.stride)
        Y_rec = v1Y.decode_map(A_y, Hy, Wy, stride=args.stride, window=args.window)
        A_cb, Hcb, Wcb = pool_encode(v1Cb, Cbs, args.stride_chroma)
        Cb_rec = v1Cb.decode_map(A_cb, Hcb, Wcb, stride=args.stride_chroma, window=args.window)
        A_cr, Hcr, Wcr = pool_encode(v1Cr, Crs, args.stride_chroma)
        Cr_rec = v1Cr.decode_map(A_cr, Hcr, Wcr, stride=args.stride_chroma, window=args.window)

        out = np.asarray(merge_ycbcr_to_rgb(Y_rec, Cb_rec, Cr_rec), dtype=np.float32) / 255.0
        if getattr(args, "anti_grid", False):
            out = anti_grid_filter(out)
        save_image_rgb(out, Path(args.out_dir) / f"reco_{idx:04d}.png")
    print(f"Sequenz-Rekos gespeichert in: {args.out_dir}")

# ============================ V2 Training (auf V1(Y)) & Generierung ============================

def train_v2(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    ims = load_rgb_images(Path(args.data_dir), max_size=args.max_size)
    Y_imgs = [rgb_to_ycbcr(im)[0] for im in ims]

    # V1(Y) laden (ohne beta_y-Flag hier – nutzen Default im Loader)
    patch = args.s1_patch
    v1Y = load_v1_channel("v1_y", patch, k=args.v1_k_y)

    # V2 erstellen
    m1 = v1Y.dic.D.shape[1]
    n  = args.v2_patch * args.v2_patch * m1
    topo = DNATopology.create(m=args.dict, tads=args.tads, gamma=args.gamma, tad_boost=args.tad_boost,
                              eta=args.eta, beta=args.beta_v2, seed=args.seed) if not args.no_dna else None
    methyl = MethylNet.create(m=args.dict, methyl_lr=args.methyl_lr, decay=args.methyl_decay, tau=args.tau) \
             if not args.no_methyl else None
    phero = PheroNet.create(m=args.dict, evap=args.evap, deposit=args.deposit) \
            if not args.no_phero else None
    v2 = Dictionary.create(n=n, m=args.dict, lr=args.lr, k=args.k, topo=topo, methyl=methyl, phero=phero, phi=args.phi, seed=args.seed)

    # Training
    for ep in range(1, args.epochs+1):
        sel = min(len(Y_imgs), 8)
        imgs_sel = [Y_imgs[rng.integers(0, len(Y_imgs))] for _ in range(sel)]
        X_list = []
        for Y in imgs_sel:
            A, H, W = v1Y.encode_map(Y, args.s1_stride)
            X_list.append(sample_activation_patches(A, H, W, args.v2_patch, args.patches//sel, rng))
        X = np.vstack(X_list)
        rmse = v2.step_oja(X)
        print(f"[V2 Ep {ep:03d}] RMSE={rmse:.4f}")

    # speichern
    np.save("v2_dictionary.npy", v2.D.astype(np.float32))
    if topo  is not None: np.save("v2_contacts.npy", topo.C.astype(np.float32))
    if methyl is not None: np.save("v2_methyl.npy", methyl.m.astype(np.float32))
    if phero  is not None: np.save("v2_phero.npy", phero.P.astype(np.float32))
    snapshot_dir = Path("v2_v1_snapshot")
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ["dictionary.npy", "zca_mu.npy", "zca_W.npy", "zca_Winv.npy", "contacts.npy", "methyl.npy", "phero.npy"]:
        src = Path(f"v1_y_{suffix}")
        if src.exists():
            shutil.copy2(src, snapshot_dir / src.name)
    np.savez(
        "v2_meta.npz",
        v2_patch=args.v2_patch,
        s1_patch=args.s1_patch,
        s1_stride=args.s1_stride,
        m1=m1,
        v1_snapshot=str(snapshot_dir),
    )
    print(f"V1(Y)-Snapshot für V2 gespeichert in: {snapshot_dir}")
    print("V2 gespeichert.")

def generate(args: argparse.Namespace) -> None:
    """Synthese-Bilder aus trainierten Hierarchien erzeugen."""

    out_path = Path(args.out)
    meta_path = Path("v2_meta.npz")
    meta_data: dict[str, np.ndarray] = {}
    snapshot_dir: Path | None = None
    if meta_path.exists():
        try:
            with np.load(meta_path, allow_pickle=False) as meta_npz:
                meta_data = {k: meta_npz[k] for k in meta_npz.files}
            if "v1_snapshot" in meta_data:
                raw_snapshot = meta_data["v1_snapshot"]
                if isinstance(raw_snapshot, np.ndarray):
                    if raw_snapshot.shape == ():
                        raw_snapshot = raw_snapshot.item()
                    else:
                        raw_snapshot = raw_snapshot.reshape(-1)[0]
                snapshot_dir = Path(str(raw_snapshot))
        except Exception as exc:  # noqa: BLE001 - nur für Logging
            print(f"Warnung: V2-Metadaten konnten nicht gelesen werden: {exc}")
            meta_data = {}
            snapshot_dir = None

    base_dir = Path(".")
    using_snapshot = False
    if snapshot_dir is not None:
        candidate = snapshot_dir / "v1_y_dictionary.npy"
        if candidate.exists():
            base_dir = snapshot_dir
            using_snapshot = True
        else:
            print(
                f"Warnung: Erwarteter V1-Snapshot {candidate} fehlt; verwende aktuelle V1-Dateien."
            )

    v1Y = load_v1_channel(
        "v1_y",
        args.patch,
        k=args.v1_k_y,
        beta_def=args.beta_y,
        base_dir=base_dir,
    )
    if using_snapshot:
        print(f"Info: Verwende V1(Y)-Snapshot aus {base_dir} für die Generierung.")
    patch1 = v1Y.patch
    m1_total = v1Y.dic.D.shape[1]
    if m1_total <= 0:
        raise ValueError("V1-Wörterbuch besitzt keine Atome.")

    k1_req = int(args.v1_k_y)
    if k1_req > m1_total:
        print(
            f"Warnung: v1_k_y {k1_req} übersteigt die Wörterbuchgröße {m1_total}; verwende {m1_total}."
        )
    k1 = max(1, min(k1_req, m1_total))

    def synthesize_from_v1(n: int) -> None:
        canvas = np.zeros((n * patch1, n * patch1), dtype=np.float32)
        rng_local = np.random.default_rng(args.seed)
        for gy in range(n):
            for gx in range(n):
                A = np.zeros((1, m1_total), dtype=np.float32)
                idx = rng_local.choice(m1_total, size=k1, replace=False)
                A[0, idx] = rng_local.normal(0.0, args.alpha, size=k1).astype(np.float32)
                Xw = v1Y.dic.decode(A)
                patch_img = v1Y.zca.inverse(Xw).reshape(patch1, patch1)
                patch_img = np.clip(patch_img, 0.0, 1.0)
                canvas[
                    gy * patch1 : (gy + 1) * patch1,
                    gx * patch1 : (gx + 1) * patch1,
                ] = patch_img

        if getattr(args, "anti_grid", False):
            canvas[:] = anti_grid_filter(canvas)
        rgb = merge_ycbcr_to_rgb(
            canvas, np.full_like(canvas, 0.5), np.full_like(canvas, 0.5)
        )
        save_image_rgb(np.asarray(rgb, dtype=np.float32) / 255.0, out_path)
        print(f"Synthese gespeichert: {out_path}")

    v2_dic_path = Path("v2_dictionary.npy")
    if not v2_dic_path.exists():
        synthesize_from_v1(int(args.n))
        return

    if not meta_data:
        print("Warnung: V2-Metadaten fehlen – Fallback auf V1-only.")
        synthesize_from_v1(int(args.n))
        return

    def _as_int(value: object) -> int:
        if isinstance(value, np.ndarray):
            if value.shape == ():
                return int(value.item())
            return int(value.reshape(-1)[0])
        return int(value)

    try:
        v2_patch = _as_int(meta_data["v2_patch"])
        m1_meta = _as_int(meta_data["m1"])
        s1_patch_meta = _as_int(meta_data.get("s1_patch", patch1))
    except Exception as exc:  # noqa: BLE001 - robuste Fehlerbehandlung
        print(
            f"Warnung: V2-Metadaten konnten nicht interpretiert werden ({exc}); Fallback auf V1-only."
        )
        synthesize_from_v1(int(args.n))
        return

    if m1_meta != m1_total:
        if not using_snapshot and snapshot_dir is not None:
            candidate = snapshot_dir / "v1_y_dictionary.npy"
            if candidate.exists():
                try:
                    v1Y = load_v1_channel(
                        "v1_y",
                        args.patch,
                        k=args.v1_k_y,
                        beta_def=args.beta_y,
                        base_dir=snapshot_dir,
                    )
                    patch1 = v1Y.patch
                    m1_total = v1Y.dic.D.shape[1]
                    using_snapshot = True
                    print(
                        f"Info: Verwende V1(Y)-Snapshot aus {snapshot_dir} für die Generierung."
                    )
                except Exception as exc:  # noqa: BLE001 - robust bleiben
                    print(
                        f"Warnung: Laden des V1-Snapshots aus {snapshot_dir} scheiterte ({exc}); Fallback auf V1-only."
                    )
                    synthesize_from_v1(int(args.n))
                    return
        if m1_meta != m1_total:
            print(
                "Warnung: V2 wurde mit einem V1-Wörterbuch der Größe"
                f" {m1_meta} trainiert, aktuelles V1 hat {m1_total}. Fallback auf V1-only."
            )
            synthesize_from_v1(int(args.n))
            return

    if s1_patch_meta != patch1:
        print(
            "Warnung: V2 wurde mit einer V1-Patchgröße"
            f" von {s1_patch_meta} trainiert, aktuelles V1 hat {patch1}. Fallback auf V1-only."
        )
        synthesize_from_v1(int(args.n))
        return

    v2_D = np.load(v2_dic_path).astype(np.float32)

    topo = methyl = phero = None
    if Path("v2_contacts.npy").exists():
        topo = DNATopology(
            C=np.load("v2_contacts.npy").astype(np.float32),
            eta=0.0,
            beta=args.beta_v2,
            gamma=1.2,
            tad_boost=1.5,
        )
    if Path("v2_methyl.npy").exists():
        methyl = MethylNet(
            m=np.load("v2_methyl.npy").astype(np.float32),
            methyl_lr=0.0,
            decay=0.0,
            tau=0.3,
        )
    if Path("v2_phero.npy").exists():
        phero = PheroNet(
            P=np.load("v2_phero.npy").astype(np.float32),
            evap=0.0,
            deposit=0.0,
        )

    v2_atoms = v2_D.shape[1]
    if v2_atoms <= 0:
        raise ValueError("V2-Wörterbuch besitzt keine Atome.")
    k2_req = int(args.v2_k)
    if k2_req > v2_atoms:
        print(
            f"Warnung: v2_k {k2_req} übersteigt die Wörterbuchgröße {v2_atoms}; verwende {v2_atoms}."
        )
    k2 = max(1, min(k2_req, v2_atoms))

    dic2 = Dictionary(D=v2_D, lr=0.0, k=k2, topo=topo, methyl=methyl, phero=phero, phi=args.phi)
    rng = np.random.default_rng(args.seed)
    H = W = int(args.n)
    gridA = np.zeros((H * v2_patch, W * v2_patch, m1_total), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            A2 = np.zeros((1, v2_atoms), dtype=np.float32)
            idx = rng.choice(v2_atoms, size=k2, replace=False)
            A2[0, idx] = rng.normal(0.0, args.alpha, size=k2).astype(np.float32)
            recA = dic2.decode(A2).reshape(v2_patch, v2_patch, m1_total)
            recA = np.clip(recA, 0.0, None)
            gridA[
                y * v2_patch : (y + 1) * v2_patch,
                x * v2_patch : (x + 1) * v2_patch,
                :,
            ] = recA

    canvas = np.zeros((H * v2_patch * patch1, W * v2_patch * patch1), dtype=np.float32)
    for gy in range(H * v2_patch):
        for gx in range(W * v2_patch):
            A1 = gridA[gy, gx, :][None, :]
            Xw = v1Y.dic.decode(A1)
            patch_img = v1Y.zca.inverse(Xw).reshape(patch1, patch1)
            patch_img = np.clip(patch_img, 0.0, 1.0)
            y0 = gy * patch1
            x0 = gx * patch1
            canvas[y0 : y0 + patch1, x0 : x0 + patch1] = patch_img

    if getattr(args, "anti_grid", False):
        canvas = anti_grid_filter(canvas)
    rgb = merge_ycbcr_to_rgb(canvas, np.full_like(canvas, 0.5), np.full_like(canvas, 0.5))
    save_image_rgb(np.asarray(rgb, dtype=np.float32) / 255.0, out_path)
    print(f"Synthese gespeichert: {out_path}")

# ============================ CLI ============================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-V1 (Y,Cb,Cr) + Temporal Invariance + V2")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # ---- train_v1_multi ----
    p1 = sub.add_parser("train_v1_multi", help="Mehrkanalige V1-Modelle je Kanal trainieren")
    p1.add_argument("--epochs", type=int, default=8)
    p1.add_argument("--patch", type=int, default=8)
    p1.add_argument("--y_dict", type=int, default=256)
    p1.add_argument("--cb_dict", type=int, default=64)
    p1.add_argument("--cr_dict", type=int, default=64)
    p1.add_argument("--v1_k_y", type=int, default=8)
    p1.add_argument("--v1_k_cb", type=int, default=4)
    p1.add_argument("--v1_k_cr", type=int, default=4)
    p1.add_argument("--lr", type=float, default=0.5)
    # Kanal-spezifische LRs (optional)
    p1.add_argument("--lr_y", type=float, default=None)
    p1.add_argument("--lr_cb", type=float, default=None)
    p1.add_argument("--lr_cr", type=float, default=None)
    p1.add_argument("--patches", type=int, default=2000)
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--max_size", type=int, default=640)
    p1.add_argument("--data_dir", type=str, default="data/v1")
    # ZCA
    p1.add_argument("--zca_eps", type=float, default=1e-3)
    p1.add_argument("--zca_eps_chroma", type=float, default=2e-3)
    p1.add_argument("--zca_patches", type=int, default=20000)
    # DNA/Methyl/Phero
    p1.add_argument("--no_dna", action="store_true")
    p1.add_argument("--no_methyl", action="store_true")
    p1.add_argument("--no_phero", action="store_true")
    p1.add_argument("--beta_y", type=float, default=0.5)
    p1.add_argument("--beta_cb", type=float, default=0.3)
    p1.add_argument("--beta_cr", type=float, default=0.3)
    p1.add_argument("--eta", type=float, default=0.01)
    p1.add_argument("--tads", type=int, default=4)
    p1.add_argument("--gamma", type=float, default=1.2)
    p1.add_argument("--tad_boost", type=float, default=1.5)
    p1.add_argument("--methyl_lr", type=float, default=0.01)
    p1.add_argument("--methyl_decay", type=float, default=0.001)
    p1.add_argument("--tau", type=float, default=0.3)
    p1.add_argument("--evap", type=float, default=0.05)
    p1.add_argument("--deposit", type=float, default=0.5)
    p1.add_argument("--phi", type=float, default=0.5)
    p1.add_argument("--viz", action="store_true")

    # ---- train_v2 (optional) ----
    p2 = sub.add_parser("train_v2", help="V2 auf V1(Y)-Aktivierungen trainieren")
    p2.add_argument("--s1_patch", type=int, default=8)
    p2.add_argument("--s1_stride", type=int, default=4)
    p2.add_argument("--v2_patch", type=int, default=4)
    p2.add_argument("--dict", type=int, default=256)
    p2.add_argument("--k", type=int, default=8)
    p2.add_argument("--lr", type=float, default=0.5)
    p2.add_argument("--epochs", type=int, default=6)
    p2.add_argument("--patches", type=int, default=4000)
    p2.add_argument("--seed", type=int, default=123)
    p2.add_argument("--max_size", type=int, default=640)
    p2.add_argument("--data_dir", type=str, default="data/v2")
    p2.add_argument("--no_dna", action="store_true")
    p2.add_argument("--no_methyl", action="store_true")
    p2.add_argument("--no_phero", action="store_true")
    p2.add_argument("--beta_v2", type=float, default=0.5)
    p2.add_argument("--eta", type=float, default=0.01)
    p2.add_argument("--tads", type=int, default=4)
    p2.add_argument("--gamma", type=float, default=1.2)
    p2.add_argument("--tad_boost", type=float, default=1.5)
    p2.add_argument("--methyl_lr", type=float, default=0.01)
    p2.add_argument("--methyl_decay", type=float, default=0.001)
    p2.add_argument("--tau", type=float, default=0.3)
    p2.add_argument("--evap", type=float, default=0.05)
    p2.add_argument("--deposit", type=float, default=0.5)
    p2.add_argument("--phi", type=float, default=0.5)
    p2.add_argument("--v1_k_y", type=int, default=8)
    p2.add_argument("--beta_y", type=float, default=0.5)

    # ---- reconstruct single ----
    r = sub.add_parser("reconstruct", help="Einzelbild rekonstruieren (multi-V1 + optional Jitter-Pooling)")
    r.add_argument("image", type=Path)
    r.add_argument("--patch", type=int, default=8)
    r.add_argument("--stride", type=int, default=4)
    r.add_argument("--stride_chroma", type=int, default=4)
    r.add_argument("--v1_k_y", type=int, default=8)
    r.add_argument("--v1_k_cb", type=int, default=4)
    r.add_argument("--v1_k_cr", type=int, default=4)
    r.add_argument("--beta_y", type=float, default=0.5)
    r.add_argument("--beta_cb", type=float, default=0.3)
    r.add_argument("--beta_cr", type=float, default=0.3)
    r.add_argument("--window", type=str, default="hann", choices=["hann","box"])
    r.add_argument("--tp_len", type=int, default=1)
    r.add_argument("--tp_mode", type=str, default="max", choices=["max","avg"])
    r.add_argument("--jitter_deg", type=float, default=4.0)
    r.add_argument("--jitter_px", type=int, default=2)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--out", type=str, default="reconstruct.png")
    r.add_argument("--anti_grid", action="store_true")

    # ---- reconstruct sequence ----
    rs = sub.add_parser("reconstruct_seq", help="Sequenz-Rekonstruktion mit TemporalPooling über Frames")
    rs.add_argument("seq_dir", type=Path)
    rs.add_argument("--out_dir", type=str, default="out_seq")
    rs.add_argument("--max_size", type=int, default=640)
    rs.add_argument("--patch", type=int, default=8)
    rs.add_argument("--stride", type=int, default=4)
    rs.add_argument("--stride_chroma", type=int, default=4)
    rs.add_argument("--v1_k_y", type=int, default=8)
    rs.add_argument("--v1_k_cb", type=int, default=4)
    rs.add_argument("--v1_k_cr", type=int, default=4)
    rs.add_argument("--beta_y", type=float, default=0.5)
    rs.add_argument("--beta_cb", type=float, default=0.3)
    rs.add_argument("--beta_cr", type=float, default=0.3)
    rs.add_argument("--window", type=str, default="hann", choices=["hann","box"])
    rs.add_argument("--tp_len", type=int, default=3)
    rs.add_argument("--tp_mode", type=str, default="avg", choices=["max","avg"])
    rs.add_argument("--max_frames", type=int, default=9999)
    rs.add_argument("--anti_grid", action="store_true")

    # ---- generate ----
    g = sub.add_parser("generate", help="Bild generieren (V1(Y) oder V2→V1(Y)); Chrominanz neutral 0.5")
    g.add_argument("--n", type=int, default=6)
    g.add_argument("--patch", type=int, default=8)
    g.add_argument("--v1_k_y", type=int, default=8)
    g.add_argument("--v2_k", type=int, default=8)
    g.add_argument("--alpha", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=777)
    g.add_argument("--phi", type=float, default=0.5)
    g.add_argument("--beta_y", type=float, default=0.5)
    g.add_argument("--beta_v2", type=float, default=0.5)
    g.add_argument("--out", type=str, default="synth.png")
    g.add_argument("--anti_grid", action="store_true")

    args = parser.parse_args(argv)

    match args.cmd:
        case "train_v1_multi":
            train_v1_multi(args)
        case "train_v2":
            train_v2(args)
        case "reconstruct":
            reconstruct_image(args)
        case "reconstruct_seq":
            reconstruct_sequence(args)
        case "generate":
            generate(args)
        case _:
            parser.error("Unbekannter Befehl.")
    return 0

# --------------------------- Hilfsvisualisierung für train_v1_multi ---------------------------

def tiles(columns: np.ndarray, grid: Tuple[int,int], patch: int) -> np.ndarray:
    rows, cols = grid
    img = np.zeros((rows*patch, cols*patch), dtype=np.float32)
    k = 0
    for r in range(rows):
        for c in range(cols):
            if k >= columns.shape[1]: break
            tile = columns[:, k].reshape(patch, patch)
            tmin, tmax = tile.min(), tile.max()
            if tmax > tmin: tile = (tile - tmin) / (tmax - tmin)
            img[r*patch:(r+1)*patch, c*patch:(c+1)*patch] = tile; k += 1
    return img

if __name__ == "__main__":
    raise SystemExit(main())
