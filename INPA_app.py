import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import requests


# ============================================================
# Logos (Google Drive) + robust downloader
# ============================================================
SOKENDAI_FILE_ID = "1EVRhjMVLQR5JCCARiLJ_cjpblU5R2XjI"
NIFS_FILE_ID     = "10_Cf90snMn--Dp3m5i76QqIUboK9IzAX"

def gdrive_uc_url(file_id: str) -> str:
    return f"https://drive.google.com/uc?export=download&id={file_id}"

@st.cache_data(show_spinner=False)
def download_gdrive_file_bytes(file_id: str) -> bytes:
    """
    Robust Google Drive download that handles the 'confirm' token page.
    Works if the file is shared publicly or at least accessible without auth.
    """
    url = gdrive_uc_url(file_id)
    session = requests.Session()
    r = session.get(url, timeout=25, allow_redirects=True)

    # If Drive returns an HTML page asking for confirmation, extract confirm token.
    if "text/html" in r.headers.get("Content-Type", ""):
        m = re.search(r'confirm=([0-9A-Za-z_]+)', r.text)
        if m:
            confirm = m.group(1)
            url2 = f"https://drive.google.com/uc?export=download&confirm={confirm}&id={file_id}"
            r2 = session.get(url2, timeout=25, allow_redirects=True)
            r2.raise_for_status()
            return r2.content

    r.raise_for_status()
    return r.content


# ============================================================
# Config
# ============================================================
@dataclass
class MrawConfig:
    width: int = 1024
    height: int = 1024
    frame_rate: float = 60.0
    bitshift_right: int = 4
    start_time_offset: float = 3.0


# ============================================================
# Helpers
# ============================================================
def parse_ranges(text: str) -> List[Tuple[int, int]]:
    """
    Parse ranges like: "0-25, 250-360"
    End is EXCLUSIVE (Python slicing style).
    """
    text = (text or "").strip()
    if not text:
        return []
    out: List[Tuple[int, int]] = []
    for p in text.split(","):
        p = p.strip()
        if not p:
            continue
        if "-" not in p:
            raise ValueError(f"Bad range '{p}'. Use '0-25, 250-360'.")
        a, b = p.split("-", 1)
        i0, i1 = int(a.strip()), int(b.strip())
        if i1 <= i0:
            raise ValueError(f"Range end must be > start: '{p}'")
        out.append((i0, i1))
    return out


def safe_clip_range(i0: int, i1: int, n: int) -> Tuple[int, int]:
    return max(0, min(n, i0)), max(0, min(n, i1))


def extract_shot_no(path: str) -> str:
    """
    Extract shot number from filename like .../INPA35U_192290.mraw -> 192290
    If not found, return basename.
    """
    base = os.path.basename(path)
    m = re.search(r"INPA35U_(\d+)\.mraw$", base, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    # fallback: any digits
    m2 = re.search(r"(\d+)", base)
    return m2.group(1) if m2 else base


def load_mraw_memmap(path: str, cfg: MrawConfig) -> Tuple[np.ndarray, int]:
    """
    Memory-map the .mraw file to avoid upload limits & large RAM usage.
    Returns (float32 array, num_frames).
    """
    n_pix = cfg.width * cfg.height
    raw = np.memmap(path, dtype=np.uint16, mode="r")
    n_frames = raw.size // n_pix
    if n_frames <= 0:
        raise ValueError("No frames detected. Check width/height.")
    a = raw[: n_frames * n_pix].reshape((n_frames, cfg.height, cfg.width))
    if cfg.bitshift_right > 0:
        a = (a >> cfg.bitshift_right)
    return a.astype(np.float32), int(n_frames)


def compute_background(a: np.ndarray, bg_ranges: List[Tuple[int, int]]) -> np.ndarray:
    n = a.shape[0]
    if not bg_ranges:
        raise ValueError("No background ranges provided.")
    stacks = []
    for i0, i1 in bg_ranges:
        i0c, i1c = safe_clip_range(i0, i1, n)
        if i1c > i0c:
            stacks.append(a[i0c:i1c])
    if not stacks:
        raise ValueError("Background ranges select zero frames.")
    bg_stack = np.concatenate(stacks, axis=0)
    return np.median(bg_stack, axis=0)


def total_signal_over_time(a: np.ndarray, bg: np.ndarray) -> np.ndarray:
    n = a.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        f = np.clip(a[i] - bg, 0, None)
        out[i] = float(np.mean(f))
    return out


def normalize_0_1(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    xmin, xmax = float(np.min(x)), float(np.max(x))
    if abs(xmax - xmin) < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - xmin) / (xmax - xmin)).astype(np.float32)


def make_time_axis(n: int, fps: float, offset: float) -> np.ndarray:
    duration = n / fps
    return offset + np.linspace(0, duration, n)


def processed_frame(a: np.ndarray, bg: np.ndarray, idx: int) -> np.ndarray:
    return np.clip(a[idx] - bg, 0, None)


def frame_to_rgb_inpa(frame: np.ndarray, use_colormap: bool = True) -> np.ndarray:
    f01 = normalize_0_1(frame)
    g8 = (np.clip(f01, 0, 1) * 255).astype(np.uint8)
    if use_colormap:
        bgr = cv2.applyColorMap(g8, cv2.COLORMAP_TURBO)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.stack([g8, g8, g8], axis=-1)


# ============================================================
# Difference colormaps (Signed BRW + positive-only + negative-only)
# ============================================================
def _auto_vlim(diff: np.ndarray) -> float:
    v = float(np.percentile(np.abs(diff.astype(np.float32)), 99))
    if v <= 1e-12:
        v = float(np.max(np.abs(diff)) + 1e-12)
    return v


def brw_colormap_signed(diff: np.ndarray, vlim: Optional[float] = None) -> np.ndarray:
    d = diff.astype(np.float32)
    if vlim is None:
        vlim = _auto_vlim(d)
    x = np.clip(d / vlim, -1.0, 1.0)

    r = np.ones_like(x, dtype=np.float32)
    g = np.ones_like(x, dtype=np.float32)
    b = np.ones_like(x, dtype=np.float32)

    neg = x < 0
    pos = x > 0

    # Negative: white -> blue
    b[neg] = 1.0
    r[neg] = 1.0 + x[neg]
    g[neg] = 1.0 + x[neg]

    # Positive: white -> red
    r[pos] = 1.0
    g[pos] = 1.0 - x[pos]
    b[pos] = 1.0 - x[pos]

    rgb = np.stack([r, g, b], axis=-1)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def red_white_colormap(pos: np.ndarray, vlim: float) -> np.ndarray:
    p = np.clip(pos.astype(np.float32) / vlim, 0.0, 1.0)
    r = np.ones_like(p)
    g = 1.0 - p
    b = 1.0 - p
    rgb = np.stack([r, g, b], axis=-1)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def blue_white_colormap(neg_mag: np.ndarray, vlim: float) -> np.ndarray:
    n = np.clip(neg_mag.astype(np.float32) / vlim, 0.0, 1.0)
    b = np.ones_like(n)
    r = 1.0 - n
    g = 1.0 - n
    rgb = np.stack([r, g, b], axis=-1)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


# ============================================================
# Video export
# IMPORTANT: Browser preview often FAILS if codec is not H.264.
# We generate mp4v first (via OpenCV), then (if ffmpeg exists) convert to H.264.
# ============================================================
def write_video_opencv_mp4v(
    a: np.ndarray,
    bg: np.ndarray,
    out_path: str,
    fps: float,
    start: int,
    end: int,
    downscale: float,
    use_colormap: bool,
) -> None:
    n = a.shape[0]
    start = max(0, min(n - 1, int(start)))
    end = max(1, min(n, int(end)))
    if end <= start:
        raise ValueError("End frame must be > start frame.")

    f0 = processed_frame(a, bg, start)
    rgb0 = frame_to_rgb_inpa(f0, use_colormap=use_colormap)
    if downscale != 1.0:
        rgb0 = cv2.resize(rgb0, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)

    h, w = rgb0.shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open. Try a different output folder/permissions.")

    for i in range(start, end):
        fi = processed_frame(a, bg, i)
        rgb = frame_to_rgb_inpa(fi, use_colormap=use_colormap)
        if downscale != 1.0:
            rgb = cv2.resize(rgb, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    writer.release()


def ffmpeg_convert_to_h264(in_path: str, out_path: str) -> bool:
    """
    Convert to H.264 (avc1) + yuv420p for maximum browser compatibility.
    Returns True if conversion succeeded.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False

    cmd = [
        ffmpeg, "-y",
        "-i", in_path,
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_path
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except Exception:
        return False


# ============================================================
# Streamlit App
# ============================================================
st.set_page_config(page_title="INPA Signal Analysis", layout="wide")

# ---------- Header with logos ----------
h1, h2, h3 = st.columns([1, 3, 1])
with h1:
    try:
        st.image(download_gdrive_file_bytes(SOKENDAI_FILE_ID), width=140)
    except Exception:
        st.caption("SOKENDAI logo not loaded (check Drive sharing: 'Anyone with the link').")

with h2:
    st.markdown(
        "<h1 style='text-align:center; margin-bottom:0;'>INPA Signal Analysis</h1>"
        "<p style='text-align:center; margin-top:6px;'>Total Signal · Multi-shot Compare · Difference Maps · Video Export</p>",
        unsafe_allow_html=True
    )

with h3:
    try:
        st.image(download_gdrive_file_bytes(NIFS_FILE_ID), width=140)
    except Exception:
        st.caption("NIFS logo not loaded (check Drive sharing: 'Anyone with the link').")

st.divider()

# ---------- Sidebar ----------
st.sidebar.header("Input: one or multiple .mraw files (no upload limit)")
st.sidebar.caption("Enter file paths (one per line). Shot No. is parsed from INPA35U_XXXXXX.mraw.")
paths_text = st.sidebar.text_area(
    "MRAW paths",
    value="",
    placeholder="/Users/hand/Downloads/INPA35U_192290.mraw\n/Users/hand/Downloads/INPA35U_192291.mraw",
    height=120,
)

st.sidebar.header("MRAW Settings")
cfg = MrawConfig(
    width=int(st.sidebar.number_input("Width", value=1024, min_value=1, step=1)),
    height=int(st.sidebar.number_input("Height", value=1024, min_value=1, step=1)),
    frame_rate=float(st.sidebar.number_input("Frame rate (fps)", value=60.0, min_value=0.1, step=1.0)),
    bitshift_right=int(st.sidebar.number_input("Bitshift right (>>)", value=4, min_value=0, step=1)),
    start_time_offset=float(st.sidebar.number_input("Start time offset (s)", value=3.0, step=0.1)),
)

st.sidebar.header("Background")
st.sidebar.caption("Ranges use EXCLUSIVE end. Example: 0-25, 250-360")
bg_text = st.sidebar.text_input("Background ranges", value="0-25, 250-360")

st.sidebar.header("Display")
use_colormap = st.sidebar.checkbox("Use colormap for INPA images", value=True)
display_width = st.sidebar.number_input("Image display width (px)", value=650, min_value=200, max_value=2000, step=50)

st.sidebar.header("Difference (BRW + +/-)")
diff_vlim = st.sidebar.number_input("Diff color scale vlim (0 = auto robust)", value=0.0, min_value=0.0, step=1.0)

st.sidebar.header("Video")
downscale = st.sidebar.slider("Video downscale", 0.1, 1.0, 0.5, 0.1)
video_fps = st.sidebar.number_input("Video FPS", value=float(cfg.frame_rate), min_value=1.0, step=1.0)
preview_video_in_app = st.sidebar.checkbox("Preview exported video in app", value=True)

# ---------- Parse paths ----------
paths = [p.strip() for p in (paths_text or "").splitlines() if p.strip()]
if not paths:
    st.info("Add at least one .mraw path in the sidebar.")
    st.stop()

missing = [p for p in paths if (not os.path.exists(p) or not p.lower().endswith(".mraw"))]
if missing:
    st.error("These paths are invalid or not .mraw:\n" + "\n".join(missing))
    st.stop()

# ---------- Precompute bg ranges ----------
try:
    bg_ranges = parse_ranges(bg_text)
except Exception as e:
    st.error(f"Background ranges error: {e}")
    st.stop()

# ---------- Cache: load + bg + total signal per file ----------
@st.cache_data(show_spinner=True)
def load_bg_signal(path: str, cfg_: MrawConfig, bg_ranges_: List[Tuple[int, int]]):
    a, n = load_mraw_memmap(path, cfg_)
    bg = compute_background(a, bg_ranges_)
    sig = total_signal_over_time(a, bg)
    sig_norm = normalize_0_1(sig)
    t = make_time_axis(n, cfg_.frame_rate, cfg_.start_time_offset)
    meta = {
        "frames": n,
        "fps": cfg_.frame_rate,
        "duration": n / cfg_.frame_rate,
        "size_mb": os.path.getsize(path) / (1024 * 1024),
        "shot": extract_shot_no(path),
    }
    return a, bg, sig, sig_norm, t, meta

data_by_shot = []
for p in paths:
    a, bg, sig, sig_norm, t, meta = load_bg_signal(p, cfg, bg_ranges)
    data_by_shot.append((p, a, bg, sig, sig_norm, t, meta))

# ---------- Summary ----------
st.subheader("Loaded Shots")
for (p, _a, _bg, _sig, _sig_norm, _t, meta) in data_by_shot:
    st.write(
        f"- Shot **{meta['shot']}** | {meta['size_mb']:.1f} MB | "
        f"Frames: {meta['frames']} | FPS: {meta['fps']:.3f} | Duration: {meta['duration']:.3f} s | "
        f"File: `{p}`"
    )

st.divider()

# ============================================================
# 1) Multi-shot signal comparison (overlay)
# ============================================================
st.subheader("Multi-shot Total INPA Signal Comparison (Normalized 0–1)")
fig = go.Figure()
for (p, _a, _bg, _sig, sig_norm, t, meta) in data_by_shot:
    fig.add_trace(go.Scatter(x=t, y=sig_norm, mode="lines", name=f"Shot {meta['shot']}"))
fig.update_layout(
    height=320,
    margin=dict(l=10, r=10, t=10, b=10),
    xaxis_title="Time (s)",
    yaxis_title="Normalized INPA Intensity",
    legend_title="Shots",
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ============================================================
# 2) Frame view + difference for a selected shot
# ============================================================
st.subheader("Frame Viewer and Difference Maps")

shots = [meta["shot"] for (_p, _a, _bg, _sig, _sig_norm, _t, meta) in data_by_shot]
shot_choice = st.selectbox("Select shot for image/difference analysis", shots, index=0)

# find chosen
chosen = None
for (p, a, bg, sig, sig_norm, t, meta) in data_by_shot:
    if meta["shot"] == shot_choice:
        chosen = (p, a, bg, sig, sig_norm, t, meta)
        break

if chosen is None:
    st.error("Selected shot not found.")
    st.stop()

p, a, bg, sig, sig_norm, t, meta = chosen

colL, colR = st.columns([1.2, 1.0], gap="large")

with colL:
    st.markdown(f"**Shot {meta['shot']}** signal")
    fig_s = go.Figure()
    fig_s.add_trace(go.Scatter(x=t, y=sig_norm, mode="lines", name=f"Shot {meta['shot']}"))
    fig_s.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Time (s)",
        yaxis_title="Normalized INPA Intensity",
    )
    st.plotly_chart(fig_s, use_container_width=True)

    # frame pick
    if "frame_idx" not in st.session_state:
        st.session_state["frame_idx"] = 0
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Jump to MAX (this shot)"):
            st.session_state["frame_idx"] = int(np.argmax(sig_norm))
    with b2:
        if st.button("Jump to MIN (this shot)"):
            st.session_state["frame_idx"] = int(np.argmin(sig_norm))
    with b3:
        st.caption("Slider below")

    frame_idx = st.slider("Frame index", 0, meta["frames"] - 1, int(st.session_state["frame_idx"]), 1)
    st.session_state["frame_idx"] = frame_idx

with colR:
    st.markdown("**Selected frame image**")
    t_frame = cfg.start_time_offset + frame_idx / cfg.frame_rate
    st.write(f"Frame **{frame_idx}** → Time **{t_frame:.4f} s** | I_norm **{sig_norm[frame_idx]:.4f}**")
    fr = processed_frame(a, bg, frame_idx)
    rgb = frame_to_rgb_inpa(fr, use_colormap=use_colormap)
    st.image(rgb, width=int(display_width))

st.divider()

# ============================================================
# 3) Compare multiple frames + BRW diff (+ / - maps)
# ============================================================
st.subheader("Compare Frames and Difference (Signed BRW + Positive-only + Negative-only)")

default_compare = sorted(list(set([int(np.argmax(sig_norm)), int(np.argmin(sig_norm))])))
compare = st.multiselect(
    "Frames to compare (select 2+ for difference)",
    list(range(meta["frames"])),
    default=default_compare,
)

if compare:
    show_n = min(6, len(compare))
    cols = st.columns(min(3, show_n))
    for i in range(show_n):
        idx = int(compare[i])
        fr_i = processed_frame(a, bg, idx)
        rgb_i = frame_to_rgb_inpa(fr_i, use_colormap=use_colormap)
        ti = cfg.start_time_offset + idx / cfg.frame_rate
        cols[i % len(cols)].markdown(f"**Frame {idx}**  \nTime={ti:.4f}s  \nI={sig_norm[idx]:.4f}")
        cols[i % len(cols)].image(rgb_i, width=int(display_width))

    if len(compare) >= 2:
        A, B = int(compare[0]), int(compare[1])
        fa = processed_frame(a, bg, A)
        fb = processed_frame(a, bg, B)
        diff = fa - fb

        vlim = None if diff_vlim == 0.0 else float(diff_vlim)
        if vlim is None:
            vlim = _auto_vlim(diff)

        diff_brw = brw_colormap_signed(diff, vlim=vlim)
        pos = np.clip(diff, 0, None)
        neg_mag = np.clip(-diff, 0, None)
        diff_pos = red_white_colormap(pos, vlim=vlim)
        diff_neg = blue_white_colormap(neg_mag, vlim=vlim)

        st.markdown(f"### Difference Results (A − B): Frame {A} − Frame {B} (Shot {meta['shot']})")
        st.caption(f"Color scale: vlim = {vlim:.6g}  (blue negative / red positive)")

        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**Signed BRW**")
            st.image(diff_brw, width=int(display_width))
        with d2:
            st.markdown("**Positive-only (Red)**")
            st.image(diff_pos, width=int(display_width))
        with d3:
            st.markdown("**Negative-only (Blue)**")
            st.image(diff_neg, width=int(display_width))
else:
    st.info("Select at least one frame to compare.")

st.divider()

# ============================================================
# 4) Video export + in-app preview (fix preview by converting to H.264 if ffmpeg exists)
# ============================================================
st.subheader("Export Video and Preview in Website")

v1, v2, v3 = st.columns([1, 1, 1])
with v1:
    v_start = st.number_input("Start frame", value=0, min_value=0, max_value=meta["frames"] - 1, step=1)
with v2:
    v_end = st.number_input("End frame (exclusive)", value=min(meta["frames"], 200), min_value=1, max_value=meta["frames"], step=1)
with v3:
    st.caption("End is exclusive (Python slicing).")

st.caption(f"Video FPS setting: {float(video_fps):.3f} fps")

if st.button("Export MP4"):
    try:
        with st.spinner("Rendering video..."):
            # 1) write mp4v from OpenCV
            tmp1 = tempfile.NamedTemporaryFile(delete=False, suffix="_mp4v.mp4")
            tmp1.close()
            write_video_opencv_mp4v(
                a=a, bg=bg, out_path=tmp1.name,
                fps=float(video_fps),
                start=int(v_start),
                end=int(v_end),
                downscale=float(downscale),
                use_colormap=use_colormap,
            )

            # 2) convert to H.264 for browser preview (especially Safari)
            tmp2 = tempfile.NamedTemporaryFile(delete=False, suffix="_h264.mp4")
            tmp2.close()
            ok = ffmpeg_convert_to_h264(tmp1.name, tmp2.name)

            final_path = tmp2.name if ok else tmp1.name
            if not ok:
                st.warning(
                    "MP4 preview may fail because the OpenCV codec (mp4v) is not always browser-compatible.\n"
                    "Install ffmpeg to enable automatic conversion to H.264 (recommended for Safari).\n"
                    "Mac: `brew install ffmpeg`"
                )

            with open(final_path, "rb") as f:
                mp4_bytes = f.read()

            st.success("Video exported successfully.")

            if preview_video_in_app:
                st.markdown("### Video Preview")
                st.video(mp4_bytes)  # should work after H.264 conversion

            st.download_button(
                "Download MP4",
                data=mp4_bytes,
                file_name=f"inpa_shot_{meta['shot']}.mp4",
                mime="video/mp4",
            )

        # cleanup
        for fp in [tmp1.name, tmp2.name]:
            try:
                os.remove(fp)
            except Exception:
                pass

    except Exception as e:
        st.error(f"Video export failed: {e}")