"""Gradio web interface for DeepSTORM3D PSF characterization."""
import io
import json
import math
import os
import queue
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import tifffile
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from config.config import (
    Config, UserConfig, AdvancedConfig, TrainingDataConfig, TrainingRunConfig, InferenceRunConfig,
)
from config.emitter_centers import (
    PROJECT_DIR as DATA_ROOT_DIR, ZSTACK_FILES_PATH,
    ZSTACK_FILE, CENTRAL_BEAD_COORDINATES_PIXEL, OFFAXIS_ZSTACK_FILES, OFFAXIS_COORDS_PIXEL,
)
from func_utils import characterize_PSF, _load_external_mask
import app_utils

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SAVE_PATH = str(PROJECT_DIR / "config" / "config.json")
MICROSCOPES_PATH = str(PROJECT_DIR / "config" / "microscopes.json")
# Where Calibration Setup saves cropped emitters — NOT the Gradio upload's own temp copy path
# (that lands in the OS temp dir, e.g. AppData\Local\Temp\gradio\<hash>\..., which isn't a
# sensible permanent home for real output data).
CALIBRATION_EMITTERS_DIR = PROJECT_DIR / "calibration_setup_emitters"
# phase_retrieval() (app_utils.py) hardcodes this exact path for its per-bead exp/sim outputs —
# not configurable via pr_dict/param_dict, so this constant must track that literal default.
RESULTS_DIR = PROJECT_DIR / "phase_retrieval_outputs"
# Same Gradio-temp-path gotcha as CALIBRATION_EMITTERS_DIR above, hitting "Calibration folder"
# mode too: gr.File(file_count="directory") uploads each file into its OWN per-file hash
# subdirectory (AppData\Local\Temp\gradio\<hash>\<filename>), not one shared folder — so
# os.path.commonpath() across the uploaded paths collapses to their shared ancestor (just
# ...\Temp\gradio), one level above where any actual file lives. Resolving project_dir/filename
# against that then 404s. Fix: copy the uploaded files into one real, stable folder here instead
# of trying to reuse Gradio's own scattered temp layout as project_dir.
CALIBRATION_FOLDER_IMPORTS_DIR = PROJECT_DIR / "calibration_folder_imports"
# uploads are copied here so the path saved in config.json outlives Gradio's temp copy
STARTING_MASKS_DIR = PROJECT_DIR / "starting_masks"

MICROSCOPE_FIELDS = ["M", "NA", "n_immersion", "f_4f", "ps_camera", "ps_BFP", "n_sample", "bitdepth"]


def _short_stem(stem: str, head: int = 14, tail: int = 13) -> str:
    """Start and end of a long raw-file name, e.g. 'behind_obj_exc~step0.2um_027'."""
    return stem if len(stem) <= head + tail + 1 else f"{stem[:head]}~{stem[-tail:]}"


def _make_emitters_out_dir(raw_stem: str) -> str:
    """A fresh, uniquely-timestamped Calibration Setup output folder — one per upload/Restart
    All, never reused — so separate picking sessions on the same raw file (or a restart within
    one) never pile near-duplicate crops (e.g. the same emitter re-picked a pixel or two off)
    into a shared folder."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]  # strftime alone is only 1-second resolution; two scans of
    # the same raw file within the same second would otherwise collide into one folder.
    # kept short: browsers upload files under paths over 260 chars as empty
    return str(CALIBRATION_EMITTERS_DIR / f"{_short_stem(raw_stem)}_{timestamp}_{suffix[:4]}")


def _servable_path(path):
    """path if it is an existing file Gradio may serve (inside the project), else None."""
    if not path:
        return None
    p = Path(path).resolve()
    return str(p) if p.is_file() and PROJECT_DIR in p.parents else None


def _import_starting_mask(tmp_path: str) -> str:
    STARTING_MASKS_DIR.mkdir(exist_ok=True)
    dest = STARTING_MASKS_DIR / Path(tmp_path).name
    shutil.copyfile(tmp_path, dest)
    return str(dest)


def _import_calib_folder(tif_paths: list) -> str:
    """Copies each uploaded calibration TIFF (each sitting in its own Gradio temp-upload
    subdirectory) into one fresh, real, flat folder under CALIBRATION_FOLDER_IMPORTS_DIR, and
    returns that folder's path. This is the "Calibration folder" analog of
    _make_emitters_out_dir — one real place the rest of the app can treat as project_dir,
    instead of trying to reconstruct a shared folder out of Gradio's own scattered per-file
    temp layout."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]  # strftime alone is only 1-second resolution; two scans
    # within the same second (e.g. a fast re-browse, or concurrent clients on a shared server)
    # would otherwise resolve to the identical folder and exist_ok=True would silently merge
    # their files together.
    out_dir = CALIBRATION_FOLDER_IMPORTS_DIR / f"{timestamp}_{suffix}"
    os.makedirs(out_dir, exist_ok=False)
    for p in tif_paths:
        shutil.copy2(p, out_dir / os.path.basename(p))
    return str(out_dir)


CRITICAL_CSS = """
.status-error {
    color: #e53935 !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    border: 2px solid #e53935 !important;
    background: rgba(229, 57, 53, 0.08) !important;
}
#onaxis_picker [data-testid="block-info"] {
    font-size: 1.15rem;
    font-weight: 600;
}
#td_sliders { gap: 4px !important; }
#td_sliders .row { gap: 6px !important; }
#td_sliders .block { padding: 2px 8px !important; }
#td_sliders [data-testid="block-info"] { margin-bottom: 0 !important; font-size: 0.85rem; }
#td_samples img, #td_real img, #train_sample img { image-rendering: pixelated; }
/* real crop sits at the frame image's vertical middle (bottom padding offsets the frame slider below the image) */
#td_real_col { align-self: stretch; justify-content: center; padding-bottom: var(--td-real-shift, 90px); }
.critical-config {
    border: 2px solid #d9534f;
    border-radius: 10px;
    padding: 14px;
    background: rgba(217, 83, 79, 0.06);
}
.confirm-btn {
    background: rgba(92, 184, 92, 0.18) !important;
    border: 1px solid rgba(92, 184, 92, 0.55) !important;
    color: #3c763d !important;
}
.confirm-btn:hover {
    background: rgba(92, 184, 92, 0.30) !important;
}
.status-ok textarea, .status-ok input {
    color: #2e7d32 !important;
}
.clear-btn {
    background: rgba(217, 83, 79, 0.12) !important;
    border: 1px solid rgba(217, 83, 79, 0.45) !important;
    color: #a94442 !important;
}
.clear-btn:hover {
    background: rgba(217, 83, 79, 0.22) !important;
}
.restart-btn {
    background: #1a1a1a !important;
    border: 1px solid #1a1a1a !important;
    color: #fff !important;
}
.restart-btn:hover {
    background: #3a3a3a !important;
}
.calib-instructions {
    border-left: 5px solid #2a7ae2;
    background: rgba(42, 122, 226, 0.08);
    border-radius: 6px;
    padding: 10px 14px !important;
}
.calib-instructions p {
    font-size: 1.25rem !important;
    line-height: 1.5 !important;
    font-weight: 500;
}
.calib-instructions.calib-instructions-long p {
    font-size: 1rem !important;
}
#calib-tabs [role="tablist"] {
    display: flex !important;
    width: 100%;
}
#calib-tabs button[role="tab"] {
    flex: 1 1 0;
    justify-content: center;
    font-size: 1.1rem;
    font-weight: 600;
}
.calib-title h2 {
    text-align: center;
}
#calib_raw_upload .wrap {
    display: flex !important;
    flex-direction: row !important;
    align-items: center;
    gap: 6px;
}
#calib_raw_upload .icon-wrap {
    width: 1.2em !important;
    height: 1.2em !important;
    margin: 0 !important;
}
#calib_raw_upload .or {
    margin: 0 !important;
}
.pr-progress {
    height: 4px;
    border-radius: 2px;
    overflow: hidden;
    background: var(--border-color-primary);
}
.pr-progress-fill {
    height: 100%;
    background: var(--color-accent);
    transition: width 0.2s linear;
}
.pr-progress-caption {
    font-size: 11px;
    text-align: right;
    color: var(--body-text-color-subdued);
}
/* styled on an inner element so Gradio's own show/hide of the wrapper still applies */
#calib-mode-modal {
    position: fixed !important;
    inset: 0;
    z-index: 1000;
    background: rgba(0, 0, 0, 0.5) !important;
    display: flex !important;
    align-items: center;
    justify-content: center;
}
#calib-mode-modal > .calib-modal-card {
    max-width: 560px;
    width: 90%;
    flex-grow: 0 !important;
    background: var(--background-fill-primary);
    border-radius: 12px;
    padding: 24px !important;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.35);
}
"""

# Draws a square/rectangle "cursor" that tracks the mouse over an image and resizes live to
# match the currently-typed crop dimensions (in the image's own pixel space, not CSS pixels --
# scaled by the displayed <img>'s naturalWidth/naturalHeight vs. its on-screen size). Runs once
# at page load via demo.load(..., js=...); a real <script> tag inside gr.HTML would NOT execute
# (browsers don't run scripts inserted via innerHTML), so this is Gradio's actual supported
# mechanism for custom page-load JS. Uses elem_id + a generic `#id img` / `#id input` descendant
# selector rather than guessing at Gradio's internal component class names, and re-queries the
# DOM on every mousemove rather than caching the <img> node, so it keeps working even if Gradio
# replaces that node on a later image update (e.g. after marking a region).
SETUP_CROP_CURSOR_JS = """
() => {
    function readNumberInput(elemId) {
        const el = document.getElementById(elemId);
        const inp = el ? el.querySelector('input') : null;
        const v = inp ? parseFloat(inp.value) : NaN;
        return (isNaN(v) || v <= 0) ? 0 : v;
    }
    function calibPickLabel() {
        const el = document.getElementById('calib_setup_instruction');
        const text = el ? el.innerText : '';
        const off = text.match(/off-axis emitter #([0-9]+)/i);
        if (off) return 'Off-Axis #' + off[1];
        return /on-axis/i.test(text) ? 'On-Axis' : '';
    }
    function setupCropCursor(imageId, widthId, heightId, colorOrFn, labelFn) {
        const overlay = document.createElement('div');
        overlay.style.position = 'fixed';
        overlay.style.pointerEvents = 'none';
        overlay.style.display = 'none';
        overlay.style.zIndex = '9999';
        overlay.style.boxSizing = 'border-box';
        overlay.style.borderWidth = '2px';
        overlay.style.borderStyle = 'solid';
        document.body.appendChild(overlay);
        const label = document.createElement('div');
        Object.assign(label.style, {
            position: 'fixed', pointerEvents: 'none', display: 'none', zIndex: '9999',
            font: 'bold 12px sans-serif', whiteSpace: 'nowrap', padding: '1px 5px',
            borderRadius: '3px', background: 'rgba(0, 0, 0, 0.65)', transform: 'translateX(-50%)',
        });
        document.body.appendChild(label);

        document.addEventListener('mousemove', (e) => {
            label.style.display = 'none';
            const container = document.getElementById(imageId);
            const img = container ? container.querySelector('img') : null;
            if (!img) { overlay.style.display = 'none'; return; }
            const rect = img.getBoundingClientRect();
            const inside = e.clientX >= rect.left && e.clientX <= rect.right &&
                           e.clientY >= rect.top && e.clientY <= rect.bottom;
            if (!inside) { overlay.style.display = 'none'; return; }
            img.style.cursor = 'none';
            const wPx = readNumberInput(widthId);
            const hPx = readNumberInput(heightId);
            if (!wPx || !hPx || !img.naturalWidth || !img.naturalHeight) {
                overlay.style.display = 'none';
                return;
            }
            const scaleX = rect.width / img.naturalWidth;
            const scaleY = rect.height / img.naturalHeight;
            const wCss = wPx * scaleX;
            const hCss = hPx * scaleY;
            const color = typeof colorOrFn === 'function' ? colorOrFn() : colorOrFn;
            overlay.style.borderColor = color;
            overlay.style.background = 'transparent';  // hollow interior, border only -- matches
            // the confirmed/pending marks _draw_box draws directly on the image elsewhere
            overlay.style.width = wCss + 'px';
            overlay.style.height = hCss + 'px';
            overlay.style.left = (e.clientX - wCss / 2) + 'px';
            overlay.style.top = (e.clientY - hCss / 2) + 'px';
            overlay.style.display = 'block';

            const text = labelFn ? labelFn() : '';
            if (text) {
                label.textContent = text;
                label.style.color = color;
                label.style.left = e.clientX + 'px';
                label.style.display = 'block';
                const above = e.clientY - hCss / 2 - label.offsetHeight - 2;
                // flip below the square when there's no room above it inside the image
                label.style.top = (above >= rect.top ? above : e.clientY + hCss / 2 + 2) + 'px';
            }
        });
    }

    setupCropCursor('calib_raw_image', 'calib_crop_size', 'calib_crop_size', '#ff2828', calibPickLabel);
    setupCropCursor('td_frame_image', 'td_canvas_size', 'td_canvas_size', '#ff2828');

    // centre the real crop on the frame image (not on frame + slider) by padding its column's bottom
    setInterval(() => {
        const frame = document.getElementById('td_frame_image');
        const col = document.getElementById('td_real_col');
        if (!frame || !col || !col.parentElement || !frame.offsetHeight) return;
        const gap = col.parentElement.getBoundingClientRect().bottom - frame.getBoundingClientRect().bottom;
        col.style.setProperty('--td-real-shift', Math.max(0, Math.round(gap)) + 'px');
    }, 400);

    // status boxes are filled by the server without input events, so poll; long logs are skipped
    const ERROR_RE = /(^|\\s)\\[?ERROR\\b/;
    setInterval(() => {
        document.querySelectorAll('textarea, input[type=text]').forEach(el => {
            el.classList.toggle('status-error', el.value.length < 1500 && ERROR_RE.test(el.value));
        });
    }, 400);
}
"""


def _default_config() -> Config:
    """Same experiment defaults main.py uses, for when no saved config.json exists yet.

    project_dir points directly at the folder holding the z-stack files (folded together with
    ZSTACK_FILES_PATH) rather than relying on zstack_folder, since the GUI no longer exposes
    that field — it always constructs UserConfig with zstack_folder defaulted to "".
    """
    return Config(
        user=UserConfig(
            project_dir=str(DATA_ROOT_DIR / ZSTACK_FILES_PATH),
            zstack_file=ZSTACK_FILE,
            central_bead_coordinates_pixel=CENTRAL_BEAD_COORDINATES_PIXEL,
            offaxis_zstack_files=OFFAXIS_ZSTACK_FILES,
            offaxis_coords_pixel=OFFAXIS_COORDS_PIXEL,
            external_mask=None,
        )
    )


def _load_microscopes() -> dict:
    """Read the named-microscope-preset library, tolerating a missing/corrupt file."""
    try:
        with open(MICROSCOPES_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_microscopes(microscopes: dict):
    with open(MICROSCOPES_PATH, "w") as f:
        json.dump(microscopes, f, indent=2)


class _StreamToQueue(io.TextIOBase):
    """Redirect stdout writes into a thread-safe queue for GUI streaming."""

    def __init__(self, q: queue.SimpleQueue):
        self._q = q

    def write(self, s: str) -> int:
        if s:
            self._q.put(s)
        return len(s)

    def flush(self):
        pass


def _fourier_upsample(img: np.ndarray, factor: int) -> np.ndarray:
    """Band-limited upsampling: the spectrum's positive/negative-frequency blocks are copied
    into the corners of a zero-filled, factor-times larger spectrum (sample k lands on k*factor)."""
    H, W = img.shape
    spec = np.fft.fft2(img)
    big = np.zeros((factor * H, factor * W), dtype=complex)
    hp, wp = (H + 1) // 2, (W + 1) // 2  # non-negative frequencies
    hn, wn = H - hp, W - wp              # negative frequencies
    big[:hp, :wp] = spec[:hp, :wp]
    big[:hp, big.shape[1] - wn:] = spec[:hp, wp:]
    big[big.shape[0] - hn:, :wp] = spec[hp:, :wp]
    big[big.shape[0] - hn:, big.shape[1] - wn:] = spec[hp:, wp:]
    return np.fft.ifft2(big) * factor ** 2


def _smooth_phase_for_display(phase: np.ndarray, factor: int = 4) -> np.ndarray:
    """Display-only: zero-pad the spectrum of exp(i*phase) to upsample it smoothly (interpolating
    the complex field avoids artifacts at the +-pi wraps). Outside the aperture, where the
    field and so the phase are exactly 0, stays 0 as before."""
    support = (phase != 0).astype(np.float64)
    field = _fourier_upsample(support * np.exp(1j * phase), factor)
    smooth = np.angle(field)
    smooth[_fourier_upsample(support, factor).real < 0.5] = 0.0
    return smooth


def _build_live_figure(live_box: dict):
    """Build the training-progress panel from the latest app_utils._update_live_panel snapshot:
    mask-plane phase (bead-shifted) + effective BFP phase, stacked on the left, next to a rotating
    bead's multi-slice PSF grid (calculated vs. experimental) on top, loss/parameter history
    graphs on the bottom.

    Uses the matplotlib object-oriented API + an explicit Agg canvas (no pyplot global state),
    since this runs on the GUI polling thread while the training worker thread makes its own
    bare plt.* calls (phase_retrieval_with_displacement_iteration/iteration_<epoch>.jpg) — sharing
    pyplot's global figure stack across threads would race.
    """
    phase = live_box.get('phase')
    mask_phase = live_box.get('mask_phase')
    mask_shift_px = live_box.get('mask_shift_px', (0, 0))
    pred_slices = live_box.get('pred_slices')
    target_slices = live_box.get('target_slices')
    if phase is None or mask_phase is None or pred_slices is None or target_slices is None:
        return None

    slice_zi = live_box.get('slice_zi', [])
    slice_nfp = live_box.get('slice_nfp_um', [])
    bead_name = live_box.get('bead_name', '?')
    meta = live_box.get('meta', {})
    loss_hist = live_box.get('loss_history', [])
    d_hist = live_box.get('d_history', [])
    nfp_hist = live_box.get('nfp_offset_history', [])
    g_hist = live_box.get('g_sigma_history', [])

    n_slices = pred_slices.shape[0]
    fig = Figure(figsize=(2.5 + 2.0 * n_slices, 8), constrained_layout=True)
    FigureCanvasAgg(fig)
    subfig_top, subfig_bottom = fig.subfigures(2, 1, height_ratios=[2.2, 1])

    # ---- top: mask-plane phase (row 0) + effective BFP phase (row 1) on the left,
    top_gs = subfig_top.add_gridspec(2, 2 + n_slices, width_ratios=[1.3, 0.08] + [1] * n_slices)

    ax_mask_phase = subfig_top.add_subplot(top_gs[0, 0])
    im_mask_phase = ax_mask_phase.imshow(_smooth_phase_for_display(mask_phase), cmap="twilight")
    dx_px, dy_px = mask_shift_px
    ax_mask_phase.set_title(f"mask-plane phase\n(bead-shifted, Δ=({dx_px},{dy_px})px)", fontsize=9)
    ax_mask_phase.axis("off")
    subfig_top.colorbar(im_mask_phase, ax=ax_mask_phase, fraction=0.046, pad=0.04)

    ax_phase = subfig_top.add_subplot(top_gs[1, 0])
    im_phase = ax_phase.imshow(_smooth_phase_for_display(phase), cmap="twilight")
    ax_phase.set_title("effective BFP phase", fontsize=9)
    ax_phase.axis("off")
    subfig_top.colorbar(im_phase, ax=ax_phase, fraction=0.046, pad=0.04)

    ax_sep = subfig_top.add_subplot(top_gs[:, 1])
    ax_sep.set_xlim(0, 1)
    ax_sep.axvline(0.5, color="black", linewidth=3, alpha=0.8)
    ax_sep.axis("off")

    for col in range(n_slices):
        zi = slice_zi[col] if col < len(slice_zi) else col
        nfp = slice_nfp[col] if col < len(slice_nfp) else float('nan')

        ax_pred = subfig_top.add_subplot(top_gs[0, col + 2])
        ax_pred.imshow(pred_slices[col], cmap="gray")
        ax_pred.set_title(f"z{zi}\nNFP={nfp:.2f}um", fontsize=8)
        ax_pred.set_xticks([]); ax_pred.set_yticks([])
        if col == 0:
            ax_pred.set_ylabel("calculated", fontsize=9)

        ax_tgt = subfig_top.add_subplot(top_gs[1, col + 2])
        ax_tgt.imshow(target_slices[col], cmap="gray")
        ax_tgt.set_xticks([]); ax_tgt.set_yticks([])
        if col == 0:
            ax_tgt.set_ylabel("experimental", fontsize=9)

    subfig_top.suptitle(f"bead: {bead_name}", fontsize=10)

    # ---- bottom: loss + learned parameters over epochs ----
    ax_loss, ax_d, ax_nfp, ax_g = subfig_bottom.subplots(1, 4)
    x = list(range(len(loss_hist)))

    ax_loss.plot(x, loss_hist)
    ax_loss.set_yscale("log")
    ax_loss.set_title(f"loss={meta.get('loss', float('nan')):.4g}", fontsize=9)
    ax_loss.set_xlabel("epoch")

    ax_d.plot(x, d_hist, color="tab:orange")
    ax_d.set_title(f"d={meta.get('d', float('nan')):.1f}um", fontsize=9)
    ax_d.set_xlabel("epoch")

    ax_nfp.plot(x, nfp_hist, color="tab:green")
    ax_nfp.set_title(f"nfp_offset={meta.get('nfp_offset', float('nan')):.2f}um", fontsize=9)
    ax_nfp.set_xlabel("epoch")

    ax_g.plot(x, g_hist, color="tab:red")
    ax_g.set_title(f"g_sigma={meta.get('g_sigma', float('nan')):.3f}", fontsize=9)
    ax_g.set_xlabel("epoch")

    step, total = meta.get('step', '?'), meta.get('total_epochs')
    last = f"/{total - 1}" if total else ""
    if meta.get('phase') == "warmup":
        fig.suptitle(f"WARM-UP epoch {step}{last} — on-axis bead only")
    else:
        fig.suptitle(f"epoch {step}{last} — all beads, rotating")
    return fig


def _live_progress_html(live_box: dict) -> str:
    """Thin bar filling toward the next live-snapshot epoch; empty until warm-up is over."""
    prog = live_box.get('main_progress')
    if prog is None:
        return ""
    epoch, every, total = prog
    if epoch >= total - 1:
        return ""
    prev = (epoch // every) * every
    nxt = min(prev + every, total - 1)  # the last epoch always gets a snapshot
    pct = 100.0 * (epoch - prev) / max(nxt - prev, 1)
    return (f'<div class="pr-progress"><div class="pr-progress-fill" style="width:{pct:.1f}%"></div></div>'
            f'<div class="pr-progress-caption">next snapshot at epoch {nxt}</div>')


def _fmt_hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


_TR_INK, _TR_MUTED, _TR_GRID = "#1f2937", "#6b7280", "#e5e7eb"
_TR_TRAIN, _TR_VAL, _TR_LR, _TR_GT = "#2563eb", "#ea580c", "#7c3aed", "#22c55e"


def _style_train_axis(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=_TR_INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=_TR_MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=_TR_MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9ca3af")
    ax.tick_params(colors=_TR_MUTED, labelsize=8)
    ax.grid(axis="y", color=_TR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _fmt_num(v):
    """Readable number: 12,000 / 845.3 / 0.005 / 3.2e-06."""
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 1e-3 or a == 0:
        return f"{v:.4g}"
    return f"{v:.2g}"


def _train_yscale(ax, values):
    """Log scale only when the values span >20x; plain numbers otherwise (no 2.2x10^3-style ticks)."""
    from matplotlib.ticker import FuncFormatter
    v = [x for x in values if x is not None and np.isfinite(x) and x > 0]
    if v and max(v) / min(v) > 20:
        ax.set_yscale("log")
        return "log scale"
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _fmt_num(y)))
    return None


def _build_train_live_figure(live_box: dict):
    """Train Model live monitor: loss, learning rate and progress on top; the current epoch's
    validation frame (network input, its output, and the ground truth) below."""
    from matplotlib.ticker import MaxNLocator
    train_hist = live_box.get('train_loss_history')
    if train_hist is None:
        return None
    test_hist = live_box.get('test_loss_history', [])
    lr_hist = live_box.get('lr_history', [])
    epoch = live_box.get('epoch', 0)
    total_epochs = live_box.get('total_epochs', 0)
    best_metric = live_box.get('best_metric')
    no_improve = live_box.get('epochs_without_improvement', 0)
    early_stop = live_box.get('early_stopping_patience')

    fig = Figure(figsize=(12, 3.6), constrained_layout=True, facecolor="white")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, 4, width_ratios=[2.2, 1.3, 0.05, 1.2])
    ax_loss, ax_lr, ax_info = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 3])

    x = list(range(1, len(train_hist) + 1))
    # markers so a single epoch is visible (a one-point line draws nothing)
    ax_loss.plot(x, train_hist, color=_TR_TRAIN, linewidth=2, marker="o", markersize=3.5, label="Training")
    if test_hist:
        ax_loss.plot(x[:len(test_hist)], test_hist, color=_TR_VAL, linewidth=2, marker="o", markersize=3.5,
                     label="Validation")
        best_i = int(np.argmin(test_hist))
        ax_loss.axvline(best_i + 1, color=_TR_MUTED, linestyle="--", linewidth=1)
        ax_loss.plot(best_i + 1, test_hist[best_i], "o", color=_TR_VAL, markersize=7,
                     markeredgecolor="white", markeredgewidth=1.5, label=f"Best validation (epoch {best_i + 1})")
    scale = _train_yscale(ax_loss, list(train_hist) + list(test_hist))
    ax_loss.xaxis.set_major_locator(MaxNLocator(integer=True))
    _style_train_axis(ax_loss, "Loss", "Epoch", f"Loss ({scale})" if scale else "Loss")
    ax_loss.legend(fontsize=8, frameon=False, loc="best")

    ax_lr.plot(x[:len(lr_hist)], lr_hist, color=_TR_LR, linewidth=2, drawstyle="steps-post", marker="o", markersize=3.5)
    for ax in (ax_loss, ax_lr):
        ax.set_xlim(0.5, max(len(x), 1) + 0.5)
        if len(x) <= 10:
            ax.set_xticks(range(1, max(len(x), 1) + 1))  # MaxNLocator falls back to fractions on short ranges
    scale = _train_yscale(ax_lr, lr_hist)
    ax_lr.xaxis.set_major_locator(MaxNLocator(integer=True))
    _style_train_axis(ax_lr, "Learning rate", "Epoch", f"Learning rate ({scale})" if scale else "Learning rate")

    ax_info.axis("off")
    ax_info.set_title("Progress", loc="left", fontsize=11, fontweight="bold", color=_TR_INK)
    frac = min(1.0, epoch / total_epochs) if total_epochs else 0.0
    ax_info.add_patch(Rectangle((0, 0.86), 1.0, 0.07, transform=ax_info.transAxes, color=_TR_GRID, clip_on=False))
    ax_info.add_patch(Rectangle((0, 0.86), frac, 0.07, transform=ax_info.transAxes, color=_TR_TRAIN, clip_on=False))
    rows = [("Epoch", f"{epoch} / {total_epochs}"),
            ("Elapsed", _fmt_hms(live_box.get('elapsed_s', 0))),
            ("Remaining", _fmt_hms(live_box.get('eta_s', 0))),
            ("Current validation loss", _fmt_num(test_hist[-1]) if test_hist else "–"),
            ("Best validation loss", _fmt_num(best_metric) if best_metric is not None else "–"),
            ("Epochs without improvement", f"{no_improve} / {early_stop}" if early_stop else f"{no_improve}")]
    for k, (label, value) in enumerate(rows):
        yk = 0.72 - k * 0.13
        ax_info.text(0, yk, label, fontsize=9, color=_TR_MUTED, transform=ax_info.transAxes, va="center")
        ax_info.text(1, yk, value, fontsize=10, color=_TR_INK, fontweight="bold", ha="right",
                     transform=ax_info.transAxes, va="center")

    return fig


_TR_PURPLE = np.array([110, 30, 170], np.float32)
_TR_RING = np.array([34, 197, 94], np.uint8)


class _TrainLogFilter:
    """Keeps the training log readable: drops per-batch progress-bar redraws (the epoch bar shows
    those), per-epoch checkpoint/separator noise and repeated dataset banners."""
    DROP = ("train_batch", "test_batch", "(Avg. Loss", "--- EPOCH", "*** Saved LAST", "*** Saved BEST",
            "[memmap] packing", "[TRAIN] camera_size_px", "[TRAIN] tile_grid", "[TRAIN] use_memmap",
            "Volume2XYZ zrange")

    def __init__(self):
        self.buf, self.lines = "", []

    def feed(self, chunk):
        self.buf += chunk
        *done, self.buf = self.buf.split("\n")
        for line in done:
            line = line.split("\r")[-1].strip()  # a progress bar redraws its line with \r
            if line and not line.startswith(self.DROP) and "it/s]" not in line:
                self.lines.append(line)
        return "\n".join(self.lines)


def _fig_to_rgb(fig):
    if fig is None:
        return None
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _train_batch_bar(live_box: dict, finished: bool = False):
    """Progress within the current epoch: training batches, then validation batches."""
    total = live_box.get('total_epochs', 0)
    if finished:
        return _td_progress_html(live_box.get("epoch", 0), total or 1, f"Ended after {live_box.get('epoch', 0)} / {total} epochs")
    prog = live_box.get('batch_progress')
    if prog is None:
        return _td_progress_html(0, 1, "Preparing training data …")
    phase, done, n, ep = prog
    what = "training" if phase == "train" else "validation"
    return _td_progress_html(done, n, f"Epoch {ep} / {total}: {what} batch {done} / {n}")


def _train_sample_panel(live_box: dict, with_prediction: bool):
    """(RGB image, caption): the epoch's input frame with thin rings at the true emitters, and,
    with_prediction, the predicted emitters rendered as PSFs overlaid in purple."""
    inp = live_box.get('input_frame')
    if inp is None:
        return None, "Sample frame (appears after the first epoch)"
    up = 4
    lo, hi = np.percentile(inp, [1, 99.8])
    gray = np.clip((inp - lo) / ((hi - lo) or 1.0), 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=2) * 255.0
    pred = live_box.get('pred_psf')
    if with_prediction and pred is not None and pred.max() > 0:
        a = (np.clip(pred / pred.max(), 0, 1) * 0.85)[..., None]
        rgb = rgb * (1 - a) + _TR_PURPLE * a
    rgb = np.kron(rgb.astype(np.uint8), np.ones((up, up, 1), np.uint8))
    gt = live_box.get('gt_px')
    if gt is not None and len(gt):
        yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
        for col, row in gt:
            d = np.hypot(xx - (col + 0.5) * up, yy - (row + 0.5) * up)
            rgb[(d > 7.0) & (d < 8.2)] = _TR_RING
    name, ep = live_box.get('viz_frame_name', ''), live_box.get('viz_epoch', '')
    cap = f"Validation frame {name}, epoch {ep}: input, green rings = true emitters"
    if with_prediction:
        n = live_box.get('n_predicted')
        if pred is None:
            cap += " | no predicted emitters to show" if n == 0 or n is None else " | predicted PSFs unavailable (regenerate the training data)"
        else:
            cap += f" | purple = {n} predicted emitter(s) rendered as PSFs"
            if live_box.get('sample_jaccard') is not None:
                cap += f", Jaccard {live_box['sample_jaccard']:.2f}"
    return rgb, cap


def _build_inference_live_figure(live_box: dict):
    """Build the Inference tab's live debug window from app_utils.run_inference's latest
    snapshot: self-consistency loss history + an info panel on the left (real data has no
    ground truth, so this measures how well each tile's own decoded points reproduce its own
    raw predicted density -- see app_utils._self_consistency_loss), a separator, then the most
    recently processed throttled frames on the right, each with its detections overlaid in one
    color, all sharing one display scale (same reasoning as the Generate Training Data preview's shared
    vmin/vmax: without it, a frame with many/bright detections would auto-contrast away
    exactly the texture being sanity-checked). Same object-oriented Figure + FigureCanvasAgg
    convention as _build_train_live_figure."""
    loss_hist = live_box.get('loss_history')
    if loss_hist is None:
        return None
    recent_frames = live_box.get('recent_frames', [])

    n_frames = max(1, len(recent_frames))
    left_ratio, right_ratio = 1.3, 1.0 * n_frames
    fig = Figure(figsize=(3.2 + 3.0 * n_frames, 5.0), constrained_layout=True)
    FigureCanvasAgg(fig)
    subfig_left, subfig_right = fig.subfigures(1, 2, width_ratios=[left_ratio, right_ratio])

    ax_loss, ax_info = subfig_left.subplots(2, 1)
    x = list(range(1, len(loss_hist) + 1))
    ax_loss.plot(x, loss_hist, color="tab:orange")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("throttle tick")
    ax_loss.set_title(f"self-consistency loss (current={loss_hist[-1]:.3g})", fontsize=9)

    ax_info.axis("off")
    info_lines = [
        f"frame {live_box.get('frame', 0)} / {live_box.get('total_frames', 0)}",
        f"elapsed {_fmt_hms(live_box.get('elapsed_s', 0))}",
        f"ETA {_fmt_hms(live_box.get('eta_s', 0))}",
        f"detections: {live_box.get('total_detections', 0)}",
    ]
    ax_info.text(0.0, 0.5, "\n".join(info_lines), fontsize=10, va="center", family="monospace")

    if recent_frames:
        all_vals = np.concatenate([f.ravel() for f, _, _ in recent_frames])
        vmin, vmax = float(all_vals.min()), float(all_vals.max())
        frame_axes = subfig_right.subplots(1, len(recent_frames))
        if len(recent_frames) == 1:
            frame_axes = [frame_axes]
        for i, (ax, (raw_frame, x_pix, y_pix)) in enumerate(zip(frame_axes, recent_frames)):
            ax.imshow(raw_frame, cmap="gray", vmin=vmin, vmax=vmax)
            if len(x_pix) > 0:
                ax.scatter(x_pix, y_pix, s=16, facecolors='none', edgecolors='red', linewidths=1.0)
            ax.set_title(f"frame #{i + 1}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

        sep_x = left_ratio / (left_ratio + right_ratio)
        fig.add_artist(Line2D([sep_x, sep_x], [0.05, 0.95], transform=fig.transFigure,
                               color="black", linewidth=1.2))

    return fig


# ── Calibration Setup helpers (click-to-crop emitter picker) ──────────────────

_COORD_RE = re.compile(r"_x(\d+)_y(\d+)")


def _parse_coords_from_filename(name: str):
    """Extract (row, col) from a '..._x{col}_y{row}...' filename, or None if absent."""
    m = _COORD_RE.search(str(name))
    if not m:
        return None
    col, row = int(m.group(1)), int(m.group(2))
    return row, col


def _compass_tag(row_offset: int, col_offset: int) -> str:
    """8-way compass tag for a pixel offset from the on-axis bead. 'center' only for (0, 0)."""
    if row_offset == 0 and col_offset == 0:
        return "center"
    # -row_offset so "up" (smaller row index) reads as a positive angle, matching compass intuition
    angle = math.degrees(math.atan2(-row_offset, col_offset)) % 360
    sectors = [
        (22.5, "right"), (67.5, "topRight"), (112.5, "top"), (157.5, "topLeft"),
        (202.5, "left"), (247.5, "bottomLeft"), (292.5, "bottom"), (337.5, "bottomRight"),
        (360.0, "right"),
    ]
    for boundary, tag in sectors:
        if angle < boundary:
            return tag
    return "right"  # unreachable, angle < 360 always matches above


def _crop_window(row: int, col: int, size: int, H: int, W: int):
    """Bounding box (r0, r1, c0, c1) of a size×size window centered at (row, col), shifted to
    stay in-bounds (shrunk only if size exceeds the image dimension)."""
    size_h, size_w = min(size, H), min(size, W)
    r0 = max(0, min(row - size_h // 2, H - size_h))
    c0 = max(0, min(col - size_w // 2, W - size_w))
    return r0, r0 + size_h, c0, c0 + size_w


def _crop_window_rect(row: int, col: int, w: int, h: int, H: int, W: int):
    """Same idea as _crop_window but with independent width/height, for a plain rectangle mark
    (used by the Generate Training Data tab's noise-patch picker, which has no reason to be
    square)."""
    h, w = min(h, H), min(w, W)
    r0 = max(0, min(row - h // 2, H - h))
    c0 = max(0, min(col - w // 2, W - w))
    return r0, r0 + h, c0, c0 + w


def _read_tiff_with_retry(path: str, attempts: int = 8, base_delay: float = 0.25) -> np.ndarray:
    """tifffile.imread with retry-on-PermissionError. On Windows a just-uploaded large file can
    stay briefly locked (antivirus scanning it, or the upload's own write handle not released
    yet) — retrying with backoff rides that out instead of failing the very first attempt."""
    last_exc = None
    for i in range(attempts):
        try:
            return tifffile.imread(path)
        except PermissionError as exc:
            last_exc = exc
            time.sleep(base_delay * (i + 1))
    raise last_exc


def _normalize_slice(slice2d: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Scale a 2D slice to uint8 [0,255] using fixed vmin/vmax (stack-wide, not per-slice) so
    contrast stays consistent while scrubbing through Z."""
    rng = (vmax - vmin) or 1.0
    norm = np.clip((slice2d.astype(np.float32) - vmin) / rng, 0.0, 1.0)
    return (norm * 255).astype(np.uint8)


_PENDING_BOX_COLOR = (255, 40, 40)     # red — current unconfirmed click
_CONFIRMED_BOX_COLOR = (255, 230, 0)   # yellow — already-saved OFF-axis emitter crops
_ONAXIS_BOX_COLOR = (60, 220, 90)      # green — the on-axis (central) emitter crop, distinct from off-axis
_BOX_THICKNESS = 2


def _td_progress_html(done, total, text):
    pct = 100.0 * done / total if total else 0.0
    return (f'<div style="margin:6px 0"><div style="height:14px;border-radius:7px;background:#e5e7eb;overflow:hidden">'
            f'<div style="height:100%;width:{pct:.1f}%;background:#2563eb;transition:width .3s"></div></div>'
            f'<div style="font-size:0.9rem;margin-top:4px">{text}</div></div>')


def _td_slider_range(lo_val, hi_val, default_max, step):
    """Slider bounds that always contain the current values."""
    top = max(float(default_max), float(hi_val or 0) * 1.5, float(lo_val or 0) * 1.5)
    return dict(minimum=min(0.0, float(lo_val or 0)), maximum=top, step=step)


def _td_gray(img, hi):
    return (np.clip(np.asarray(img, np.float32) / hi, 0, 1) * 255).astype(np.uint8)


def _td_rgb2x(gray):
    return np.repeat(np.repeat(np.stack([gray] * 3, axis=-1), 2, axis=0), 2, axis=1)


def _td_samples_strip(sims, hi):
    """Simulated frames side by side on the fixed 0..hi scale of the user's crop."""
    h = max(sm.shape[0] for sm in sims)
    parts = []
    for sm in sims:
        col = np.full((h, sm.shape[1]), 255, np.uint8)
        col[:sm.shape[0]] = _td_gray(sm, hi)
        parts += [col, np.full((h, 4), 255, np.uint8)]
    return _td_rgb2x(np.concatenate(parts[:-1], axis=1))


def _draw_box(rgb: np.ndarray, bbox, color, thickness: int = _BOX_THICKNESS) -> None:
    """Draw a hollow rectangle border in-place on an RGB uint8 image — outline only, interior
    left untouched, so it reads as a transparent square mark rather than a filled overlay."""
    r0, r1, c0, c1 = bbox
    H, W = rgb.shape[:2]
    r0, c0 = max(r0, 0), max(c0, 0)
    r1, c1 = min(r1, H), min(c1, W)
    color_arr = np.array(color, dtype=np.uint8)
    rgb[r0:min(r0 + thickness, r1), c0:c1] = color_arr
    rgb[max(r1 - thickness, r0):r1, c0:c1] = color_arr
    rgb[r0:r1, c0:min(c0 + thickness, c1)] = color_arr
    rgb[r0:r1, max(c1 - thickness, c0):c1] = color_arr


def _draw_cross(rgb: np.ndarray, row, col, color, arm: int, thickness: int) -> None:
    """Crosshair centred on (row, col) with an open centre so the point itself stays visible."""
    H, W = rgb.shape[:2]
    r, c, h, gap = int(round(row)), int(round(col)), thickness // 2, max(2, arm // 3)
    color_arr = np.array(color, dtype=np.uint8)
    for a, b in ((r - arm, r - gap), (r + gap + 1, r + arm + 1)):
        rgb[max(a, 0):max(min(b, H), 0), max(c - h, 0):max(min(c - h + thickness, W), 0)] = color_arr
    for a, b in ((c - arm, c - gap), (c + gap + 1, c + arm + 1)):
        rgb[max(r - h, 0):max(min(r - h + thickness, H), 0), max(a, 0):max(min(b, W), 0)] = color_arr


def _parse_onaxis(central_json):
    """[row, col] from the Configure tab's central-bead field, or None if it can't be read."""
    try:
        row, col = json.loads(str(central_json))
        return float(row), float(col)
    except Exception:
        return None


def _render_raw_frame(stack_state: dict, z, emitters: list, pending: dict | None = None) -> np.ndarray:
    """Grayscale Z-slice rendered as RGB with hollow-square markers: green for the on-axis
    (central) emitter's saved crop, yellow for every other confirmed OFF-axis emitter crop
    (accumulates as more are picked), red for the current unconfirmed pending crop (if any) —
    same crop-sized square used as the click "crosshair"."""
    z = max(0, min(int(z), stack_state["Z"] - 1))
    gray = _normalize_slice(stack_state["array"][z], stack_state["vmin"], stack_state["vmax"])
    rgb = np.stack([gray, gray, gray], axis=-1).copy()
    for e in emitters:
        color = _ONAXIS_BOX_COLOR if e.get("is_onaxis") else _CONFIRMED_BOX_COLOR
        _draw_box(rgb, e["bbox"], color)
    if pending is not None:
        _draw_box(rgb, pending["bbox"], _PENDING_BOX_COLOR)
    return rgb


_STRIP_SEPARATOR_COLOR = (90, 90, 90)
_STRIP_SEPARATOR_WIDTH = 2


def _multi_slice_strip(crop: np.ndarray, vmin: float, vmax: float, max_slices: int = 7) -> np.ndarray:
    """Render up to max_slices evenly-spaced Z-slices of a crop side by side (thin gray
    separator between each), so the emitter's shape across depth is visible in the preview
    before confirming — not just whichever single slice the main Z-slider happens to be on."""
    Z = crop.shape[0]
    n = min(max_slices, Z)
    idxs = np.linspace(0, Z - 1, n).round().astype(int)
    panels = []
    for i, zi in enumerate(idxs):
        gray = _normalize_slice(crop[zi], vmin, vmax)
        panels.append(np.stack([gray, gray, gray], axis=-1))
        if i < n - 1:
            H = panels[-1].shape[0]
            sep = np.empty((H, _STRIP_SEPARATOR_WIDTH, 3), dtype=np.uint8)
            sep[:] = _STRIP_SEPARATOR_COLOR
            panels.append(sep)
    return np.concatenate(panels, axis=1)


# ── Per-emitter results viewer (reads phase_retrieval()'s existing saved outputs — no
# training-loop changes needed, this is purely reading files it already writes) ──────────────

_RESULT_STACK_RE = re.compile(r"^exp_stack_(\d+)_(.+)\.tif$")


def _discover_run_beads(results_dir: Path, expected_names: set | None = None) -> list:
    """List every bead with a completed exp+sim stack pair in results_dir, sorted by its
    training-time index (cnt=0 is always the on-axis bead, matching phase_retrieval()'s own
    stacks-list order). phase_retrieval() never clears results_dir between runs — it accumulates
    output from every run ever made — so without expected_names this would list stale beads
    from unrelated past runs (old data, old crops) right alongside the current run's. Pass the
    current run's actual bead names (see _expected_bead_names) to filter those out."""
    if not results_dir.is_dir():
        return []
    beads = []
    for exp_path in results_dir.glob("exp_stack_*.tif"):
        m = _RESULT_STACK_RE.match(exp_path.name)
        if not m:
            continue
        cnt, name = int(m.group(1)), m.group(2)
        if expected_names is not None and name not in expected_names:
            continue
        sim_path = results_dir / f"sim_stack_{cnt}_{name}.tif"
        if sim_path.is_file():
            beads.append({"cnt": cnt, "name": name, "exp_path": str(exp_path), "sim_path": str(sim_path)})
    beads.sort(key=lambda b: b["cnt"])
    return beads


def _expected_bead_names(cfg: Config) -> set:
    """Bead names phase_retrieval() actually produces for this run's config — the exact same
    os.path.splitext(basename)[0] transform it applies when building each bead's 'name'."""
    names = {"onaxis"}  # phase_retrieval() saves the on-axis bead under this name
    names.update(Path(f).stem for f in cfg.user.offaxis_zstack_files)
    return names


def _render_bead_comparison(exp_path: str, sim_path: str, max_slices: int = 7) -> np.ndarray:
    """Two-row grid — calculated (top) vs experimental (bottom), matching the live debug
    panel's row order (_build_live_figure) — of up to max_slices evenly-spaced Z-slices from
    this bead's saved result stacks. Those stacks are already per-slice-max-normalized uint16
    (by phase_retrieval()'s own _to_u16), so this only needs a 16-to-8-bit rescale for display,
    not the vmin/vmax handling raw crops need."""
    exp = tifffile.imread(exp_path)
    sim = tifffile.imread(sim_path)
    Z = min(exp.shape[0], sim.shape[0])
    n = min(max_slices, Z)
    idxs = np.linspace(0, Z - 1, n).round().astype(int)

    def _row(stack: np.ndarray) -> np.ndarray:
        panels = []
        for i, zi in enumerate(idxs):
            gray = (stack[zi].astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
            panels.append(np.stack([gray, gray, gray], axis=-1))
            if i < n - 1:
                H = panels[-1].shape[0]
                sep = np.empty((H, _STRIP_SEPARATOR_WIDTH, 3), dtype=np.uint8)
                sep[:] = _STRIP_SEPARATOR_COLOR
                panels.append(sep)
        return np.concatenate(panels, axis=1)

    exp_row, sim_row = _row(exp), _row(sim)
    row_sep = np.empty((_STRIP_SEPARATOR_WIDTH, exp_row.shape[1], 3), dtype=np.uint8)
    row_sep[:] = _STRIP_SEPARATOR_COLOR
    return np.concatenate([sim_row, row_sep, exp_row], axis=0)


# ── Config ↔ field helpers ────────────────────────────────────────────────────

def _opt_float(v):
    s = str(v).strip() if v is not None else ""
    return None if s == "" else float(s)

def _opt_int(v):
    s = str(v).strip() if v is not None else ""
    return None if s == "" else int(float(s))

def _opt_str(v):
    s = str(v).strip() if v is not None else ""
    return None if s == "" else s


def config_to_fields(cfg: Config) -> list:
    """Flatten a Config into the ordered list of Gradio field values (91 items)."""
    u, a, t, tr, ir = cfg.user, cfg.advanced, cfg.training, cfg.training_run, cfg.inference_run
    sig_lo, sig_hi = (float(x) for x in t.signal_range.split(','))
    bg_lo, bg_hi = (float(x) for x in t.background_range.split(','))
    dens_lo, dens_hi = (float(x) for x in t.density_range.split(','))
    z_source = t.zrange_um if t.zrange_um.strip() else u.zrange
    z_lo, z_hi = (float(x) for x in z_source.split(','))
    noff_lo, noff_hi = (float(x) for x in t.noise_offset_range.split(','))
    nfp_training = float(t.nfp_training_um) if t.nfp_training_um.strip() else (z_lo + z_hi) / 2.0
    return [
        # ── Microscope preset fields, part 1 (7 of 8 — bitdepth is with AdvancedConfig below) ──
        u.M, u.NA, u.n_immersion, u.lamda, u.n_sample,
        u.f_4f, u.ps_camera, u.ps_BFP,
        # ── UserConfig geometry / data (8) ─────────────────────────────────
        u.nfp_range_um, u.zrange,
        u.project_dir,
        u.zstack_file,
        json.dumps(u.central_bead_coordinates_pixel),
        "\n".join(u.offaxis_zstack_files),
        json.dumps(u.offaxis_coords_pixel),
        u.external_mask or "",
        # ── AdvancedConfig (30) ──────────────────────────────────────────────
        a.epochs, a.learning_rate, a.loss_label, a.r_bead,
        json.dumps(list(a.adam_betas)),
        a.lr_phase_mult, a.lr_sigma_mult, a.lr_d_mult,
        a.fine_defocus_range_um, a.fine_defocus_step_um, a.max_shift_px,
        a.g_sigma, a.g_size, a.circ_scale,
        a.d_min_um, a.d_max_um,
        "" if a.d_init_um is None else str(a.d_init_um),
        a.bitdepth,
        "" if a.baseline is None else str(a.baseline),
        "" if a.read_std is None else str(a.read_std),
        "" if a.bg is None else str(a.bg),
        a.non_uniform_noise_flag,
        a.mask_fit_save_dir or "",
        a.debug_bfp,
        a.debug_every_num_epoch,
        "" if a.debug_max_emitters is None else str(a.debug_max_emitters),
        # ── NFP center offset (learned) — appended, keeps every index above stable ───
        a.lr_nfp_mult,
        "" if a.nfp_offset_init_um is None else str(a.nfp_offset_init_um),
        a.nfp_offset_min_um,
        a.nfp_offset_max_um,
        a.mask_warmup_epochs,
        # ── Training-data generation (Generate Training Data tab) — appended, keeps every index above stable ──
        sig_lo, sig_hi,
        bg_lo, bg_hi,
        dens_lo, dens_hi,
        z_lo, z_hi,
        t.canvas_size_px,
        t.num_z_voxel, t.us_factor,
        t.blob_r, t.blob_sigma, t.blob_maxv,
        noff_lo, noff_hi,
        # ── Train Model — appended, keeps every index above stable ──────────────
        tr.training_data_dir, tr.checkpoint_dir, tr.device,
        tr.resume_checkpoint or "",
        tr.num_epochs,
        tr.batch_size, tr.learning_rate, tr.early_stopping_patience,
        tr.train_val_split, tr.shuffle_train_val_split, tr.num_workers,
        tr.numpy_seed, tr.torch_seed, tr.sample_viz_every_epochs, tr.viz_threshold,
        # ── Generate Training Data — experimental-data sampling — appended, keeps every index above stable ──
        t.experimental_data_file, t.snr_subsample_frames,
        # ── Generate Training Data — training NFP (z of best focus) — appended, keeps every index above stable ──
        nfp_training,
        # ── Inference — appended, keeps every index above stable ────────────────
        ir.training_data_dir, ir.checkpoint_path, ir.experimental_data_file, ir.output_dir,
        ir.device, ir.threshold, ir.center_fraction, ir.save_chunk_frames,
        ir.preview_frame_index, ir.live_viz_every_frames,
    ]


def fields_to_config(
    # Microscope preset fields, part 1 (7 of 8)
    M, NA, n_immersion, lamda, n_sample,
    f_4f, ps_camera, ps_BFP,
    # UserConfig geometry / data (8)
    nfp_range_um,
    project_dir,
    zstack_file,
    central_bead_json, offaxis_files_text, offaxis_coords_json,
    external_mask,
    # AdvancedConfig (30)
    epochs, learning_rate, loss_label, r_bead,
    adam_betas_json,
    lr_phase_mult, lr_sigma_mult, lr_d_mult,
    fine_defocus_range_um, fine_defocus_step_um, max_shift_px,
    g_sigma, g_size, circ_scale,
    d_min_um, d_max_um, d_init_um,
    bitdepth,
    baseline, read_std, bg,
    non_uniform_noise_flag,
    mask_fit_save_dir,
    debug_bfp, debug_every_num_epoch, debug_max_emitters,
    lr_nfp_mult, nfp_offset_init_um, nfp_offset_min_um, nfp_offset_max_um,
    mask_warmup_epochs,
    # Training-data generation (16)
    td_sig_min, td_sig_max,
    td_bg_min, td_bg_max,
    td_density_min, td_density_max,
    td_zmin, td_zmax,
    td_canvas_size,
    td_num_z_voxel, td_us_factor,
    td_blob_r, td_blob_sigma, td_blob_maxv,
    td_noise_off_min, td_noise_off_max,
    # Train Model (15)
    train_data_dir, train_ckpt_dir, train_device, train_resume_ckpt, train_num_epochs,
    train_batch_size, train_lr, train_early_stopping, train_val_split, train_shuffle_split,
    train_num_workers, train_numpy_seed, train_torch_seed, train_sample_viz_every, train_viz_threshold,
    # Generate Training Data — experimental-data sampling (2)
    td_exp_data_file, td_snr_subsample_frames,
    # Generate Training Data — training NFP (1)
    td_nfp_training,
    # Inference (10)
    infer_training_data_dir, infer_checkpoint_path, infer_exp_data_file, infer_output_dir,
    infer_device, infer_threshold, infer_center_fraction, infer_save_chunk_frames,
    infer_preview_frame_index, infer_live_viz_every_frames,
) -> Config:
    """Parse ordered Gradio field values back into a Config object."""
    offaxis_files = [
        ln.strip()
        for ln in str(offaxis_files_text).strip().split("\n")
        if ln.strip()
    ]
    return Config(
        user=UserConfig(
            M=float(M), NA=float(NA), n_immersion=float(n_immersion),
            lamda=float(lamda), n_sample=float(n_sample),
            f_4f=float(f_4f), ps_camera=float(ps_camera), ps_BFP=float(ps_BFP),
            nfp_range_um=float(nfp_range_um), zrange=f"{float(td_zmin)}, {float(td_zmax)}",
            project_dir=str(project_dir).strip(),
            zstack_file=str(zstack_file).strip(),
            central_bead_coordinates_pixel=json.loads(str(central_bead_json)),
            offaxis_zstack_files=offaxis_files,
            offaxis_coords_pixel=json.loads(str(offaxis_coords_json)),
            external_mask=_opt_str(external_mask),
        ),
        advanced=AdvancedConfig(
            epochs=int(float(epochs)),
            learning_rate=float(learning_rate),
            loss_label=int(float(loss_label)),
            r_bead=float(r_bead),
            adam_betas=tuple(json.loads(str(adam_betas_json))),
            lr_phase_mult=float(lr_phase_mult),
            lr_sigma_mult=float(lr_sigma_mult),
            lr_d_mult=float(lr_d_mult),
            fine_defocus_range_um=float(fine_defocus_range_um),
            fine_defocus_step_um=float(fine_defocus_step_um),
            max_shift_px=int(float(max_shift_px)),
            g_sigma=float(g_sigma),
            g_size=int(float(g_size)),
            circ_scale=float(circ_scale),
            d_min_um=float(d_min_um),
            d_max_um=float(d_max_um),
            d_init_um=_opt_float(d_init_um),
            bitdepth=int(float(bitdepth)),
            baseline=_opt_float(baseline),
            read_std=_opt_float(read_std),
            bg=_opt_float(bg),
            non_uniform_noise_flag=bool(non_uniform_noise_flag),
            mask_fit_save_dir=_opt_str(mask_fit_save_dir),
            debug_bfp=bool(debug_bfp),
            debug_every_num_epoch=int(float(debug_every_num_epoch)),
            debug_max_emitters=_opt_int(debug_max_emitters),
            lr_nfp_mult=float(lr_nfp_mult),
            nfp_offset_init_um=_opt_float(nfp_offset_init_um),
            nfp_offset_min_um=float(nfp_offset_min_um),
            nfp_offset_max_um=float(nfp_offset_max_um),
            mask_warmup_epochs=int(float(mask_warmup_epochs)),
        ),
        training=TrainingDataConfig(
            signal_range=f"{float(td_sig_min)}, {float(td_sig_max)}",
            background_range=f"{float(td_bg_min)}, {float(td_bg_max)}",
            density_range=f"{int(float(td_density_min))}, {int(float(td_density_max))}",
            zrange_um=f"{float(td_zmin)}, {float(td_zmax)}",
            canvas_size_px=int(float(td_canvas_size)),
            num_z_voxel=int(float(td_num_z_voxel)),
            us_factor=int(float(td_us_factor)),
            blob_r=int(float(td_blob_r)),
            blob_sigma=float(td_blob_sigma),
            blob_maxv=int(float(td_blob_maxv)),
            noise_offset_range=f"{float(td_noise_off_min)}, {float(td_noise_off_max)}",
            experimental_data_file=str(td_exp_data_file).strip(),
            snr_subsample_frames=int(float(td_snr_subsample_frames)),
            nfp_training_um=str(float(td_nfp_training)),
        ),
        training_run=TrainingRunConfig(
            training_data_dir=str(train_data_dir).strip(),
            checkpoint_dir=str(train_ckpt_dir).strip(),
            device=str(train_device),
            resume_checkpoint=_opt_str(train_resume_ckpt),
            num_epochs=int(float(train_num_epochs)),
            batch_size=int(float(train_batch_size)),
            learning_rate=float(train_lr),
            early_stopping_patience=int(float(train_early_stopping)),
            train_val_split=float(train_val_split),
            shuffle_train_val_split=bool(train_shuffle_split),
            num_workers=int(float(train_num_workers)),
            numpy_seed=int(float(train_numpy_seed)),
            torch_seed=int(float(train_torch_seed)),
            sample_viz_every_epochs=int(float(train_sample_viz_every)),
            viz_threshold=float(train_viz_threshold),
        ),
        inference_run=InferenceRunConfig(
            training_data_dir=str(infer_training_data_dir).strip(),
            checkpoint_path=str(infer_checkpoint_path).strip(),
            experimental_data_file=str(infer_exp_data_file).strip(),
            output_dir=str(infer_output_dir).strip(),
            device=str(infer_device),
            threshold=float(infer_threshold),
            center_fraction=float(infer_center_fraction),
            save_chunk_frames=int(float(infer_save_chunk_frames)),
            preview_frame_index=int(float(infer_preview_frame_index)),
            live_viz_every_frames=int(float(infer_live_viz_every_frames)),
        ),
    )


# (results key, box label, decimals shown)
PR_PARAMS = [("d_um", "d: mask distance from BFP (µm)", 1), ("g_sigma", "g_sigma (PSF blur)", 3),
             ("nfp_offset_um", "NFP offset (µm)", 3), ("nfp_range_um", "NFP range (µm)", 2)]


INFER_NET_PARAMS = [("zmin", "Z min (µm)", 3), ("zmax", "Z max (µm)", 3), ("tile_px", "Tile size (px)", 0),
                    ("blob_r", "Blob radius (voxels)", 0), ("blob_sigma", "Blob sigma", 3)]
IMPORTED_NETS_DIR = PROJECT_DIR / "imported_nets"


def _import_net(tmp_path: str) -> str:
    IMPORTED_NETS_DIR.mkdir(exist_ok=True)
    dest = IMPORTED_NETS_DIR / Path(tmp_path).name
    shutil.copyfile(tmp_path, dest)
    return str(dest)


def _infer_net_outputs(net_path, overrides, cfg):
    """(net state, status, settings source, net path text, *box values): the network to use and its settings --
    current Generate Training Data settings, replaced by any saved in the network file, then
    by the user's overrides."""
    if not net_path or not os.path.isfile(net_path):
        return (None, "No trained network found yet: train one in the Train Model step, or pick a "
                      "network file below.", "", "") + (None,) * len(INFER_NET_PARAMS)
    try:
        info = app_utils.read_net_file(net_path)
    except Exception as exc:
        return (None, f"[ERROR] Could not read {Path(net_path).name}: {exc}", "", net_path) + (None,) * len(INFER_NET_PARAMS)
    t = cfg.training
    zmin, zmax = (float(x) for x in (t.zrange_um if t.zrange_um.strip() else cfg.user.zrange).split(','))
    loaded = dict(zmin=zmin, zmax=zmax, tile_px=int(t.canvas_size_px), blob_r=int(t.blob_r),
                  blob_sigma=float(t.blob_sigma))
    saved = info['settings']
    if saved:
        loaded.update({k: saved[k] for k in loaded if k in saved})
        source = "Settings saved with this network."
    else:
        source = ("This network file has no saved settings, so they are taken from the current "
                  "Generate Training Data settings: check they match the ones it was trained with.")
    loaded = {k: round(v, dec) if dec else int(v) for (k, _, dec), v in zip(INFER_NET_PARAMS, loaded.values())}
    used = dict(loaded, **(overrides or {}))
    status = f"Network: {Path(net_path).name} ({info['D']} z slices, up-sampling {info['us_factor']})."
    if overrides:
        names = {k: label.split(" (")[0] for k, label, _ in INFER_NET_PARAMS}
        status += " Overridden by you: " + ", ".join(f"{names[k]} {loaded[k]} → {v}" for k, v in overrides.items()) + "."
    state = dict(used, path=net_path, D=info['D'], us_factor=info['us_factor'], loaded=loaded)
    return (state, status, source, net_path) + tuple(used[k] for k, _, _ in INFER_NET_PARAMS)


def _pr_results_mtime():
    f = Path(RESULTS_DIR) / "results.json"
    return f.stat().st_mtime if f.exists() else None


def _load_pr_results_and_status():
    """Loads Phase Retrieval's saved results (RESULTS_DIR/results.json + phase_mask.npy) if present."""
    # results.json/phase_mask.npy are written non-atomically (plain json.dump/np.save, no
    # temp-file+rename) -- a load landing mid-write could hit a truncated/locked file.
    try:
        results = app_utils.load_phase_retrieval_results(str(RESULTS_DIR))
    except Exception as exc:
        return None, f"[ERROR] Could not load Phase Retrieval results: {exc}"
    if results is None:
        return None, "No Phase Retrieval results found yet — run Phase Retrieval first (Configure + Run tabs)."
    return results, "Loaded the latest Phase Retrieval results."


def _td_pr_outputs(mask_path, overrides):
    """(results, status, *box values): latest PR results with the optional mask file and user overrides applied."""
    results, status = _apply_mask_override(*_load_pr_results_and_status(), mask_path)
    if results is None:
        return (None, status) + (None,) * len(PR_PARAMS)
    fitted = {k: round(results[k], dec) for k, _, dec in PR_PARAMS}
    if overrides:
        results = dict(results, **overrides)
        names = {k: label.split(" (")[0].split(":")[0] for k, label, _ in PR_PARAMS}
        status += " Overridden by you: " + ", ".join(
            f"{names[k]} {fitted[k]} → {v}" for k, v in overrides.items()) + "."
    return (results, status) + tuple(round(results[k], dec) for k, _, dec in PR_PARAMS)


def _apply_mask_override(results, status, mask_path):
    """Swaps in a phase mask loaded from file; the other fitted parameters stay."""
    if results is None or not mask_path:
        return results, status
    try:
        mask = _load_external_mask(mask_path, results["phase_mask"].shape)
    except Exception as exc:
        return results, f"{status} [ERROR] Mask file not used: {exc}"
    return dict(results, phase_mask=mask), f"{status} Phase mask from file: {Path(mask_path).name}."


# ── UI ────────────────────────────────────────────────────────────────────────

def build_demo() -> gr.Blocks:
    defaults = config_to_fields(_default_config())
    if Path(DEFAULT_SAVE_PATH).exists():
        try:
            defaults = config_to_fields(Config.load(DEFAULT_SAVE_PATH))
        except Exception:
            pass
    # Auto-load whatever Phase Retrieval results already exist on disk (RESULTS_DIR), so the
    # Generate Training Data tab starts pre-loaded with the latest finished calibration instead
    # of requiring a manual "Load Phase Retrieval Results" click every time the app is opened.
    initial_pr_mtime = _pr_results_mtime()
    initial_pr_results, initial_pr_status, *initial_pr_values = _td_pr_outputs("", None)

    stage_ids = ["configure", "run", "training_data", "train", "inference"]
    stage_nav = []  # (button, index of the tab it opens)

    def _stage_nav(i):
        with gr.Row():
            if i > 0:
                stage_nav.append((gr.Button("◀ Previous stage", scale=0, min_width=180), i - 1))
            gr.Column(scale=1, min_width=0)
            if i < len(stage_ids) - 1:
                stage_nav.append((gr.Button("Next stage ▶", variant="primary", scale=0, min_width=180), i + 1))

    with gr.Blocks(title="DeepSTORM3D — FOV-dependance") as demo:
        gr.HTML(f"<style>{CRITICAL_CSS}</style>")
        gr.Markdown("# DeepSTORM3D — FOV-dependance PSF Characterization")

        with gr.Tabs() as main_tabs:
            with gr.Tab("Configure", id="configure"):
                with gr.Column(visible=True) as calib_modal:
                    with gr.Column(elem_id="calib-mode-modal"):
                        with gr.Column(elem_classes=["calib-modal-card"]):
                            gr.Markdown(
                                "### Do you already have calibration data to load from a folder?\n"
                                "**Yes:** load a folder that already holds the calibration data.  \n"
                                "**No:** run calibration setup and crop the emitters yourself from a raw bead .tif z-stack."
                            )
                            with gr.Row():
                                modal_yes_btn = gr.Button("Yes, load a calibration folder")
                                modal_no_btn = gr.Button("No, calibration setup", variant="primary")

                # ── Calibration data ─────────────────────────────────────────────────
                with gr.Group():
                    gr.Markdown("## Calibration data", elem_classes=["calib-title"])
                    with gr.Tabs(selected="calib_setup", elem_id="calib-tabs") as calib_tabs:
                        with gr.Tab("Calibration setup", id="calib_setup"):
                            gr.Markdown(
                                "**Calibration setup** — browse a raw .tif, click an emitter to crop "
                                "it, Confirm or Clear. First pick is on-axis. Set min/max below to "
                                "trim the Z-range used for every emitter's crop.",
                                elem_classes=["calib-instructions", "calib-instructions-long"],
                            )
                            raw_stack_state = gr.State(None)
                            pending_crop_state = gr.State(None)
                            emitters_state = gr.State([])
                            with gr.Row(equal_height=True):
                                raw_file_upload = gr.File(
                                    label="Browse for raw calibration .tif", file_count="single",
                                    height=90, elem_id="calib_raw_upload",
                                )
                                crop_size_input = gr.Number(
                                    label="Crop size (px)", value=121, precision=0, elem_id="calib_crop_size",
                                )
                            z_slider = gr.Slider(label="Z-slice (browse)", minimum=0, maximum=1, step=1, value=0)
                            with gr.Row(equal_height=True):
                                set_min_btn = gr.Button("Set min z-slice")
                                z_min_display = gr.Number(label="Min z-slice", value=0, precision=0, interactive=False)
                                set_max_btn = gr.Button("Set max z-slice")
                                z_max_display = gr.Number(label="Max z-slice", value=1, precision=0, interactive=False)
                            z_range_display = gr.Markdown("")
                            setup_instruction = gr.Markdown(
                                "Browse a raw .tif file to begin.", elem_id="calib_setup_instruction",
                            )
                            raw_image = gr.Image(
                                label="Raw calibration data — click an emitter", interactive=False,
                                elem_id="calib_raw_image",
                            )
                            cropped_image = gr.Image(
                                label="Cropped preview (Z-slices left→right) — Confirm or Clear",
                                interactive=False,
                            )
                            with gr.Row(equal_height=True):
                                confirm_btn = gr.Button("Confirm", elem_classes=["confirm-btn"])
                                clear_btn = gr.Button("Clear / Retry", elem_classes=["clear-btn"])
                                restart_btn = gr.Button("Restart All", elem_classes=["restart-btn"])
                            setup_status = gr.Textbox(
                                show_label=False, interactive=False,
                                placeholder="Emitter setup status appears here",
                            )

                        with gr.Tab("Calibration folder", id="calib_folder"):
                            gr.Markdown(
                                "**Calibration folder** — browse to auto-fill the files below, "
                                "pick the on-axis file, then add coordinates.",
                                elem_classes=["calib-instructions"],
                            )
                            with gr.Row(equal_height=True):
                                folder_upload = gr.File(
                                    label="Browse for calibration data folder (.tif / .tiff only)",
                                    file_count="directory",
                                )
                                with gr.Column():
                                    onaxis_picker = gr.Dropdown(
                                        label="Which file is the on-axis (central) bead?", choices=[],
                                        elem_id="onaxis_picker",
                                    )
                                    move_onaxis_btn = gr.Button("Set as on-axis bead")
                            scan_status = gr.Textbox(
                                show_label=False, interactive=False,
                                placeholder="Folder scan status appears here",
                            )

                with gr.Accordion("Calibration files (auto-filled)", open=False):
                    u_calib_root_dir = gr.Textbox(label="Calibration root dir", value=defaults[10])
                    u_zstack      = gr.Textbox(label="Central bead file (filename only)", value=defaults[11])
                    u_central     = gr.Textbox(label="Central bead coords [row, col] (JSON)", value=defaults[12])
                    u_offax_files = gr.Textbox(
                        label="Off-axis files (one per line)", value=defaults[13], lines=5,
                    )
                    u_offax_coord = gr.Textbox(
                        label="Off-axis coords [[row, col], ...] (JSON)", value=defaults[14], lines=3,
                    )

                # ── Critical config ──────────────────────────────────────────────────
                with gr.Group(elem_classes=["critical-config"]):
                    gr.Markdown("## ⚠️ Critical — configure before running")
                    gr.Markdown("These vary per experiment — double-check before every run.")
                    with gr.Row(equal_height=True):
                        u_nfp_range = gr.Number(label="NFP z-range (µm)", value=defaults[8])
                        u_lamda    = gr.Number(label="λ emission (µm)",   value=defaults[3])
                    with gr.Row(equal_height=True):
                        a_d_min    = gr.Number(label="d_min (µm)", value=defaults[30])
                        a_d_max    = gr.Number(label="d_max (µm)", value=defaults[31])

                # ── Microscope setup (named presets) ────────────────────────────────
                with gr.Group():
                    gr.Markdown("### Microscope Setup")
                    gr.Markdown("Fixed for a given physical setup — save/load as a named preset.")
                    microscopes = _load_microscopes()
                    with gr.Row(equal_height=True):
                        m_dropdown = gr.Dropdown(
                            label="Microscope preset",
                            choices=list(microscopes.keys()),
                            value="Default" if "Default" in microscopes else None,
                        )
                    with gr.Row(equal_height=True):
                        m_M        = gr.Number(label="Magnification (M)",      value=defaults[0])
                        m_NA       = gr.Number(label="NA",                      value=defaults[1])
                        m_n_imm    = gr.Number(label="n_immersion",             value=defaults[2])
                        m_n_sample = gr.Number(label="n_sample",                value=defaults[4])
                    with gr.Row(equal_height=True):
                        m_f4f      = gr.Number(label="f_4f (µm)",               value=defaults[5])
                        m_ps_cam   = gr.Number(label="Camera pixel size (µm)",  value=defaults[6])
                        m_ps_BFP   = gr.Number(label="BFP pixel size (µm)",     value=defaults[7])
                        m_bitdepth = gr.Number(label="Bit depth",               value=defaults[33], precision=0)
                    with gr.Row(equal_height=True):
                        m_name     = gr.Textbox(label="Save current values as new microscope named:")
                        m_save_btn = gr.Button("Save as Microscope")
                    m_status = gr.Textbox(show_label=False, interactive=False, placeholder="Microscope save status appears here")

                # ── Starting-guess mask ──────────────────────────────────────────────
                with gr.Group():
                    gr.Markdown("### Starting-guess mask for phase retrieval (optional)")
                    u_ext_mask = gr.State(defaults[15])
                    ext_mask_file = gr.File(
                        label="Browse for a .npy / .mat mask",
                        file_types=[".npy", ".mat"], type="filepath", height=110,
                        value=_servable_path(defaults[15]),
                    )

                # ── Advanced Config ──────────────────────────────────────────────────
                with gr.Accordion("Advanced Config", open=False):
                    gr.Markdown("**Phase retrieval optimisation**")
                    with gr.Row(equal_height=True):
                        a_epochs   = gr.Number(label="Epochs",               value=defaults[16], precision=0)
                        a_lr       = gr.Number(label="Learning rate",         value=defaults[17])
                        a_loss     = gr.Number(label="Loss (1=Gauss, 2=L2)", value=defaults[18], precision=0)
                        a_r_bead   = gr.Number(label="Bead radius (µm)",      value=defaults[19])
                        a_mask_warmup = gr.Number(label="Mask warmup epochs (on-axis only, d/NFP frozen)", value=defaults[46], precision=0)
                    with gr.Row(equal_height=True):
                        a_betas    = gr.Textbox(label="Adam betas [β1, β2] (JSON)", value=defaults[20])
                        a_lr_phase = gr.Number(label="lr_phase_mult",         value=defaults[21])
                        a_lr_sigma = gr.Number(label="lr_sigma_mult",         value=defaults[22])
                        a_lr_d     = gr.Number(label="lr_d_mult",             value=defaults[23])
                        a_lr_nfp   = gr.Number(label="lr_nfp_mult",           value=defaults[42])

                    gr.Markdown("**Per-bead fine alignment**")
                    with gr.Row(equal_height=True):
                        a_fd_range = gr.Number(label="Defocus range (µm)",   value=defaults[24])
                        a_fd_step  = gr.Number(label="Defocus step (µm)",     value=defaults[25])
                        a_max_sh   = gr.Number(label="Max shift (px)",         value=defaults[26], precision=0)

                    gr.Markdown("**Forward model**")
                    with gr.Row(equal_height=True):
                        a_g_sigma  = gr.Number(label="g_sigma (µm)",          value=defaults[27])
                        a_g_size   = gr.Number(label="g_size (px)",            value=defaults[28], precision=0)
                        a_circ     = gr.Number(label="circ_scale",             value=defaults[29])
                    a_d_init   = gr.Textbox(label="d_init (µm, empty=midpoint of [d_min, d_max] above)", value=defaults[32])
                    gr.Markdown("*Only the NFP window's CENTER OFFSET is learned (the range length above "
                                "is fixed). These bounds/init are sanity limits, not critical:*")
                    with gr.Row(equal_height=True):
                        a_nfp_offset_init = gr.Textbox(label="nfp_offset init (µm, empty=midpoint of bounds)", value=defaults[43])
                        a_nfp_offset_min  = gr.Number(label="nfp_offset min (µm)", value=defaults[44])
                        a_nfp_offset_max  = gr.Number(label="nfp_offset max (µm)", value=defaults[45])

                    gr.Markdown("**Camera / noise**")
                    with gr.Row(equal_height=True):
                        a_baseline = gr.Textbox(label="Baseline (empty=None)", value=defaults[34])
                        a_read_std = gr.Textbox(label="Read std (empty=None)", value=defaults[35])
                        a_bg       = gr.Textbox(label="BG (empty=None)",       value=defaults[36])
                    a_noisy        = gr.Checkbox(label="Non-uniform noise",    value=defaults[37])

                with gr.Accordion("Debug", open=False):
                    a_save_dir = gr.Textbox(label="mask_fit_save_dir (empty=auto)",  value=defaults[38])
                    with gr.Row(equal_height=True):
                        a_dbg_ev   = gr.Number(label="Debug every N epochs",            value=defaults[40], precision=0)
                        a_dbg_max  = gr.Textbox(label="debug_max_emitters (empty=auto)", value=defaults[41])

                _stage_nav(0)

            with gr.Tab("Run", id="run"):
                a_dbg_bfp = gr.Checkbox(label="Save debug images to disk", value=defaults[39])
                with gr.Row(equal_height=True):
                    run_btn = gr.Button("Run Characterize PSF", variant="primary")
                    stop_btn = gr.Button("Stop", variant="stop", interactive=False)
                gr.Markdown("**Latest debug snapshot (live)**")
                live_progress = gr.HTML("")
                live_plot = gr.Plot(show_label=False)
                log_out = gr.Textbox(label="Output Log", lines=20, interactive=False)

                gr.Markdown(
                    "### Per-emitter results (populated once the run finishes)\n"
                    "Click an emitter on the raw image (if you used Calibration Setup), or "
                    "just pick one from the dropdown."
                )
                results_beads_state = gr.State([])
                with gr.Row(equal_height=True):
                    results_image = gr.Image(
                        label="Raw calibration data — click an emitter", interactive=False, visible=False,
                    )
                    with gr.Column():
                        results_dropdown = gr.Dropdown(label="Pick an emitter", choices=[])
                        results_status = gr.Textbox(
                            show_label=False, interactive=False,
                            placeholder="Run status / selected emitter appears here",
                        )
                results_plot = gr.Image(
                    label="Calculated (top row) vs Experimental (bottom row) — Z-slices left→right",
                    interactive=False,
                )

                _stage_nav(1)

            with gr.Tab("Generate Training Data", id="training_data") as td_tab:
                gr.Markdown(
                    "### 1. Load fitted PSF parameters from Phase Retrieval\n"
                    "The latest Phase Retrieval results load automatically. To try other values, "
                    "click **Override**, edit the boxes, then click **Apply**. **Revert** returns to the loaded results."
                )
                with gr.Row(equal_height=True):
                    td_pr_boxes = [gr.Number(label=label, value=v, interactive=False)
                                   for (_, label, _), v in zip(PR_PARAMS, initial_pr_values)]
                with gr.Row():
                    td_pr_override_btn = gr.Button("Override")
                    td_pr_revert_btn = gr.Button("Revert", interactive=False)
                td_pr_status = gr.Textbox(show_label=False, interactive=False, value=initial_pr_status)
                td_pr_results_state = gr.State(initial_pr_results)
                td_mask_override = gr.State("")
                td_pr_overrides = gr.State(None)
                td_pr_editing = gr.State(False)
                td_pr_mtime = gr.State(initial_pr_mtime)
                with gr.Accordion("Use a different phase mask (optional)", open=False):
                    td_mask_file = gr.File(
                        label="Browse for a .npy / .mat mask (replaces only the Phase Retrieval mask)",
                        file_types=[".npy", ".mat"], type="filepath", height=110,
                    )

                gr.Markdown("### 2. Compare simulated training frames with your data")
                gr.Markdown("**Server-side file path — only a small subsample is read.**")
                with gr.Row(equal_height=True):
                    td_exp_data_file = gr.Textbox(
                        label="Experimental data: multi-frame TIFF or folder of frame TIFFs (path on the server hosting this GUI)",
                        value=defaults[78],
                    )
                    td_subsample_n = gr.Number(
                        label="Frames to subsample", value=defaults[79], precision=0,
                    )
                with gr.Row(equal_height=True):
                    td_sample_btn = gr.Button("Sample Frames")
                    td_sample_status = gr.Textbox(
                        show_label=False, interactive=False,
                        placeholder="Click to read an evenly-spaced subsample of frames from the file above.",
                    )
                td_frame_state = gr.State(None)
                td_square_state = gr.State(None)  # (r0, r1, c0, c1) of the picked area, full-frame px
                td_seed_state = gr.State(0)       # fixed per picked area so slider changes redraw the same emitters
                td_view_state = gr.State(None)    # {"baseline", "hi"}: display scale fixed when the area is picked
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, min_width=260):
                        td_frame_image = gr.Image(
                            label="Click an area (square = one training frame, green cross = on-axis point)", interactive=False,
                            elem_id="td_frame_image",
                        )
                        td_t_slider = gr.Slider(label="Sampled frame", minimum=0, maximum=1, step=1, value=0)
                    with gr.Column(scale=1, min_width=120, elem_id="td_real_col"):
                        td_real_image = gr.Image(label="Your data", interactive=False, buttons=[],
                                                 elem_id="td_real")
                    with gr.Column(scale=5, elem_id="td_sliders"):
                        td_samples_image = gr.Image(
                            label="4 simulated training frames (same brightness scale as your data)",
                            interactive=False, elem_id="td_samples",
                        )
                        with gr.Row():
                            td_sig_min = gr.Slider(label="Signal min (photons)", value=defaults[47], **_td_slider_range(defaults[47], defaults[48], 20000, 50))
                            td_sig_max = gr.Slider(label="Signal max (photons)", value=defaults[48], **_td_slider_range(defaults[47], defaults[48], 20000, 50))
                        with gr.Row():
                            td_bg_min = gr.Slider(label="Background noise variance min (counts²)", value=defaults[49], **_td_slider_range(defaults[49], defaults[50], 1000, 1))
                            td_bg_max = gr.Slider(label="Background noise variance max (counts²)", value=defaults[50], **_td_slider_range(defaults[49], defaults[50], 1000, 1))
                        with gr.Row():
                            td_density_min = gr.Slider(label="Emitters/frame min", value=defaults[51], **_td_slider_range(defaults[51], defaults[52], 100, 1))
                            td_density_max = gr.Slider(label="Emitters/frame max", value=defaults[52], **_td_slider_range(defaults[51], defaults[52], 100, 1))
                        with gr.Row():
                            td_zmin = gr.Slider(label="Z min (µm)", value=defaults[53], **_td_slider_range(defaults[53], defaults[54], 6, 0.05))
                            td_zmax = gr.Slider(label="Z max (µm)", value=defaults[54], **_td_slider_range(defaults[53], defaults[54], 6, 0.05))
                        td_nfp_training = gr.Slider(label="NFP Center (µm)", value=defaults[80],
                                                    **_td_slider_range(defaults[80], defaults[80], 6, 0.05))

                gr.Markdown("### 3. More simulation settings")
                td_canvas_size = gr.Number(label="Training-frame canvas size (px)", value=defaults[55], precision=0,
                                           elem_id="td_canvas_size")
                td_sensor_size = gr.Number(
                    label="Camera sensor size (px)", value=None, precision=0,
                    info="Training frames are placed at random positions on a sensor this size, relative to the "
                         "calibrated on-axis bead. Filled in from the sampled experiment frames; enter it "
                         "yourself if you didn't sample any.",
                )

                with gr.Accordion("Advanced", open=False):
                    with gr.Row(equal_height=True):
                        td_num_z_voxel = gr.Number(label="Z voxels (D)", value=defaults[56], precision=0)
                        td_us_factor = gr.Number(label="Up-sampling factor", value=defaults[57], precision=0)
                    with gr.Row(equal_height=True):
                        td_blob_r = gr.Number(label="Blob radius (voxels)", value=defaults[58], precision=0)
                        td_blob_sigma = gr.Number(label="Blob sigma", value=defaults[59])
                        td_blob_maxv = gr.Number(label="Blob max value", value=defaults[60])
                    with gr.Row(equal_height=True):
                        td_noise_off_min = gr.Number(label="Baseline / noise offset min (counts)", value=defaults[61])
                        td_noise_off_max = gr.Number(label="Baseline / noise offset max (counts)", value=defaults[62])

                gr.Markdown("### 4. Simulate Training Data")
                with gr.Row(equal_height=True):
                    td_out_dir = gr.Textbox(label="Output folder", value=str(PROJECT_DIR / "training_data"))
                    td_n_ims = gr.Number(label="Number of frames", value=10000, precision=0)
                with gr.Row(equal_height=True):
                    td_simulate_btn = gr.Button("Simulate Training Data", variant="primary")
                    td_stop_btn = gr.Button("Stop", variant="stop", interactive=False)
                td_progress = gr.HTML(_td_progress_html(0, 0, "Not started"))
                td_log_out = gr.Textbox(label="Output Log", lines=5, max_lines=5, interactive=False)

                _stage_nav(2)

            with gr.Tab("Train Model", id="train") as train_tab:
                gr.Markdown("### 1. Training Data\n"
                            "The training data from the previous step loads automatically.")
                train_td_status = gr.Textbox(show_label=False, interactive=False)
                train_td_meta_state = gr.State(None)
                with gr.Accordion("Load training data from a different folder (optional)", open=False):
                    with gr.Row(equal_height=True):
                        train_data_dir = gr.Textbox(
                            label="Training data folder (holds x/, y.pickle, param.pickle)",
                            value=defaults[63] or str(PROJECT_DIR / "training_data"), scale=4,
                        )
                        train_load_td_btn = gr.Button("Load from this folder", scale=1)

                gr.Markdown("### 2. Configure")
                with gr.Group(elem_classes=["critical-config"]):
                    with gr.Row(equal_height=True):
                        train_ckpt_dir = gr.Textbox(
                            label="Checkpoint output folder",
                            value=defaults[64] or str(PROJECT_DIR / "training_results"),
                        )
                    with gr.Row(equal_height=True):
                        train_device = gr.Dropdown(
                            label="Device", choices=["auto", "cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())],
                            value=defaults[65],
                        )
                        train_resume_ckpt = gr.Textbox(
                            label="Resume from checkpoint (filename, empty = fresh run)", value=defaults[66],
                        )
                        train_num_epochs = gr.Number(label="Number of epochs", value=defaults[67], precision=0)

                with gr.Accordion("Advanced", open=False):
                    with gr.Row(equal_height=True):
                        train_batch_size = gr.Number(label="Batch size", value=defaults[68], precision=0)
                        train_lr = gr.Number(label="Learning rate", value=defaults[69])
                        train_early_stopping = gr.Number(label="Early stopping patience (epochs)", value=defaults[70], precision=0)
                    with gr.Row(equal_height=True):
                        train_val_split = gr.Number(label="Train/val split (train fraction)", value=defaults[71])
                        train_shuffle_split = gr.Checkbox(label="Shuffle before train/val split", value=defaults[72])
                        train_num_workers = gr.Number(label="DataLoader num_workers", value=defaults[73], precision=0)
                    with gr.Row(equal_height=True):
                        train_numpy_seed = gr.Number(label="NumPy seed", value=defaults[74], precision=0)
                        train_torch_seed = gr.Number(label="Torch seed", value=defaults[75], precision=0)
                    with gr.Row(equal_height=True):
                        train_sample_viz_every = gr.Number(label="Sample-viz cadence (epochs)", value=defaults[76], precision=0,
                                                           visible=False)  # the live sample now updates every epoch
                        train_viz_threshold = gr.Number(label="Viz decode threshold", value=defaults[77])

                with gr.Row(equal_height=True):
                    train_start_btn = gr.Button("Train Model", variant="primary")
                    train_stop_btn = gr.Button("Stop", variant="stop", interactive=False)

                gr.Markdown("**Live training monitor**")
                train_epoch_bar = gr.HTML(_td_progress_html(0, 0, "Not started"))
                # an Image, not gr.Plot: in this tab a streamed gr.Plot stays blank until the run ends
                train_live_plot = gr.Image(show_label=False, interactive=False, buttons=[], elem_id="train_graphs")
                train_sample_image = gr.Image(label="Sample frame (appears after the first epoch)",
                                              interactive=False, buttons=[], elem_id="train_sample", height=520)
                train_summary = gr.Textbox(
                    show_label=False, interactive=False,
                    placeholder="Best/last checkpoint paths appear here once training finishes.",
                )
                train_log_out = gr.Textbox(label="Output Log", lines=15, interactive=False)

                _stage_nav(3)

            with gr.Tab("Inference", id="inference") as infer_tab:
                gr.Markdown("### 1. Experimental data")
                infer_exp_data_file = gr.Textbox(
                    label="Experimental data to localize: multi-frame TIFF or folder of frame TIFFs (path on the server hosting this GUI)",
                    value=defaults[83],
                )
                infer_training_data_dir = gr.Textbox(value=defaults[81] or "", visible=False)

                gr.Markdown(
                    "### 2. Network\n"
                    "The best network from the Train Model step loads automatically. Its settings are shown "
                    "below; to try other values, click **Override**, edit the boxes, then click **Apply**. "
                    "**Revert** returns to the loaded settings."
                )
                infer_net_status = gr.Textbox(show_label=False, interactive=False)
                infer_net_source = gr.Textbox(show_label=False, interactive=False)
                infer_checkpoint_path = gr.Textbox(label="Network file", value=defaults[82], interactive=False)
                with gr.Row(equal_height=True):
                    infer_net_boxes = [gr.Number(label=label, interactive=False, precision=dec if dec == 0 else None)
                                       for _, label, dec in INFER_NET_PARAMS]
                with gr.Row():
                    infer_net_override_btn = gr.Button("Override")
                    infer_net_revert_btn = gr.Button("Revert", interactive=False)
                infer_net_state = gr.State(None)
                infer_net_overrides = gr.State(None)
                infer_net_editing = gr.State(False)
                infer_net_key = gr.State(None)
                infer_net_file_path = gr.State("")
                with gr.Accordion("Use a different network (optional)", open=False):
                    infer_net_file = gr.File(label="Browse for a network file (.pt)", file_types=[".pt"],
                                             type="filepath", height=110)
                    infer_net_trained_btn = gr.Button("Use the trained network")

                gr.Markdown("### 3. Configure")
                with gr.Group(elem_classes=["critical-config"]):
                    with gr.Row(equal_height=True):
                        infer_output_dir = gr.Textbox(
                            label="Output folder",
                            value=defaults[84] or str(PROJECT_DIR / "inference_results"),
                        )
                    with gr.Row(equal_height=True):
                        infer_device = gr.Dropdown(
                            label="Device", choices=["auto", "cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())],
                            value=defaults[85],
                        )
                        infer_threshold = gr.Number(label="Detection threshold", value=defaults[86])

                with gr.Accordion("Advanced", open=False):
                    with gr.Row(equal_height=True):
                        infer_center_fraction = gr.Number(label="Tile center fraction", value=defaults[87])
                        infer_save_chunk_frames = gr.Number(label="Save chunk (frames)", value=defaults[88], precision=0)
                    with gr.Row(equal_height=True):
                        infer_preview_frame_index = gr.Number(label="Preview page index", value=defaults[89], precision=0)
                        infer_live_viz_every_frames = gr.Number(label="Live-debug cadence (frames)", value=defaults[90], precision=0)

                infer_update_preview_btn = gr.Button("Update Preview")
                infer_preview_plot = gr.Plot(show_label=False)
                infer_preview_status = gr.Textbox(
                    show_label=False, interactive=False, placeholder="Preview status appears here.",
                )

                with gr.Row(equal_height=True):
                    infer_start_btn = gr.Button("Run Inference", variant="primary")
                    infer_stop_btn = gr.Button("Stop", variant="stop", interactive=False)

                gr.Markdown("**Live debug window**")
                infer_live_plot = gr.Plot(show_label=False)
                infer_summary = gr.Textbox(
                    show_label=False, interactive=False,
                    placeholder="CSV output paths appear here once inference finishes.",
                )
                infer_log_out = gr.Textbox(label="Output Log", lines=15, interactive=False)

                _stage_nav(4)

        # component list — order MUST match config_to_fields / fields_to_config
        all_fields = [
            m_M, m_NA, m_n_imm, u_lamda, m_n_sample,
            m_f4f, m_ps_cam, m_ps_BFP,
            u_nfp_range,
            u_calib_root_dir,
            u_zstack, u_central, u_offax_files, u_offax_coord, u_ext_mask,
            a_epochs, a_lr, a_loss, a_r_bead,
            a_betas, a_lr_phase, a_lr_sigma, a_lr_d,
            a_fd_range, a_fd_step, a_max_sh,
            a_g_sigma, a_g_size, a_circ,
            a_d_min, a_d_max, a_d_init,
            m_bitdepth, a_baseline, a_read_std, a_bg,
            a_noisy, a_save_dir,
            a_dbg_bfp, a_dbg_ev, a_dbg_max,
            a_lr_nfp, a_nfp_offset_init, a_nfp_offset_min, a_nfp_offset_max,
            a_mask_warmup,
            td_sig_min, td_sig_max,
            td_bg_min, td_bg_max,
            td_density_min, td_density_max,
            td_zmin, td_zmax,
            td_canvas_size,
            td_num_z_voxel, td_us_factor,
            td_blob_r, td_blob_sigma, td_blob_maxv,
            td_noise_off_min, td_noise_off_max,
            train_data_dir, train_ckpt_dir, train_device, train_resume_ckpt, train_num_epochs,
            train_batch_size, train_lr, train_early_stopping, train_val_split, train_shuffle_split,
            train_num_workers, train_numpy_seed, train_torch_seed, train_sample_viz_every, train_viz_threshold,
            td_exp_data_file, td_subsample_n,
            td_nfp_training,
            infer_training_data_dir, infer_checkpoint_path, infer_exp_data_file, infer_output_dir,
            infer_device, infer_threshold, infer_center_fraction, infer_save_chunk_frames,
            infer_preview_frame_index, infer_live_viz_every_frames,
        ]

        # microscope preset fields, in the fixed order used by microscopes.json entries
        microscope_fields = [m_M, m_NA, m_n_imm, m_f4f, m_ps_cam, m_ps_BFP, m_n_sample, m_bitdepth]

        # runtime-only state shared between run_handler and stop_handler — not part of Config,
        # never persisted. "busy" is an explicit one-run-at-a-time guard, kept even though
        # demo.queue()'s default concurrency_limit=1 already serializes Run clicks process-wide.
        _run_state = {"stop_event": None, "busy": False}
        # separate from _run_state above so the Run tab's PSF-characterization run and this
        # tab's training-data generation run never share a stop button / busy flag.
        _td_run_state = {"stop_event": None, "busy": False}
        # separate again for Train Model — all three worker threads redirect the process-global
        # sys.stdout, so all three busy flags must be cross-checked by every one of the three
        # run-starting handlers (see the guards in run_handler, on_td_simulate, on_train_start).
        _train_run_state = {"stop_event": None, "busy": False}
        # separate again for Inference -- same shared-sys.stdout hazard, so all four busy flags
        # must be cross-checked by every one of the four run-starting handlers now.
        _infer_run_state = {"stop_event": None, "busy": False}
        # Guards the check-then-claim sequence ("is anything busy? if not, claim my own busy
        # flag") in every one of the four start handlers above. Without this, two near-
        # simultaneous clicks on two different tabs could both see all four flags False before
        # either claims its own, and both worker threads would redirect sys.stdout at once.
        _busy_lock = threading.Lock()

        # ── Handlers ─────────────────────────────────────────────────────────

        def _scan_status(msg, ok=False):
            return gr.update(value=msg, elem_classes=["status-ok"] if ok else [])

        def scan_folder_handler(file_paths):
            if not file_paths:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), _scan_status("No folder selected.")
            tif_paths = [f for f in file_paths if str(f).lower().endswith((".tif", ".tiff"))]
            if not tif_paths:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), _scan_status("No .tif files found in the selected folder.")
            empty = [os.path.basename(f) for f in tif_paths if os.path.getsize(f) == 0]
            if empty:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), _scan_status(
                    f"ERROR: {len(empty)} file(s) arrived empty ({', '.join(empty)}). The browser can't read "
                    "files whose full path is longer than 260 characters -- move or rename the folder to a "
                    "shorter path and browse again.")
            # Copy into one real folder rather than os.path.commonpath(tif_paths) -- Gradio
            # uploads each file into its OWN per-file temp subdirectory for file_count="directory",
            # so the common path is just their shared temp-root ancestor, not a folder any of the
            # files actually live in (see CALIBRATION_FOLDER_IMPORTS_DIR's comment above).
            folder = _import_calib_folder(tif_paths)
            names = sorted(os.path.basename(p) for p in tif_paths)
            parsed = [_parse_coords_from_filename(n) for n in names]
            if all(p is not None for p in parsed):
                coord_update = json.dumps([[r, c] for r, c in parsed])
                warn = ""
            else:
                # Previously this silently left u_offax_coord untouched (gr.skip()) whenever any
                # filename didn't match "_x###_y###" -- if that textbox had stale content from an
                # earlier scan, the files list would update but the coordinates wouldn't, with no
                # indication anything was wrong. Now it always reflects exactly what was just
                # scanned: cleared here, with an explicit warning about which files couldn't be
                # parsed, rather than silently leaving mismatched old data in place.
                coord_update = "[]"
                bad = [n for n, p in zip(names, parsed) if p is None]
                warn = f" WARNING: could not parse coordinates from: {', '.join(bad)} -- fix these filenames or set coordinates manually under 'Calibration files (auto-filled)'."
            return (
                folder, "\n".join(names),
                gr.update(choices=names, value=None),
                coord_update,
                _scan_status(f"Found {len(names)} .tif file(s) in {folder}.{warn}"),
            )

        def move_onaxis_handler(selected, offaxis_text, offaxis_coord_text):
            # offaxis_coord_text is intentionally unused: the coordinates are always re-derived
            # from the filenames below (see the comment on coord_update), never taken from
            # whatever this textbox currently holds -- see the fix note just below for why.
            if not selected:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), _scan_status("Pick a file from the dropdown first.")
            lines = [ln.strip() for ln in str(offaxis_text).strip().split("\n") if ln.strip()]
            if selected not in lines:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), _scan_status(f"'{selected}' is not in the off-axis list.")
            lines.remove(selected)

            # Re-derive the off-axis coordinate list straight from the remaining filenames,
            # rather than index-popping a separately-maintained JSON array to match. The old
            # approach could silently desync files from coordinates (e.g. if a prior scan's
            # coordinate list didn't line up 1:1 with the files list for any reason) with no
            # warning to the user. Since every filename already embeds its own "_x###_y###"
            # coordinate by construction (both from "Calibration folder" scans and from the
            # interactive Calibration Setup picker), re-parsing is strictly more robust than
            # trying to keep two parallel lists in sync through every edit -- it cannot desync.
            reparsed = [_parse_coords_from_filename(n) for n in lines]
            if not lines:
                coord_update = "[]"
                warn = ""
            elif all(p is not None for p in reparsed):
                coord_update = json.dumps([[r, c] for r, c in reparsed])
                warn = ""
            else:
                coord_update = gr.skip()
                bad = [n for n, p in zip(lines, reparsed) if p is None]
                warn = f" WARNING: could not parse coordinates from: {', '.join(bad)} -- off-axis coordinates NOT updated, check these filenames."

            parsed = _parse_coords_from_filename(selected)
            central_update = json.dumps([parsed[0], parsed[1]]) if parsed is not None else gr.skip()

            return (
                selected, "\n".join(lines), gr.update(choices=lines, value=None),
                central_update, coord_update,
                _scan_status(f"Moved '{selected}' to the central-bead field.{warn}", ok=not warn),
            )

        # ── Calibration Setup handlers (click-to-crop emitter picker) ──────────

        def _range_display_text(z0: int, z1: int, Z: int) -> str:
            return f"Z-range: {z0}–{z1} ({z1 - z0 + 1}/{Z} slices)"

        def on_raw_file_uploaded(file_path):
            # a new raw file means a new picking session — wipe any emitter data left over
            # from whatever was previously loaded/picked, regardless of how this load goes, and
            # unlock the Z-range controls (they lock again once a new on-axis emitter is saved).
            cleared_fields = ("", "", "[]", "", "[]")
            unlock = (gr.update(interactive=True),) * 3
            # z_slider, z_min_display, z_max_display, z_range_display, raw_image, cropped_image
            no_change = (gr.skip(),) * 6
            if not file_path:
                return (None, [], None, *no_change,
                        "Browse a raw .tif file to begin.", "No file selected.", *cleared_fields, *unlock)
            try:
                arr = _read_tiff_with_retry(str(file_path))
            except Exception as exc:
                return (None, [], None, *no_change,
                        "Browse a raw .tif file to begin.", f"[ERROR] Could not read file: {exc}",
                        *cleared_fields, *unlock)
            if arr.ndim == 2:
                arr = arr[None, ...]
            elif arr.ndim != 3:
                return (None, [], None, *no_change,
                        "Browse a raw .tif file to begin.",
                        f"[ERROR] Expected a 2D or 3D TIFF, got shape {arr.shape}.", *cleared_fields, *unlock)
            Z, H, W = arr.shape
            vmin, vmax = float(arr.min()), float(arr.max())
            # Use the ORIGINAL filename (Gradio preserves it) but save under our own dedicated,
            # freshly-timestamped folder — not next to Gradio's temp upload copy of the raw
            # file, and not reused across sessions (avoids piling up near-duplicate crops, e.g.
            # the same emitter re-picked a pixel or two off, across separate times this same raw
            # file gets browsed).
            raw_stem = Path(str(file_path)).stem
            out_dir = _make_emitters_out_dir(raw_stem)
            stack_state = {
                "array": arr, "vmin": vmin, "vmax": vmax, "out_dir": out_dir,
                "H": H, "W": W, "Z": Z, "raw_stem": raw_stem,
            }
            mid_z = Z // 2
            z_last = max(Z - 1, 0)
            img = _render_raw_frame(stack_state, mid_z, [])
            return (
                stack_state, [], None,
                # gr.Slider requires minimum < maximum strictly -- a single-frame (Z=1, non-
                # stack) upload would otherwise crash with maximum=z_last=0=minimum. Keep the
                # slider's own maximum at least 1, and disable it when there's truly only one
                # frame to browse (z_last/z_min_display/z_max_display below stay at their real
                # values -- those are plain Numbers with no such constraint).
                gr.update(minimum=0, maximum=max(z_last, 1), value=mid_z, step=1, interactive=Z > 1),
                0, z_last,
                _range_display_text(0, z_last, Z),
                img, None,
                "Click the **on-axis (central)** emitter.",
                f"Loaded {Z}x{H}x{W} stack from {file_path}.",
                *cleared_fields, *unlock,
            )

        def on_z_slider_change(z, stack_state, emitters, pending):
            if not stack_state:
                return gr.skip()
            return _render_raw_frame(stack_state, z, emitters or [], pending)

        def _make_pending(stack_state, row, col, crop_size, z_min, z_max):
            """Build the pending-crop dict (+ a multi-Z-slice preview strip) for a given
            center/size, cropping only the user-selected Z sub-range (not the full stack) — shared
            by the click handler and by reacting to a crop-size or Z-range change afterward. The
            preview spans the crop's whole (trimmed) depth, not just one Z."""
            size = max(1, int(crop_size))
            H, W = stack_state["H"], stack_state["W"]
            bbox = _crop_window(row, col, size, H, W)
            r0, r1, c0, c1 = bbox
            z0, z1 = int(z_min), int(z_max)
            crop = stack_state["array"][z0:z1 + 1, r0:r1, c0:c1]
            pending = {"row": row, "col": col, "bbox": bbox, "crop": crop}
            preview = _multi_slice_strip(crop, stack_state["vmin"], stack_state["vmax"])
            return pending, preview

        def on_raw_image_click(evt: gr.SelectData, stack_state, crop_size, z, emitters, z_min, z_max):
            if not stack_state:
                return gr.skip(), None, None, "Browse a raw .tif file first."
            if crop_size is None:
                # gr.Number reports None while its field is momentarily empty mid-edit
                return gr.skip(), gr.skip(), gr.skip(), "Enter a crop size before clicking an emitter."
            col, row = int(evt.index[0]), int(evt.index[1])
            pending, preview = _make_pending(stack_state, row, col, crop_size, z_min, z_max)
            marked = _render_raw_frame(stack_state, z, emitters or [], pending)
            return pending, marked, preview, f"Clicked (row={row}, col={col}). Review the crop, then Confirm or Clear."

        def on_crop_size_change(crop_size, stack_state, pending, z, emitters, z_min, z_max):
            # only resizes a still-pending (unconfirmed) selection — already-saved crops keep
            # whatever size they were actually cropped+saved at. crop_size is None while the
            # field is momentarily empty mid-edit (e.g. clearing "70" before typing "50") — wait
            # for the next change event with a real number instead of erroring on it.
            if not stack_state or not pending or crop_size is None:
                return gr.skip(), gr.skip(), gr.skip()
            new_pending, preview = _make_pending(stack_state, pending["row"], pending["col"], crop_size, z_min, z_max)
            marked = _render_raw_frame(stack_state, z, emitters or [], new_pending)
            return new_pending, marked, preview

        def _apply_z_bound(new_bound, other_bound, is_min, stack_state, pending, crop_size):
            """Shared logic for the Set-min/Set-max buttons: capture the raw-image slider's
            current position as that bound, push the other bound along if crossed (so min can
            never exceed max), update the range display, and — if a crop is still pending —
            re-crop it to the new range too (same "only touches the pending selection" rule the
            crop-size field already follows)."""
            if not stack_state:
                return (gr.skip(),) * 5
            Z = stack_state["Z"]
            new_bound = max(0, min(int(new_bound), Z - 1))
            other_bound = int(other_bound)
            if is_min:
                z_min, z_max = new_bound, max(new_bound, other_bound)
            else:
                z_min, z_max = min(new_bound, other_bound), new_bound
            display = _range_display_text(z_min, z_max, Z)
            # crop_size can be None while its field is momentarily empty mid-edit — skip
            # re-cropping the pending selection in that case rather than erroring on it.
            if pending and crop_size is not None:
                new_pending, preview = _make_pending(
                    stack_state, pending["row"], pending["col"], crop_size, z_min, z_max
                )
            else:
                new_pending, preview = pending, gr.skip()
            return z_min, z_max, display, new_pending, preview

        def on_set_min_click(z, z_max, stack_state, pending, crop_size):
            return _apply_z_bound(z, z_max, True, stack_state, pending, crop_size)

        def on_set_max_click(z, z_min, stack_state, pending, crop_size):
            return _apply_z_bound(z, z_min, False, stack_state, pending, crop_size)

        def on_confirm(pending, stack_state, emitters, z, offaxis_files_text, offaxis_coord_text):
            no_field_change = (gr.skip(),) * 5
            no_lock_change = (gr.skip(), gr.skip(), gr.skip())
            if not pending or not stack_state:
                return (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                        "Nothing to confirm — click an emitter first.", *no_field_change, *no_lock_change)
            if len(emitters) >= 15:
                return (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                        "Already have the max of 15 emitters.", *no_field_change, *no_lock_change)

            row, col, bbox, crop = pending["row"], pending["col"], pending["bbox"], pending["crop"]
            is_onaxis = len(emitters) == 0

            if is_onaxis:
                tag = "center"
            else:
                onaxis = next(e for e in emitters if e["is_onaxis"])
                tag = _compass_tag(row - onaxis["row"], col - onaxis["col"])

            filename = f"{tag}_x{col}_y{row}.tif"
            out_dir = stack_state["out_dir"]
            os.makedirs(out_dir, exist_ok=True)
            tifffile.imwrite(os.path.join(out_dir, filename), crop)

            new_emitters = emitters + [
                {"is_onaxis": is_onaxis, "row": row, "col": col, "bbox": bbox, "filename": filename}
            ]
            count = len(new_emitters)

            if is_onaxis:
                field_updates = (out_dir, filename, json.dumps([row, col]), gr.skip(), gr.skip())
            else:
                lines = [ln.strip() for ln in str(offaxis_files_text).strip().split("\n") if ln.strip()]
                lines.append(filename)
                try:
                    coords = json.loads(str(offaxis_coord_text)) if str(offaxis_coord_text).strip() else []
                    if not isinstance(coords, list):
                        coords = []
                except (ValueError, TypeError):
                    coords = []
                coords.append([row, col])
                field_updates = (gr.skip(), gr.skip(), gr.skip(), "\n".join(lines), json.dumps(coords))

            if count >= 15:
                instruction = f"Done — 15 emitters saved to {out_dir}."
            elif is_onaxis:
                instruction = ("On-axis emitter confirmed — crop size and Z-range are now locked "
                               "so every emitter matches. Click off-axis emitter #1 (up to 14 more).")
            else:
                instruction = f"Click off-axis emitter #{count} (up to 15 total, {count} confirmed)."

            # lock crop size + Z-range in place after the on-axis emitter, so every later crop is
            # the same X/Y size and Z depth — re-picking any of these between emitters would
            # otherwise leave some crops a different shape than others, which downstream code
            # (fixed-shape stacking across beads) can't handle. "Restart All" is the escape hatch.
            lock_update = (gr.update(interactive=False),) * 3 if is_onaxis else no_lock_change

            status = f"Saved {filename} ({crop.shape[0]}x{crop.shape[1]}x{crop.shape[2]})."
            marked = _render_raw_frame(stack_state, z, new_emitters)
            return (new_emitters, None, marked, None, instruction, status, *field_updates, *lock_update)

        def on_clear(stack_state, z, emitters):
            if not stack_state:
                return None, gr.skip(), None, "Cleared — click a new emitter location."
            marked = _render_raw_frame(stack_state, z, emitters or [])
            return None, marked, None, "Cleared — click a new emitter location."

        def on_restart_all(stack_state, z):
            """Wipe every confirmed emitter for the current raw file, unlock crop size +
            Z-range, and empty out this session's own output folder on disk — deletes it
            (recreated fresh by the next Confirm's os.makedirs) rather than spawning yet another
            timestamped folder, so repeated restarts on one raw file don't leave a trail of
            near-empty folders behind. Safe to rmtree here: out_dir is this session's own
            uniquely-timestamped subfolder, never the shared CALIBRATION_EMITTERS_DIR constant."""
            if not stack_state:
                return (gr.skip(),) * 8 + ("Nothing to restart — no file loaded.",) + (gr.skip(),) * 8
            Z = stack_state["Z"]
            z_last = max(Z - 1, 0)
            out_dir = stack_state["out_dir"]
            if os.path.isdir(out_dir):
                shutil.rmtree(out_dir)
            marked = _render_raw_frame(stack_state, z, [])
            cleared_fields = ("", "", "[]", "", "[]")
            reset_locks = (
                gr.update(interactive=True, value=121), gr.update(interactive=True), gr.update(interactive=True),
            )
            return (
                [], None, 0, z_last, _range_display_text(0, z_last, Z), marked, None,
                "Click the **on-axis (central)** emitter.",
                "Restarted — all emitters cleared and this session's output folder emptied.",
                *cleared_fields, *reset_locks,
            )

        def microscope_load_handler(name):
            data = _load_microscopes()
            preset = data.get(name)
            if preset is None:
                return [gr.update()] * len(MICROSCOPE_FIELDS)
            return [preset.get(k, gr.update()) for k in MICROSCOPE_FIELDS]

        def microscope_save_handler(name, M, NA, n_immersion, f_4f, ps_camera, ps_BFP, n_sample, bitdepth):
            name = str(name).strip()
            if not name:
                return gr.update(), "[ERROR] Enter a microscope name first."
            data = _load_microscopes()
            data[name] = {
                "M": float(M), "NA": float(NA), "n_immersion": float(n_immersion),
                "f_4f": float(f_4f), "ps_camera": float(ps_camera), "ps_BFP": float(ps_BFP),
                "n_sample": float(n_sample), "bitdepth": int(float(bitdepth)),
            }
            _save_microscopes(data)
            return gr.update(choices=list(data.keys()), value=name), f"Saved microscope '{name}'."

        # ── Per-emitter results viewer handlers ─────────────────────────────────

        def _find_emitter_by_name(emitters, name):
            return next((e for e in emitters if Path(e["filename"]).stem == name), None)

        def on_results_bead_select(bead_name, beads, stack_state, emitters):
            bead = next((b for b in beads if b["name"] == bead_name), None)
            if bead is None:
                return gr.skip(), None, "Pick an emitter to view its results."
            img = _render_bead_comparison(bead["exp_path"], bead["sim_path"])
            status = f"Showing '{bead_name}' — calculated (top) vs experimental (bottom)."
            if not stack_state or not emitters:
                return gr.skip(), img, status
            selected = _find_emitter_by_name(emitters, bead_name)
            marked = _render_raw_frame(stack_state, stack_state["Z"] // 2, emitters, selected)
            return marked, img, status

        def on_results_image_click(evt: gr.SelectData, emitters, beads, stack_state):
            if not emitters or not stack_state:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            col, row = int(evt.index[0]), int(evt.index[1])
            # require the click to actually land inside an emitter's own crop box — clicking
            # empty background shouldn't silently jump to "nearest" bead.
            hits = [e for e in emitters
                    if e["bbox"][0] <= row < e["bbox"][1] and e["bbox"][2] <= col < e["bbox"][3]]
            if not hits:
                return gr.skip(), gr.skip(), gr.skip(), "Click inside an emitter's box to select it."
            closest = min(hits, key=lambda e: (e["row"] - row) ** 2 + (e["col"] - col) ** 2)
            name = Path(closest["filename"]).stem
            bead = next((b for b in beads if b["name"] == name), None)
            if bead is None:
                return gr.update(value=None), gr.skip(), None, f"'{name}' wasn't part of this run's results."
            img = _render_bead_comparison(bead["exp_path"], bead["sim_path"])
            marked = _render_raw_frame(stack_state, stack_state["Z"] // 2, emitters, closest)
            return (gr.update(value=name), marked, img,
                    f"Showing '{name}' — calculated (top) vs experimental (bottom).")

        def stop_handler():
            if _run_state["stop_event"] is not None:
                _run_state["stop_event"].set()
                gr.Info(
                    "Stop requested — finishing the current epoch and saving results. "
                    "This can take a little while.",
                    duration=6,
                )
            return gr.update(value="⏳ Stopping…", interactive=False)

        def run_handler(raw_stack_state, emitters_state_val, *vals):
            # results_beads_state, results_dropdown, results_image, results_plot, results_status
            no_results_change = (gr.skip(),) * 5
            # also blocks against a concurrent Generate Training Data run: both worker threads
            # redirect the process-global sys.stdout, which corrupts each other's log streams
            # (and each other's redirection) if they ever run at the same time.
            with _busy_lock:
                if (_run_state["busy"] or _td_run_state["busy"] or _train_run_state["busy"]
                        or _infer_run_state["busy"]):
                    busy_elsewhere = True
                else:
                    _run_state["busy"] = True
                    busy_elsewhere = False
            if busy_elsewhere:
                # gr.skip() for this tab's own Start/Stop buttons, not gr.update(...) -- this
                # branch fires even when a DIFFERENT tab is the one that's busy, in which case
                # no worker starts here and nothing would ever re-enable run_btn afterward
                # (previously this disabled run_btn/enabled stop_btn unconditionally, leaving
                # run_btn stuck disabled -- and stop_btn an inert no-op -- until a page reload).
                yield ("[ERROR] Another run (Phase Retrieval, Generate Training Data, or Train Model) "
                       "is already in progress.",
                       gr.skip(), gr.skip(), gr.skip(), *no_results_change, gr.skip())
                return

            try:
                cfg = fields_to_config(*vals)
            except Exception as exc:
                _run_state["busy"] = False  # release the claim -- bailing before any worker starts
                yield (f"[CONFIG ERROR] {exc}", gr.skip(),
                       gr.update(interactive=True), gr.update(interactive=False), *no_results_change,
                       gr.skip())
                return
            # persist so the next server start reloads these values
            try:
                cfg.save(DEFAULT_SAVE_PATH)
            except Exception as exc:
                print(f"[WARN] could not save config to {DEFAULT_SAVE_PATH}: {exc}")

            q: queue.SimpleQueue = queue.SimpleQueue()
            old_stdout = sys.stdout
            sys.stdout = _StreamToQueue(q)
            done_evt = threading.Event()
            run_error: list = [None]
            live_box: dict = {}
            stop_event = threading.Event()
            _run_state["stop_event"] = stop_event

            def _worker():
                try:
                    characterize_PSF(cfg, live_box=live_box, stop_event=stop_event)
                except Exception as exc:
                    q.put(f"\n[EXCEPTION] {exc}\n")
                    run_error[0] = exc
                finally:
                    sys.stdout = old_stdout
                    _run_state["busy"] = False
                    done_evt.set()

            threading.Thread(target=_worker, daemon=True).start()

            log = ""
            last_seen_version = 0
            last_progress_html = ""
            while True:
                try:
                    chunk = q.get(timeout=0.2)
                    log += chunk
                except queue.Empty:
                    if done_evt.is_set():
                        break
                    # heartbeat keeps the WebSocket alive — fall through to yield below

                version = live_box.get("version", 0)
                if version != last_seen_version:
                    last_seen_version = version
                    plot_update = _build_live_figure(live_box)
                else:
                    plot_update = gr.update()  # gr.skip() keeps a Plot blank while the event streams
                # once Stop has been clicked, stop_handler already set the "Stopping…" label —
                # keep the button disabled (don't touch its value) instead of re-enabling it
                stop_btn_update = gr.skip() if stop_event.is_set() else gr.update(interactive=True)
                progress_html = _live_progress_html(live_box)
                if progress_html != last_progress_html:
                    last_progress_html = progress_html
                    progress_update = progress_html
                else:
                    progress_update = gr.skip()
                yield (log, plot_update, gr.update(interactive=False), stop_btn_update, *no_results_change,
                       progress_update)

            while not q.empty():
                log += q.get_nowait()

            version = live_box.get("version", 0)
            if version != last_seen_version:
                plot_update = _build_live_figure(live_box)
            else:
                plot_update = gr.update()  # gr.skip() keeps a Plot blank while the event streams

            _run_state["stop_event"] = None
            log += "\n\n--- DONE ---" if run_error[0] is None else f"\n\n--- FAILED: {run_error[0]} ---"

            # Populate the per-emitter results viewer from phase_retrieval()'s own saved
            # outputs — only on a clean finish (full run or user Stop); on an exception, leave
            # it untouched rather than showing possibly-stale results from an earlier run.
            if run_error[0] is None:
                beads = _discover_run_beads(RESULTS_DIR, _expected_bead_names(cfg))
                bead_names = [b["name"] for b in beads]
                default_bead = next((b for b in beads if b["cnt"] == 0), beads[0] if beads else None)
                if default_bead is not None:
                    results_plot_update = _render_bead_comparison(default_bead["exp_path"], default_bead["sim_path"])
                    results_status_update = (
                        f"Showing '{default_bead['name']}' — calculated (top) vs experimental (bottom)."
                    )
                    dropdown_update = gr.update(choices=bead_names, value=default_bead["name"])
                else:
                    results_plot_update = None
                    results_status_update = "Run finished but no per-emitter result files were found."
                    dropdown_update = gr.update(choices=[], value=None)

                if emitters_state_val and raw_stack_state:
                    selected = (
                        _find_emitter_by_name(emitters_state_val, default_bead["name"])
                        if default_bead is not None else None
                    )
                    marked = _render_raw_frame(
                        raw_stack_state, raw_stack_state["Z"] // 2, emitters_state_val, selected
                    )
                    image_update = gr.update(value=marked, visible=True)
                else:
                    image_update = gr.update(visible=False)

                results_outputs = (beads, dropdown_update, image_update, results_plot_update, results_status_update)
            else:
                results_outputs = no_results_change

            yield (log, plot_update, gr.update(interactive=True),
                   gr.update(value="Stop", interactive=False), *results_outputs, "")

        # ── Generate Training Data tab handlers ─────────────────────────────────

        def on_td_tab_select(mask_path, overrides, seen_mtime):
            # reload only when a new Phase Retrieval result was saved; that also drops the user's overrides
            mtime = _pr_results_mtime()
            if mtime == seen_mtime:
                return (gr.skip(),) * (7 + len(PR_PARAMS))
            return _td_pr_reset(mask_path, mtime)

        def _td_pr_reset(mask_path, mtime):
            # editing, override btn, revert btn, overrides, mtime, results, status, *boxes
            results, status, *vals = _td_pr_outputs(mask_path, None)
            return (False, gr.update(value="Override"), gr.update(interactive=False), None, mtime, results, status,
                    *[gr.update(value=v, interactive=False) for v in vals])

        def on_td_pr_revert(mask_path):
            return _td_pr_reset(mask_path, _pr_results_mtime())

        def on_td_pr_override(editing, mask_path, *values):
            # first click unlocks the boxes; second click (now "Apply") applies them and locks again
            results, _ = _load_pr_results_and_status()
            if results is None:
                return (gr.skip(),) * (6 + len(PR_PARAMS))
            if not editing:
                return (True, gr.update(value="Apply"), gr.update(interactive=True), gr.skip(), gr.skip(), gr.skip(),
                        *[gr.update(interactive=True)] * len(PR_PARAMS))
            overrides = {k: float(v) for (k, _, dec), v in zip(PR_PARAMS, values)
                         if v is not None and float(v) != round(results[k], dec)}
            results, status, *vals = _td_pr_outputs(mask_path, overrides)
            return (False, gr.update(value="Override"), gr.update(interactive=bool(overrides)),
                    overrides or None, results, status,
                    *[gr.update(value=v, interactive=False) for v in vals])

        def on_td_mask_upload(tmp_path, overrides):
            mask_path = _import_starting_mask(tmp_path)
            return (mask_path,) + _td_pr_outputs(mask_path, overrides)

        def on_td_exp_file_change(path):
            """Fires as soon as the user enters/edits the experimental-data file path, before
            they click "Sample Frames" -- a cheap existence/content check (reads the TIFF page
            directory only, no frame pixel data) that either flags a bad path for them to
            re-select, or shows a small confirmation that the path is good, in the same status
            box the sampling step itself reports into."""
            if not path or not str(path).strip():
                return gr.skip()
            try:
                n_frames = len(app_utils.list_experimental_frames(str(path).strip()))
            except Exception as exc:
                return f"[ERROR] {exc} Please enter a different path."
            kind = "folder" if os.path.isdir(app_utils.resolve_user_path(path)) else "file"
            return f"✓ Found {n_frames} frame(s) in this {kind}."

        def _full_fov_from_frame_state(frame_state):
            if not frame_state:
                return None
            return min(frame_state["arrays"][0].shape)

        def _render_td_frame(frame_state, t, square, central_json):
            t = max(0, min(int(t), frame_state["T"] - 1))
            gray = _normalize_slice(frame_state["arrays"][t], frame_state["vmin"], frame_state["vmax"])
            rgb = np.stack([gray, gray, gray], axis=-1).copy()
            # thick enough to stay visible when the frame is shown at ~1/3 screen width
            thickness = max(2, round(max(gray.shape) / 200))
            if square is not None:
                _draw_box(rgb, square, _PENDING_BOX_COLOR, thickness=thickness)
            onaxis = _parse_onaxis(central_json)
            if onaxis is not None:
                _draw_cross(rgb, *onaxis, _ONAXIS_BOX_COLOR, arm=max(8, round(max(gray.shape) / 30)), thickness=thickness)
            return rgb

        def _td_square_at(frame_state, row, col, size):
            H, W = frame_state["arrays"][0].shape
            return _crop_window_rect(int(row), int(col), int(size), int(size), H, W)

        def _td_samples(pr_results, frame_state, square, seed, view, vals):
            """Image of 4 simulated frames at the picked area, on the crop's fixed scale; raises on bad settings."""
            cfg = fields_to_config(*vals)
            param_dict = cfg.generate_training_param_dict(pr_results, _full_fov_from_frame_state(frame_state))
            r0, r1, c0, c1 = square
            # seed for repeatable emitters, then restore numpy's global state so a background
            # Simulate Training Data / training run keeps its own random sequence
            rng_state = np.random.get_state()
            np.random.seed(int(seed))
            try:
                sims = app_utils.generate_training_frames(param_dict, 4, tile_center=((r0 + r1) / 2.0, (c0 + c1) / 2.0))
            finally:
                np.random.set_state(rng_state)
            return _td_samples_strip(sims, view["hi"])

        def _td_real(frame_state, t, square, view):
            """The user's data in the square, baseline-subtracted, on the scale fixed when the area was picked."""
            r0, r1, c0, c1 = square
            t = max(0, min(int(t), frame_state["T"] - 1))
            return _td_rgb2x(_td_gray(frame_state["arrays"][t][r0:r1, c0:c1] - view["baseline"], view["hi"]))

        def on_td_sample_frames(path, n_samples, central_json):
            no_slider = gr.update(minimum=0, maximum=1, value=0)
            if not path or not str(path).strip():
                return (None, None, None, "Enter an experimental data path (on the server hosting this GUI) first.",
                        no_slider, None, None, gr.skip())
            try:
                sample = app_utils.sample_experimental_frames(str(path).strip(), n_samples)
            except Exception as exc:
                return None, None, None, f"[ERROR] {exc}", no_slider, None, None, gr.skip()
            mid_t = sample["T"] // 2
            # gr.Slider needs minimum < maximum, so a single sampled frame keeps maximum=1 and is locked
            t_update = gr.update(minimum=0, maximum=max(sample["T"] - 1, 1), value=mid_t, step=1,
                                 interactive=sample["T"] > 1)
            status = (f"Sampled {sample['T']} of {sample['total_pages_in_file']} frame(s) from '{path}'. "
                      f"Now click an area on the frame.")
            return sample, None, _render_td_frame(sample, mid_t, None, central_json), status, t_update, None, None, min(sample["arrays"][0].shape)

        def on_td_frame_click(evt: gr.SelectData, frame_state, t, pr_results, *vals):
            n_out = 12
            if not frame_state:
                gr.Warning("Sample experimental frames first.")
                return (gr.skip(),) * n_out
            if pr_results is None:
                gr.Warning("Load Phase Retrieval results first (section 1).")
                return (gr.skip(),) * n_out
            try:
                size = int(fields_to_config(*vals).training.canvas_size_px)
            except Exception as exc:
                gr.Warning(str(exc))
                return (gr.skip(),) * n_out
            square = _td_square_at(frame_state, evt.index[1], evt.index[0], size)

            # baseline = darkest pixel's mean over the sampled frames, its std^2 = noise variance;
            # peak = 99th-percentile pixel over the sampled frames (the max is dominated by outliers)
            t_stack = np.stack(frame_state["arrays"])
            mean, std = app_utils.temporal_noise_baseline(t_stack, square)
            exp_maxv = app_utils.temporal_peak(t_stack, square, percentile=99)
            variance = std ** 2
            bg_min, bg_max = round(max(0.0, 0.7 * variance), 1), round(1.3 * variance, 1)
            vals = list(vals)
            for comp, v in [(td_bg_min, bg_min), (td_bg_max, bg_max), (td_noise_off_min, mean), (td_noise_off_max, mean)]:
                vals[all_fields.index(comp)] = v
            sig_updates = (gr.skip(), gr.skip())
            try:
                param_dict = fields_to_config(*vals).generate_training_param_dict(
                    pr_results, _full_fov_from_frame_state(frame_state))
                sig_min, sig_max = app_utils.estimate_signal_range(param_dict, mean, exp_maxv)
                vals[all_fields.index(td_sig_min)], vals[all_fields.index(td_sig_max)] = sig_min, sig_max
                top = max(20000, 1.5 * sig_max)
                sig_updates = (gr.update(value=sig_min, maximum=top), gr.update(value=sig_max, maximum=top))
            except Exception as exc:
                gr.Warning(f"Signal not calibrated: {exc}")
            bg_top = max(1000, 1.5 * bg_max)
            seed = int(np.random.randint(0, 2 ** 31 - 1))
            r0, r1, c0, c1 = square
            crop = frame_state["arrays"][max(0, min(int(t), frame_state["T"] - 1))][r0:r1, c0:c1] - mean
            view = {"baseline": mean, "hi": float(np.percentile(np.clip(crop, 0, None), 99.9)) or 1.0}
            real_img = _td_real(frame_state, t, square, view)
            try:
                samples = _td_samples(pr_results, frame_state, square, seed, view, vals)
            except Exception as exc:
                samples = gr.skip()
                gr.Warning(str(exc))
            return (square, seed, view, _render_td_frame(frame_state, t, square, vals[all_fields.index(u_central)]), real_img, samples,
                    *sig_updates, gr.update(value=bg_min, maximum=bg_top), gr.update(value=bg_max, maximum=bg_top),
                    mean, mean)

        def on_td_refresh(pr_results, frame_state, square, seed, view, *vals):
            """Re-renders only the 4 samples (same emitters) after a slider change."""
            if pr_results is None or not frame_state or square is None:
                return gr.skip()
            try:
                return _td_samples(pr_results, frame_state, square, seed, view, vals)
            except Exception as exc:
                gr.Warning(str(exc))
                return gr.skip()

        def on_td_simulate(pr_results, out_dir, n_ims, frame_state, sensor_size, *vals):
            # also blocks against a concurrent Run-tab phase retrieval — see the matching guard
            # in run_handler for why (shared sys.stdout redirection).
            with _busy_lock:
                if (_td_run_state["busy"] or _run_state["busy"] or _train_run_state["busy"]
                        or _infer_run_state["busy"]):
                    busy_elsewhere = True
                else:
                    _td_run_state["busy"] = True
                    busy_elsewhere = False
            if busy_elsewhere:
                # gr.skip() for this tab's own Start/Stop buttons -- see run_handler's matching
                # guard for why (this branch also fires when a DIFFERENT tab is the busy one).
                yield ("[ERROR] Another run (Phase Retrieval, Generate Training Data, or Train Model) "
                       "is already in progress.",
                       gr.skip(), gr.skip(), gr.skip())
                return
            if pr_results is None:
                _td_run_state["busy"] = False
                yield "[ERROR] Load Phase Retrieval Results first.", gr.update(interactive=True), gr.update(interactive=False), gr.skip()
                return
            full_fov = _full_fov_from_frame_state(frame_state) or (int(sensor_size) if sensor_size else None)
            if not full_fov:
                _td_run_state["busy"] = False
                yield ("[ERROR] Sample experiment frames (section 2) or enter the camera sensor size (section 3) first.",
                       gr.update(interactive=True), gr.update(interactive=False), gr.skip())
                return
            try:
                cfg = fields_to_config(*vals)
                param_dict = cfg.generate_training_param_dict(pr_results, full_fov)
            except Exception as exc:
                _td_run_state["busy"] = False
                yield f"[CONFIG ERROR] {exc}", gr.update(interactive=True), gr.update(interactive=False), gr.skip()
                return

            q: queue.SimpleQueue = queue.SimpleQueue()
            old_stdout = sys.stdout
            sys.stdout = _StreamToQueue(q)
            done_evt = threading.Event()
            run_error: list = [None]
            stop_event = threading.Event()
            _td_run_state["stop_event"] = stop_event

            def _worker():
                try:
                    app_utils.generate_training_data(param_dict, str(out_dir), int(n_ims), stop_event=stop_event)
                except Exception as exc:
                    q.put(f"\n[EXCEPTION] {exc}\n")
                    run_error[0] = exc
                finally:
                    sys.stdout = old_stdout
                    _td_run_state["busy"] = False
                    done_evt.set()

            threading.Thread(target=_worker, daemon=True).start()

            # progress lines drive the bar; the log keeps only the clearing / saving / error lines
            buf, kept, done_n, total = "", [], 0, int(n_ims)
            t_start = time.time()

            def _consume(chunk):
                nonlocal buf, done_n
                buf += chunk
                *lines, buf = buf.split("\n")
                for line in lines:
                    m = re.search(r"\[TD\] training image \[(\d+) / (\d+)\]", line)
                    if m:
                        done_n = int(m.group(1))
                    elif line.startswith(("[TD]", "[EXCEPTION]")) or "Error" in line:
                        kept.append(line.strip())

            def _bar(label=None):
                el = time.time() - t_start
                eta = el / done_n * (total - done_n) if done_n else None
                text = label or (f"{done_n} / {total} frames, elapsed {_fmt_hms(el)}"
                                 + (f", about {_fmt_hms(eta)} left" if eta is not None else ""))
                return _td_progress_html(done_n, total, text)

            while True:
                try:
                    _consume(q.get(timeout=0.2))
                except queue.Empty:
                    if done_evt.is_set():
                        break
                stop_btn_update = gr.skip() if stop_event.is_set() else gr.update(interactive=True)
                yield "\n".join(kept), gr.update(interactive=False), stop_btn_update, _bar()

            while not q.empty():
                _consume(q.get_nowait())
            _consume("\n")

            _td_run_state["stop_event"] = None
            if run_error[0] is None:
                kept.append("--- DONE ---")
                final = _bar(f"Done: {done_n} / {total} frames in {_fmt_hms(time.time() - t_start)}")
            else:
                kept.append(f"--- FAILED: {run_error[0]} ---")
                final = _bar(f"Failed after {done_n} / {total} frames")
            yield "\n".join(kept), gr.update(interactive=True), gr.update(value="Stop", interactive=False), final

        def on_td_stop():
            if _td_run_state["stop_event"] is not None:
                _td_run_state["stop_event"].set()
                gr.Info("Stop requested — finishing the current frame.", duration=6)
            return gr.update(value="⏳ Stopping…", interactive=False)

        # ── Train Model tab handlers ─────────────────────────────────────────────

        def on_train_load_td(training_data_dir):
            try:
                meta = app_utils.load_training_data_metadata(str(training_data_dir))
            except Exception as exc:
                return None, f"[ERROR] Could not load training data: {exc}"
            if meta is None:
                return None, ("No training data found yet at this path — point this at any "
                               "folder generate_training_data() has written to (a previous run's "
                               "output is fine, not just the one just generated in this session), "
                               "or run Generate Training Data first.")
            n_frames = len(meta["labels"]) - len(app_utils._TRAINING_DATA_LABEL_METADATA_KEYS)
            fh, fw = meta["labels"].get("camera_size_px") or (meta["param_dict"]["H"], meta["param_dict"]["W"])
            status = f"Loaded {max(n_frames, 0)} frame(s) of {fh}×{fw} px with their true emitter positions."
            try:
                data_warnings = app_utils.check_training_data_folder(str(training_data_dir), meta)
            except Exception as exc:
                data_warnings = [f"(sanity checks themselves failed, ignoring: {exc})"]
            if data_warnings:
                status += " ⚠ " + " ".join(data_warnings)
            return meta, status

        def on_train_start(td_meta, *vals):
            with _busy_lock:
                if (_train_run_state["busy"] or _run_state["busy"] or _td_run_state["busy"]
                        or _infer_run_state["busy"]):
                    busy_elsewhere = True
                else:
                    _train_run_state["busy"] = True
                    busy_elsewhere = False
            if busy_elsewhere:
                # gr.skip() for this tab's own Start/Stop buttons -- see run_handler's matching
                # guard for why (this branch also fires when a DIFFERENT tab is the busy one).
                yield ("[ERROR] Another run (Phase Retrieval, Generate Training Data, or Train Model) "
                       "is already in progress.", gr.skip(), gr.skip(),
                       gr.skip(), gr.skip(), gr.skip(), gr.skip())
                return
            if td_meta is None:
                _train_run_state["busy"] = False
                yield ("[ERROR] Load Training Data first.", gr.skip(), gr.skip(),
                       gr.update(interactive=True), gr.update(interactive=False), gr.skip(), gr.skip())
                return
            try:
                cfg = fields_to_config(*vals)
                param_dict, training_dict = cfg.generate_training_run_dict(td_meta)
            except Exception as exc:
                _train_run_state["busy"] = False
                yield (f"[CONFIG ERROR] {exc}", gr.skip(), gr.skip(),
                       gr.update(interactive=True), gr.update(interactive=False), gr.skip(), gr.skip())
                return

            q: queue.SimpleQueue = queue.SimpleQueue()
            old_stdout = sys.stdout
            sys.stdout = _StreamToQueue(q)
            done_evt = threading.Event()
            run_error: list = [None]
            result: list = [None]
            live_box: dict = {}
            stop_event = threading.Event()
            _train_run_state["stop_event"] = stop_event

            def _worker():
                try:
                    result[0] = app_utils.train_model(param_dict, training_dict, live_box=live_box, stop_event=stop_event)
                except Exception as exc:
                    q.put(f"\n[EXCEPTION] {exc}\n")
                    run_error[0] = exc
                finally:
                    sys.stdout = old_stdout
                    _train_run_state["busy"] = False
                    done_evt.set()

            threading.Thread(target=_worker, daemon=True).start()

            log_filter = _TrainLogFilter()
            log = ""
            last_seen_version = 0
            last_panel = None  # (version, phase) last shown
            while True:
                try:
                    log = log_filter.feed(q.get(timeout=0.2))
                except queue.Empty:
                    if done_evt.is_set():
                        break

                version = live_box.get("version", 0)
                if version != last_seen_version:
                    last_seen_version = version
                    plot_update = _fig_to_rgb(_build_train_live_figure(live_box))
                else:
                    plot_update = gr.update()  # gr.skip() keeps a Plot blank while the event streams
                # sample panel: input frame, then input + predicted PSFs, alternating every 2 seconds
                phase = int(time.time() / 2) % 2
                panel_update = gr.update()  # gr.skip() keeps a Plot blank while the event streams
                if "input_frame" in live_box and last_panel != (version, phase):
                    last_panel = (version, phase)
                    img, cap = _train_sample_panel(live_box, with_prediction=bool(phase))
                    panel_update = gr.update(value=img, label=cap)
                stop_btn_update = gr.skip() if stop_event.is_set() else gr.update(interactive=True)
                yield (log, plot_update, gr.skip(), gr.update(interactive=False), stop_btn_update, panel_update,
                       _train_batch_bar(live_box))

            while not q.empty():
                log = log_filter.feed(q.get_nowait())
            log = log_filter.feed("\n")

            version = live_box.get("version", 0)
            plot_update = _fig_to_rgb(_build_train_live_figure(live_box)) if version != last_seen_version else gr.skip()

            _train_run_state["stop_event"] = None
            log += "\n\n--- DONE ---" if run_error[0] is None else f"\n\n--- FAILED: {run_error[0]} ---"
            summary = f"net_file={result[0][0]}, fit_file={result[0][1]}" if result[0] else gr.skip()
            img, cap = _train_sample_panel(live_box, with_prediction=True)
            yield (log, plot_update, summary,
                   gr.update(interactive=True), gr.update(value="Stop", interactive=False),
                   gr.update(value=img, label=cap) if img is not None else gr.skip(),
                   _train_batch_bar(live_box, finished=True))

        def on_train_stop():
            if _train_run_state["stop_event"] is not None:
                _train_run_state["stop_event"].set()
                gr.Info("Stop requested — finishing the current epoch and saving a resumable checkpoint.", duration=6)
            return gr.update(value="⏳ Stopping…", interactive=False)

        # ── Inference tab handlers ──────────────────────────────────────────────

        n_net = len(INFER_NET_PARAMS)

        def _infer_net_path(file_path, cfg):
            return file_path or app_utils.newest_trained_net(cfg.training_run.checkpoint_dir)

        def _infer_net_reset(file_path, vals):
            # editing, override btn, revert btn, overrides, key, net state, status, source, net path, *boxes
            try:
                cfg = fields_to_config(*vals)
            except Exception as exc:
                return (gr.skip(),) * 4 + (None, gr.skip(), f"[CONFIG ERROR] {exc}") + (gr.skip(),) * (2 + n_net)
            path = _infer_net_path(file_path, cfg)
            state, status, source, path_text, *vals_out = _infer_net_outputs(path, None, cfg)
            return (False, gr.update(value="Override"), gr.update(interactive=False), None,
                    _infer_net_key(path, cfg), state, status, source, path_text,
                    *[gr.update(value=v, interactive=False) for v in vals_out])

        def _infer_net_key(path, cfg):
            t = cfg.training
            mtime = os.path.getmtime(path) if path and os.path.isfile(path) else None
            return [path, mtime, t.zrange_um, cfg.user.zrange, t.canvas_size_px, t.blob_r, t.blob_sigma]

        def on_infer_tab_select(file_path, seen_key, *vals):
            # reload only when the network or the settings it falls back on changed; that drops overrides
            try:
                cfg = fields_to_config(*vals)
            except Exception:
                return (gr.skip(),) * (9 + n_net)
            if _infer_net_key(_infer_net_path(file_path, cfg), cfg) == seen_key:
                return (gr.skip(),) * (9 + n_net)
            return _infer_net_reset(file_path, vals)

        def on_infer_net_override(editing, net_state, *args):
            # first click unlocks the boxes; second click (now "Apply") applies them and locks again
            boxes, vals = args[:n_net], args[n_net:]
            if net_state is None:
                return (gr.skip(),) * (8 + n_net)
            if not editing:
                return (True, gr.update(value="Apply"), gr.update(interactive=True), gr.skip(), gr.skip(), gr.skip(),
                        gr.skip(), gr.skip(), *[gr.update(interactive=True)] * n_net)
            loaded = net_state["loaded"]
            overrides = {}
            for (k, _, dec), v in zip(INFER_NET_PARAMS, boxes):
                if v is None:
                    continue
                v = int(round(float(v))) if dec == 0 else round(float(v), dec)
                if v != loaded[k]:
                    overrides[k] = v
            state, status, source, path_text, *vals_out = _infer_net_outputs(net_state["path"], overrides, fields_to_config(*vals))
            return (False, gr.update(value="Override"), gr.update(interactive=bool(overrides)), overrides or None,
                    state, status, source, path_text, *[gr.update(value=v, interactive=False) for v in vals_out])

        def on_infer_net_upload(tmp_path, *vals):
            path = _import_net(tmp_path) if tmp_path else ""
            return (path,) + _infer_net_reset(path, vals)

        def on_infer_use_trained(*vals):
            return (None, "") + _infer_net_reset("", vals)

        def on_infer_preview(net_state, preview_frame_index, *vals):
            if net_state is None:
                return None, "Load a network first (section 2)."
            try:
                cfg = fields_to_config(*vals)
                param_dict, inference_dict = cfg.generate_inference_dict(net_state)
            except Exception as exc:
                return None, f"[CONFIG ERROR] {exc}"
            try:
                return app_utils.preview_inference_frame(param_dict, inference_dict, int(preview_frame_index))
            except Exception as exc:
                return None, f"[ERROR] {exc}"

        def on_infer_start(net_state, *vals):
            with _busy_lock:
                if (_infer_run_state["busy"] or _run_state["busy"] or _td_run_state["busy"]
                        or _train_run_state["busy"]):
                    busy_elsewhere = True
                else:
                    _infer_run_state["busy"] = True
                    busy_elsewhere = False
            if busy_elsewhere:
                yield ("[ERROR] Another run (Phase Retrieval, Generate Training Data, or Train Model) "
                       "is already in progress.", gr.skip(), gr.skip(),
                       gr.skip(), gr.skip())
                return
            if net_state is None:
                _infer_run_state["busy"] = False
                yield ("[ERROR] Load a network first (section 2).", gr.skip(), gr.skip(),
                       gr.update(interactive=True), gr.update(interactive=False))
                return
            try:
                cfg = fields_to_config(*vals)
                param_dict, inference_dict = cfg.generate_inference_dict(net_state)
            except Exception as exc:
                _infer_run_state["busy"] = False
                yield (f"[CONFIG ERROR] {exc}", gr.skip(), gr.skip(),
                       gr.update(interactive=True), gr.update(interactive=False))
                return

            q: queue.SimpleQueue = queue.SimpleQueue()
            old_stdout = sys.stdout
            sys.stdout = _StreamToQueue(q)
            done_evt = threading.Event()
            run_error: list = [None]
            result: list = [None]
            live_box: dict = {}
            stop_event = threading.Event()
            _infer_run_state["stop_event"] = stop_event

            def _worker():
                try:
                    result[0] = app_utils.run_inference(param_dict, inference_dict, live_box=live_box, stop_event=stop_event)
                except Exception as exc:
                    q.put(f"\n[EXCEPTION] {exc}\n")
                    run_error[0] = exc
                finally:
                    sys.stdout = old_stdout
                    _infer_run_state["busy"] = False
                    done_evt.set()

            threading.Thread(target=_worker, daemon=True).start()

            log = ""
            last_seen_version = 0
            while True:
                try:
                    chunk = q.get(timeout=0.2)
                    log += chunk
                except queue.Empty:
                    if done_evt.is_set():
                        break

                version = live_box.get("version", 0)
                if version != last_seen_version:
                    last_seen_version = version
                    plot_update = _build_inference_live_figure(live_box)
                else:
                    plot_update = gr.update()  # gr.skip() keeps a Plot blank while the event streams
                stop_btn_update = gr.skip() if stop_event.is_set() else gr.update(interactive=True)
                yield log, plot_update, gr.skip(), gr.update(interactive=False), stop_btn_update

            while not q.empty():
                log += q.get_nowait()

            version = live_box.get("version", 0)
            plot_update = _build_inference_live_figure(live_box) if version != last_seen_version else gr.skip()

            _infer_run_state["stop_event"] = None
            log += "\n\n--- DONE ---" if run_error[0] is None else f"\n\n--- FAILED: {run_error[0]} ---"
            if result[0] is not None:
                r = result[0]
                summary = (f"{r['total_detections']} detection(s) across {r['total_frames']} "
                           f"frame(s) in {r['elapsed_s']:.1f}s"
                           f"{' (stopped early)' if r['stopped_early'] else ''}. "
                           f"CSV: {', '.join(r['csv_files']) if r['csv_files'] else '(none written)'}")
            else:
                summary = gr.skip()
            yield (log, plot_update, summary,
                   gr.update(interactive=True), gr.update(value="Stop", interactive=False))

        def on_infer_stop():
            if _infer_run_state["stop_event"] is not None:
                _infer_run_state["stop_event"].set()
                gr.Info("Stop requested — finishing the current frame and flushing buffered detections.", duration=6)
            return gr.update(value="⏳ Stopping…", interactive=False)

        def on_folder_skip_non_tiffs(file_paths):
            # Gradio's own file_types filter reports skipped files as errors; skip them here with an info note
            if not file_paths:
                return gr.skip()
            tifs = [f for f in file_paths if str(f).lower().endswith((".tif", ".tiff"))]
            skipped = [os.path.basename(f) for f in file_paths if f not in tifs]
            if not skipped or not tifs:
                return gr.skip()
            gr.Info(f"Skipped {len(skipped)} non-TIFF file(s): {', '.join(skipped[:5])}"
                    + (" ..." if len(skipped) > 5 else ""))
            return tifs

        folder_upload.upload(
            fn=on_folder_skip_non_tiffs, inputs=[folder_upload], outputs=[folder_upload],
        ).then(
            fn=scan_folder_handler, inputs=[folder_upload],
            outputs=[u_calib_root_dir, u_offax_files, onaxis_picker, u_offax_coord, scan_status],
        )
        move_onaxis_btn.click(
            fn=move_onaxis_handler, inputs=[onaxis_picker, u_offax_files, u_offax_coord],
            outputs=[u_zstack, u_offax_files, onaxis_picker, u_central, u_offax_coord, scan_status],
        )
        ext_mask_file.upload(fn=_import_starting_mask, inputs=ext_mask_file, outputs=u_ext_mask)
        ext_mask_file.clear(fn=lambda: "", outputs=u_ext_mask)
        modal_yes_btn.click(
            fn=lambda: (gr.update(visible=False), gr.Tabs(selected="calib_folder")),
            outputs=[calib_modal, calib_tabs],
        )
        modal_no_btn.click(
            fn=lambda: (gr.update(visible=False), gr.Tabs(selected="calib_setup")),
            outputs=[calib_modal, calib_tabs],
        )
        raw_file_upload.upload(
            fn=on_raw_file_uploaded, inputs=[raw_file_upload],
            outputs=[raw_stack_state, emitters_state, pending_crop_state,
                     z_slider, z_min_display, z_max_display, z_range_display,
                     raw_image, cropped_image, setup_instruction, setup_status,
                     u_calib_root_dir, u_zstack, u_central, u_offax_files, u_offax_coord,
                     crop_size_input, set_min_btn, set_max_btn],
        )
        z_slider.change(
            fn=on_z_slider_change,
            inputs=[z_slider, raw_stack_state, emitters_state, pending_crop_state],
            outputs=[raw_image],
        )
        set_min_btn.click(
            fn=on_set_min_click,
            inputs=[z_slider, z_max_display, raw_stack_state, pending_crop_state, crop_size_input],
            outputs=[z_min_display, z_max_display, z_range_display, pending_crop_state, cropped_image],
        )
        set_max_btn.click(
            fn=on_set_max_click,
            inputs=[z_slider, z_min_display, raw_stack_state, pending_crop_state, crop_size_input],
            outputs=[z_min_display, z_max_display, z_range_display, pending_crop_state, cropped_image],
        )
        raw_image.select(
            fn=on_raw_image_click,
            inputs=[raw_stack_state, crop_size_input, z_slider, emitters_state, z_min_display, z_max_display],
            outputs=[pending_crop_state, raw_image, cropped_image, setup_status],
        )
        crop_size_input.change(
            fn=on_crop_size_change,
            inputs=[crop_size_input, raw_stack_state, pending_crop_state, z_slider,
                    emitters_state, z_min_display, z_max_display],
            outputs=[pending_crop_state, raw_image, cropped_image],
        )
        confirm_btn.click(
            fn=on_confirm,
            inputs=[pending_crop_state, raw_stack_state, emitters_state, z_slider,
                    u_offax_files, u_offax_coord],
            outputs=[emitters_state, pending_crop_state, raw_image, cropped_image,
                     setup_instruction, setup_status,
                     u_calib_root_dir, u_zstack, u_central, u_offax_files, u_offax_coord,
                     crop_size_input, set_min_btn, set_max_btn],
        )
        clear_btn.click(
            fn=on_clear, inputs=[raw_stack_state, z_slider, emitters_state],
            outputs=[pending_crop_state, raw_image, cropped_image, setup_status],
        )
        restart_btn.click(
            fn=on_restart_all,
            inputs=[raw_stack_state, z_slider],
            outputs=[emitters_state, pending_crop_state, z_min_display, z_max_display, z_range_display,
                     raw_image, cropped_image, setup_instruction, setup_status,
                     u_calib_root_dir, u_zstack, u_central, u_offax_files, u_offax_coord,
                     crop_size_input, set_min_btn, set_max_btn],
        )
        m_dropdown.change(fn=microscope_load_handler, inputs=m_dropdown, outputs=microscope_fields)
        m_save_btn.click(fn=microscope_save_handler, inputs=[m_name] + microscope_fields, outputs=[m_dropdown, m_status])
        run_btn.click(
            fn=run_handler, inputs=[raw_stack_state, emitters_state] + all_fields,
            outputs=[log_out, live_plot, run_btn, stop_btn,
                     results_beads_state, results_dropdown, results_image, results_plot, results_status,
                     live_progress],
        )
        stop_btn.click(fn=stop_handler, outputs=stop_btn)
        results_dropdown.change(
            fn=on_results_bead_select,
            inputs=[results_dropdown, results_beads_state, raw_stack_state, emitters_state],
            outputs=[results_image, results_plot, results_status],
        )
        results_image.select(
            fn=on_results_image_click,
            inputs=[emitters_state, results_beads_state, raw_stack_state],
            outputs=[results_dropdown, results_image, results_plot, results_status],
        )
        td_pr_outs = [td_pr_results_state, td_pr_status] + td_pr_boxes
        td_pr_reset_outs = [td_pr_editing, td_pr_override_btn, td_pr_revert_btn, td_pr_overrides, td_pr_mtime] + td_pr_outs
        td_tab.select(fn=on_td_tab_select, inputs=[td_mask_override, td_pr_overrides, td_pr_mtime],
                      outputs=td_pr_reset_outs)
        infer_net_outs = [infer_net_state, infer_net_status, infer_net_source, infer_checkpoint_path] + infer_net_boxes
        infer_reset_outs = ([infer_net_editing, infer_net_override_btn, infer_net_revert_btn, infer_net_overrides,
                             infer_net_key] + infer_net_outs)
        for btn, j in stage_nav:
            ev = btn.click(fn=lambda j=j: gr.Tabs(selected=stage_ids[j]), outputs=main_tabs)
            if stage_ids[j] == "train":
                ev.then(fn=on_train_load_td, inputs=[train_data_dir], outputs=[train_td_meta_state, train_td_status])
            if stage_ids[j] == "inference":
                ev.then(fn=on_infer_tab_select, inputs=[infer_net_file_path, infer_net_key] + all_fields,
                        outputs=infer_reset_outs)
            if stage_ids[j] == "training_data":
                ev.then(fn=on_td_tab_select, inputs=[td_mask_override, td_pr_overrides, td_pr_mtime],
                        outputs=td_pr_reset_outs)
        td_pr_override_btn.click(fn=on_td_pr_override, inputs=[td_pr_editing, td_mask_override] + td_pr_boxes,
                                 outputs=[td_pr_editing, td_pr_override_btn, td_pr_revert_btn, td_pr_overrides] + td_pr_outs)
        td_pr_revert_btn.click(fn=on_td_pr_revert, inputs=[td_mask_override], outputs=td_pr_reset_outs)
        td_mask_file.upload(
            fn=on_td_mask_upload, inputs=[td_mask_file, td_pr_overrides], outputs=[td_mask_override] + td_pr_outs,
        )
        td_mask_file.clear(
            fn=lambda ov: ("",) + _td_pr_outputs("", ov), inputs=[td_pr_overrides], outputs=[td_mask_override] + td_pr_outs,
        )
        td_exp_data_file.change(
            fn=on_td_exp_file_change, inputs=[td_exp_data_file], outputs=[td_sample_status],
        )
        td_sample_btn.click(
            fn=on_td_sample_frames, inputs=[td_exp_data_file, td_subsample_n, u_central],
            outputs=[td_frame_state, td_square_state, td_frame_image, td_sample_status, td_t_slider,
                     td_real_image, td_samples_image, td_sensor_size],
        )
        td_frame_image.select(
            fn=on_td_frame_click, inputs=[td_frame_state, td_t_slider, td_pr_results_state] + all_fields,
            outputs=[td_square_state, td_seed_state, td_view_state, td_frame_image, td_real_image, td_samples_image,
                     td_sig_min, td_sig_max, td_bg_min, td_bg_max, td_noise_off_min, td_noise_off_max],
        )
        td_refresh_args = dict(
            fn=on_td_refresh,
            inputs=[td_pr_results_state, td_frame_state, td_square_state, td_seed_state, td_view_state] + all_fields,
            outputs=[td_samples_image],
        )

        def on_td_t_change(t, frame_state, square, view, central_json):
            if not frame_state:
                return gr.skip(), gr.skip()
            real = _td_real(frame_state, t, square, view) if square is not None else gr.skip()
            return _render_td_frame(frame_state, t, square, central_json), real

        def on_td_canvas_change(frame_state, square, t, central_json):
            # the picked square is one training frame; a new canvas size needs a new pick
            if not frame_state or square is None:
                return (gr.skip(),) * 4
            gr.Info("Training-frame size changed: click an area on the frame again.")
            return None, _render_td_frame(frame_state, t, None, central_json), None, None

        td_canvas_size.change(fn=on_td_canvas_change, inputs=[td_frame_state, td_square_state, td_t_slider, u_central],
                              outputs=[td_square_state, td_frame_image, td_real_image, td_samples_image])
        td_t_slider.release(fn=on_td_t_change, inputs=[td_t_slider, td_frame_state, td_square_state, td_view_state, u_central],
                            outputs=[td_frame_image, td_real_image])
        u_central.change(fn=on_td_t_change, inputs=[td_t_slider, td_frame_state, td_square_state, td_view_state, u_central],
                         outputs=[td_frame_image, td_real_image])
        # keep min <= max: only a min moved above its max, or a max moved below its min, drags the other along
        def _td_min_released(lo_val, hi_val):
            return lo_val if lo_val > hi_val else gr.skip()

        def _td_max_released(lo_val, hi_val):
            return hi_val if hi_val < lo_val else gr.skip()

        for lo, hi in [(td_sig_min, td_sig_max), (td_bg_min, td_bg_max), (td_density_min, td_density_max), (td_zmin, td_zmax)]:
            lo.release(fn=_td_min_released, inputs=[lo, hi], outputs=[hi]).then(**td_refresh_args)
            hi.release(fn=_td_max_released, inputs=[lo, hi], outputs=[lo]).then(**td_refresh_args)
        td_nfp_training.release(**td_refresh_args)
        td_simulate_btn.click(
            fn=on_td_simulate,
            inputs=[td_pr_results_state, td_out_dir, td_n_ims, td_frame_state, td_sensor_size] + all_fields,
            outputs=[td_log_out, td_simulate_btn, td_stop_btn, td_progress],
        )
        td_stop_btn.click(fn=on_td_stop, outputs=td_stop_btn)
        # Train Model's training-data-folder field auto-populates from Generate Training Data's
        # own output-folder field, so the path doesn't need retyping between tabs — still a plain
        # editable Textbox the user can override by hand at any time.
        td_out_dir.change(fn=lambda v: v, inputs=[td_out_dir], outputs=[train_data_dir])
        train_load_td_btn.click(fn=on_train_load_td, inputs=[train_data_dir], outputs=[train_td_meta_state, train_td_status])
        train_tab.select(fn=on_train_load_td, inputs=[train_data_dir], outputs=[train_td_meta_state, train_td_status])
        train_start_btn.click(
            fn=on_train_start, inputs=[train_td_meta_state] + all_fields,
            outputs=[train_log_out, train_live_plot, train_summary, train_start_btn, train_stop_btn, train_sample_image,
                     train_epoch_bar],
        )
        train_stop_btn.click(fn=on_train_stop, outputs=train_stop_btn)

        # Inference's experimental-data-file field auto-populates from Generate Training
        # Data's own field, so the path doesn't need retyping between tabs -- still a plain
        # editable Textbox the user can override by hand at any time. .input() (user-driven
        # edits only), not .change(), so loading a saved Config -- which sets td_exp_data_file
        # programmatically -- doesn't cascade and clobber a separately-loaded inference value.
        td_exp_data_file.input(fn=lambda v: v, inputs=[td_exp_data_file], outputs=[infer_exp_data_file])
        infer_tab.select(fn=on_infer_tab_select, inputs=[infer_net_file_path, infer_net_key] + all_fields,
                         outputs=infer_reset_outs)
        infer_net_override_btn.click(
            fn=on_infer_net_override, inputs=[infer_net_editing, infer_net_state] + infer_net_boxes + all_fields,
            outputs=[infer_net_editing, infer_net_override_btn, infer_net_revert_btn, infer_net_overrides] + infer_net_outs)
        infer_net_revert_btn.click(fn=lambda fp, *v: _infer_net_reset(fp, v),
                                   inputs=[infer_net_file_path] + all_fields, outputs=infer_reset_outs)
        infer_net_file.upload(fn=on_infer_net_upload, inputs=[infer_net_file] + all_fields,
                              outputs=[infer_net_file_path] + infer_reset_outs)
        infer_net_file.clear(fn=lambda *v: ("",) + _infer_net_reset("", v), inputs=all_fields,
                             outputs=[infer_net_file_path] + infer_reset_outs)
        infer_net_trained_btn.click(fn=on_infer_use_trained, inputs=all_fields,
                                    outputs=[infer_net_file, infer_net_file_path] + infer_reset_outs)
        infer_update_preview_btn.click(
            fn=on_infer_preview, inputs=[infer_net_state, infer_preview_frame_index] + all_fields,
            outputs=[infer_preview_plot, infer_preview_status],
        )
        infer_start_btn.click(
            fn=on_infer_start, inputs=[infer_net_state] + all_fields,
            outputs=[infer_log_out, infer_live_plot, infer_summary, infer_start_btn, infer_stop_btn],
        )
        infer_stop_btn.click(fn=on_infer_stop, outputs=infer_stop_btn)

        demo.load(None, None, None, js=SETUP_CROP_CURSOR_JS)

    demo.queue()
    return demo
