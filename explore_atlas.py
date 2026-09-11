#!/usr/bin/env python3
"""
Waxholm Space Atlas Coronal Explorer — matplotlib-based interactive viewer.

Usage:
    python explore_atlas.py

No OpenGL required. Works with standard matplotlib + nibabel.
"""

from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.patches import Rectangle


PROJECT_ROOT = Path(__file__).resolve().parent
ATLAS_DIR = PROJECT_ROOT / "atlas"

T2S_PATH = ATLAS_DIR / "WHS_SD_rat_T2star_v1.01.nii.gz"
LABELS_PATH = ATLAS_DIR / "WHS_SD_rat_atlas_v4.nii.gz"
LABEL_DESC_PATH = ATLAS_DIR / "WHS_SD_rat_atlas_v4.label"

HISTOLOGY_FOV_MM = (2.53, 3.31)  # H x W in mm
ATLAS_VOX_MM = 0.0390625
CROP_AP_MM = 2.5

BREGMA_R_VOX = 244
BREGMA_S_VOX = 248


def parse_label_file(path):
    labels = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('"')
            if len(parts) < 3:
                continue
            desc = parts[1].strip()
            fields = parts[0].strip().split()
            if len(fields) >= 7:
                idx = int(fields[0])
                r, g, b = int(fields[1]), int(fields[2]), int(fields[3])
                a = float(fields[4])
                labels[idx] = {
                    "name": desc,
                    "color": (r / 255, g / 255, b / 255, a),
                }
    return labels


def extract_label_contours(labels_slice):
    """Extract boundaries between label regions for lightweight overlay."""
    from scipy import ndimage
    gy = np.abs(np.diff(labels_slice.astype(float), axis=0, append=0))
    gx = np.abs(np.diff(labels_slice.astype(float), axis=1, append=0))
    edges = (gy > 0) | (gx > 0)
    return edges


def main():
    print("Loading Waxholm Space Atlas...")
    t2s = nib.load(str(T2S_PATH))
    t2s_data = t2s.get_fdata()
    t2s_affine = t2s.affine
    codes = nib.aff2axcodes(t2s_affine)
    ap_axis = codes.index("A")
    r_axis = codes.index("R")
    s_axis = codes.index("S")

    labels_img = nib.load(str(LABELS_PATH))
    labels_data = labels_img.get_fdata()

    label_dict = parse_label_file(LABEL_DESC_PATH)
    print(f"  {len(label_dict)} regions loaded")
    print(f"  Orientation: {codes}, AP=dim{ap_axis}")
    print(f"  Shape: {t2s_data.shape}")

    # AP range
    ap_offset = float(t2s_affine[ap_axis, 3])
    ap_step = float(abs(t2s_affine[ap_axis, ap_axis]))
    ap_start_idx = 0
    ap_end_idx = t2s_data.shape[ap_axis] - 1
    ap_start_mm = ap_offset
    ap_end_mm = ap_offset + (ap_end_idx) * ap_step

    # Default AP at +2.5 mm
    default_ap_idx = int((CROP_AP_MM - ap_offset) / ap_step)

    # Crop box in voxel space
    half_h = (HISTOLOGY_FOV_MM[0] / 2) / ATLAS_VOX_MM
    half_w = (HISTOLOGY_FOV_MM[1] / 2) / ATLAS_VOX_MM
    s_low = BREGMA_S_VOX - half_h
    s_high = BREGMA_S_VOX + half_h
    r_low = BREGMA_R_VOX - half_w
    r_high = BREGMA_R_VOX + half_w

    # Precompute label contours for default slice
    def get_coronal(ap_idx):
        idx = int(round(ap_idx))
        idx = max(0, min(t2s_data.shape[ap_axis] - 1, idx))
        if ap_axis == 0:
            t2s_slice = t2s_data[idx, :, :]
            lbl_slice = labels_data[idx, :, :]
        elif ap_axis == 1:
            t2s_slice = t2s_data[:, idx, :]
            lbl_slice = labels_data[:, idx, :]
        else:
            t2s_slice = t2s_data[:, :, idx]
            lbl_slice = labels_data[:, :, idx]
        # Transpose to S rows, R cols
        return t2s_slice.T, lbl_slice.T

    def get_axial(s_idx):
        idx = int(round(s_idx))
        idx = max(0, min(t2s_data.shape[s_axis] - 1, idx))
        return t2s_data[:, :, idx]

    def get_sagittal(r_idx):
        idx = int(round(r_idx))
        idx = max(0, min(t2s_data.shape[r_axis] - 1, idx))
        return t2s_data[idx, :, :]

    # Mid-S and Mid-R for reference views
    mid_s = t2s_data.shape[s_axis] // 2
    mid_r = t2s_data.shape[r_axis] // 2

    # Build the figure
    fig = plt.figure("Waxholm Space Rat Brain Atlas — Coronal Explorer", figsize=(16, 9))
    fig.patch.set_facecolor('0.1')

    # Main coronal view
    ax_main = fig.add_axes([0.05, 0.15, 0.65, 0.80])
    ax_main.set_facecolor('0.05')

    # Slider
    ax_slider = fig.add_axes([0.05, 0.05, 0.65, 0.04])
    ap_slider = Slider(
        ax=ax_slider,
        label="AP Position (mm from Bregma)",
        valmin=ap_start_mm,
        valmax=ap_end_mm,
        valinit=CROP_AP_MM,
        valfmt="%+.2f mm",
        color="steelblue",
    )

    # Axial reference
    ax_axial = fig.add_axes([0.73, 0.55, 0.25, 0.40])
    ax_axial.set_facecolor('0.05')
    ax_axial.set_title("Axial (mid-S)", color='white', fontsize=9)

    # Sagittal reference
    ax_sag = fig.add_axes([0.73, 0.08, 0.25, 0.40])
    ax_sag.set_facecolor('0.05')
    ax_sag.set_title("Sagittal (mid-R)", color='white', fontsize=9)

    # Info text
    ax_info = fig.add_axes([0.05, 0.10, 0.65, 0.04])
    ax_info.axis('off')
    info_text = ax_info.text(0.5, 0.5, "", transform=ax_info.transAxes,
                              ha='center', va='center', color='lime',
                              fontfamily='monospace', fontsize=11)

    # Reference views
    ax_axial = fig.add_axes([0.73, 0.55, 0.25, 0.40])
    t2s_init, lbl_init = get_coronal(default_ap_idx)
    lbl_edges = extract_label_contours(lbl_init)

    # Normalize T2* for display
    lo, hi = np.percentile(t2s_init, 1), np.percentile(t2s_init, 99.9)
    t2s_disp = np.clip((t2s_init - lo) / (hi - lo), 0, 1)

    # RGB overlay: T2* grayscale + label edges in color
    t2s_rgb = np.stack([t2s_disp, t2s_disp, t2s_disp], axis=-1)

    # Build label color overlay (semi-transparent on edges)
    label_rgb = np.zeros_like(t2s_rgb)
    for lid, info in label_dict.items():
        if lid == 0:
            continue
        mask = lbl_init == lid
        if not np.any(mask):
            continue
        c = info["color"]
        edge_mask = mask & lbl_edges
        label_rgb[edge_mask, 0] = c[0]
        label_rgb[edge_mask, 1] = c[1]
        label_rgb[edge_mask, 2] = c[2]

    alpha = 0.5
    composite = t2s_rgb * (1 - alpha) + label_rgb * alpha

    im_main = ax_main.imshow(composite, aspect='equal', origin='upper')
    ax_main.set_xlabel("R (Right-Left)", color='white')
    ax_main.set_ylabel("S (Superior-Inferior)", color='white')
    ax_main.tick_params(colors='white')

    # Crop box rectangle
    crop_rect = Rectangle(
        (r_low, s_low), r_high - r_low, s_high - s_low,
        linewidth=2, edgecolor='lime', facecolor='none', linestyle='--'
    )
    ax_main.add_patch(crop_rect)

    # Vertical line marker for current AP in reference views
    axial_ref = ax_axial.imshow(
        np.clip((get_axial(mid_s) - np.percentile(get_axial(mid_s), 1)) /
                (np.percentile(get_axial(mid_s), 99.9) - np.percentile(get_axial(mid_s), 1) + 1e-8), 0, 1),
        cmap='gray', aspect='equal', origin='upper'
    )
    ap_line_axial = ax_axial.axvline(x=default_ap_idx, color='red', linewidth=1.5, alpha=0.8)
    ax_axial.tick_params(colors='white', labelsize=7)

    sag_ref = ax_sag.imshow(
        np.clip((get_sagittal(mid_r) - np.percentile(get_sagittal(mid_r), 1)) /
                (np.percentile(get_sagittal(mid_r), 99.9) - np.percentile(get_sagittal(mid_r), 1) + 1e-8), 0, 1),
        cmap='gray', aspect='equal', origin='upper'
    )
    ax_sag.tick_params(colors='white', labelsize=7)

    ax_main.set_title(f"Coronal view — AP: +{CROP_AP_MM:.2f} mm (slider to explore)",
                       color='white', fontsize=12)

    # Click handler for region info
    def on_click(event):
        if event.inaxes != ax_main:
            return
        if event.xdata is None or event.ydata is None:
            return
        r = int(round(event.ydata))
        c = int(round(event.xdata))
        if 0 <= r < lbl_init.shape[0] and 0 <= c < lbl_init.shape[1]:
            lid = lbl_init[r, c]
            if lid in label_dict and lid != 0:
                name = label_dict[lid]["name"]
                info_text.set_text(f"Region {lid}: {name}  |  voxel ({r}, {c})  |  S={r*ATLAS_VOX_MM:.2f}mm R={c*ATLAS_VOX_MM:.2f}mm")
            else:
                ap = ap_slider.val
                info_text.set_text(f"AP: {ap:+.2f}mm  |  voxel ({r}, {c})  |  (background)")
            fig.canvas.draw_idle()

    # Slider update
    def on_slider(val):
        ap_idx = int((val - ap_offset) / ap_step)
        ap_idx = max(0, min(t2s_data.shape[ap_axis] - 1, ap_idx))

        t2_s, lbl_s = get_coronal(ap_idx)
        lbl_e = extract_label_contours(lbl_s)

        lo2, hi2 = np.percentile(t2_s, 1), np.percentile(t2_s, 99.9)
        t2s_d = np.clip((t2_s - lo2) / (hi2 - lo2 + 1e-8), 0, 1)
        t2s_r = np.stack([t2s_d, t2s_d, t2s_d], axis=-1)

        lbl_r = np.zeros_like(t2s_r)
        for lid, info in label_dict.items():
            if lid == 0:
                continue
            m = lbl_s == lid
            if not np.any(m):
                continue
            c = info["color"]
            em = m & lbl_e
            lbl_r[em, 0] = c[0]
            lbl_r[em, 1] = c[1]
            lbl_r[em, 2] = c[2]

        comp = t2s_r * (1 - alpha) + lbl_r * alpha
        im_main.set_data(comp)
        ax_main.set_title(f"Coronal view — AP: {val:+.2f} mm",
                           color='white', fontsize=12)

        # Update axial marker
        if ap_axis == 1:
            ap_line_axial.set_xdata([ap_idx, ap_idx])
        else:
            ap_line_axial.set_ydata([ap_idx, ap_idx])

        info_text.set_text(f"AP: {val:+.2f}mm  |  223 regions loaded  |  click tissue for region name")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', on_click)
    ap_slider.on_changed(on_slider)

    # Keyboard shortcuts
    def on_key(event):
        if event.key == 'c':
            ap_slider.set_val(CROP_AP_MM)
        elif event.key == 'left':
            ap_slider.set_val(ap_slider.val - ap_step)
        elif event.key == 'right':
            ap_slider.set_val(ap_slider.val + ap_step)
        elif event.key == 'up':
            ap_slider.set_val(ap_slider.val + ap_step * 10)
        elif event.key == 'down':
            ap_slider.set_val(ap_slider.val - ap_step * 10)

    fig.canvas.mpl_connect('key_press_event', on_key)

    ax_main.text(0.02, 0.98,
                 "keys: ← → fine AP  |  ↑ ↓ coarse AP  |  c = jump to +2.5mm  |  click = region name",
                 transform=ax_main.transAxes, color='white', fontsize=8,
                 verticalalignment='top', fontfamily='monospace')

    print("\n" + "=" * 50)
    print("Atlas Explorer Ready")
    print("=" * 50)
    print("  Left/Right arrows: step through AP (±39 µm)")
    print("  Up/Down arrows:    jump AP (±390 µm)")
    print("  'c' key:           jump to +2.5 mm (histology position)")
    print("  Click on tissue:   see region name at bottom")
    print("  Green box:          histology FOV crop window")
    print("  Red line (axial):   current AP position marker")
    print("  Close window to exit")

    plt.show()


if __name__ == "__main__":
    # Force matplotlib to use the slider alpha on redraw
    main()
