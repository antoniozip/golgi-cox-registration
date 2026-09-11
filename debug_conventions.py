"""Zoom into the scale=1.08 dense mismatch pixel by pixel."""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
import sys
sys.path.insert(0, ".")
from pipeline_v4 import transform_image, rigid_to_sitk_sampling, WORKING_PIXEL_SIZE_MM as PX

def to_sitk(arr):
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing((PX, PX))
    return im

def sitk_resample(arr, T):
    ref = to_sitk(np.zeros(arr.shape, dtype=np.float32))
    return sitk.GetArrayFromImage(sitk.Resample(to_sitk(arr), ref, T))

shape = (160, 200)
rng = np.random.default_rng(3)
smooth = ndimage.gaussian_filter(rng.random(shape).astype(np.float32), 6.0)

sc = 1.08
A = transform_image(smooth, 0.0, sc, 0.0, 0.0, shape)
T = rigid_to_sitk_sampling(0.0, sc, 0.0, 0.0, shape)
B = sitk_resample(smooth, T)
D = np.abs(A - B)

print(f"max|A-B| = {D.max():.4g}, at {np.unravel_index(np.argmax(D), D.shape)}")
i, j = np.unravel_index(np.argmax(D), D.shape)
print(f"A[{i},{j}] = {A[i,j]:.4f}   B[{i},{j}] = {B[i,j]:.4f}")

# how many pixels differ meaningfully?
for thr in [0.01, 0.05, 0.1, 0.3]:
    print(f"  frac |A-B| > {thr}: {np.mean(D > thr):.5f}")

# where?
idx = np.argwhere(D > 0.1)
if len(idx):
    print(f"  differing pixels: rows {idx[:,0].min()}..{idx[:,0].max()}, "
          f"cols {idx[:,1].min()}..{idx[:,1].max()}, n={len(idx)}")

# are they at the frame border band?
cp = np.array(shape) / 2.0 - 0.5
dist_from_center = np.abs(idx - cp).max(axis=1) if len(idx) else np.array([])
print(f"  dist from center of differing px: "
      f"{dist_from_center.min():.1f}..{dist_from_center.max():.1f} "
      f"(frame edge dist = {cp.min():.1f})")

# manual bilinear comparison at the worst pixel: source coord under scipy map
src = sc * (np.array([i, j]) - cp) + cp
print(f"\nscipy source coord at ({i},{j}): {src}")
print(f"sitk TransformPoint: {T.TransformPoint((j*PX, i*PX))}")
print(f"sitk source in px: {np.array(T.TransformPoint((j*PX, i*PX))) / PX[::-1]}")

# bilinear value from scipy's map vs sitk's map
def bilinear(img, r, c):
    r0, c0 = int(np.floor(r)), int(np.floor(c))
    fr, fc = r - r0, c - c0
    return (img[r0, c0] * (1-fr) * (1-fc) + img[r0+1, c0] * fr * (1-fc) +
            img[r0, c0+1] * (1-fr) * fc + img[r0+1, c0+1] * fr * fc)

print(f"bilinear at scipy src: {bilinear(smooth, src[0], src[1]):.4f}")
