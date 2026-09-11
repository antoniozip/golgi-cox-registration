"""Probe stage4 geometry with real pipeline pieces for s000."""
import numpy as np
import SimpleITK as sitk
import nibabel as nib
import sys
sys.path.insert(0, ".")
import pipeline_v4 as pv4
from pipeline import (load_atlas_volume, load_brainmask, load_histology_data,
                      calibrate_roi_position_2d, voxel_to_world)

cfg = pv4.load_config()
t2s_data, t2s_affine = pv4.load_atlas_volume(pv4.ATLAS_DIR / pv4.T2S_FILENAME)
brainmask_data = load_brainmask()
labels_data, labels_affine = pv4.load_atlas_volume(pv4.ATLAS_DIR / pv4.LABELS_FILENAME)
codes = nib.aff2axcodes(t2s_affine)
ap_axis = codes.index("A")
atlas_shape_SR = (t2s_data.shape[codes.index("S")], t2s_data.shape[codes.index("R")])

histo_all = load_histology_data()
hd = histo_all[0]
cals = [calibrate_roi_position_2d(h["image"], t2s_data, t2s_affine, brainmask_data,
         ap_axis=ap_axis, target_ap_mm=2.5) for h in histo_all]
valid = [c for c in cals if c["calibration_method"] != "fallback"]
center_R = float(np.median([c["center_R_mm"] for c in valid]))
center_S = float(np.median([c["center_S_mm"] for c in valid]))

k = 3
hf = pv4.histology_frame(hd, k, cfg)
hf["fov_rc_mm"] = (hf["shape"][0] * pv4.WORKING_PIXEL_SIZE_MM,
                   hf["shape"][1] * pv4.WORKING_PIXEL_SIZE_MM)
prior = pv4.ap_prior_mm(hd["name"], cfg)
ap_vox = pv4.ap_mm_to_voxel(prior, t2s_affine, ap_axis, t2s_data.shape[ap_axis])
ff = pv4.fixed_frame_features(t2s_data, t2s_affine, brainmask_data, ap_vox,
                              ap_axis, k, center_R, center_S, hf, cfg)

print("origin_RS:", ff["origin_RS"])
A_vox3, b3 = pv4.rotframe_voxel_affine(atlas_shape_SR, k, t2s_affine, ap_axis, ap_vox)
print("A_vox3 (R,S rows of world):\n", np.round(A_vox3, 4))
print("b3 (R,S from b3):", b3[codes.index("R")], b3[codes.index("S")])

# sanity: rotated voxel at the ROI center should map to world center
# ROI center in orig voxel coords:
cw = np.zeros(3); cw[codes.index("R")] = center_R; cw[codes.index("S")] = center_S
cv = np.rint(np.linalg.inv(t2s_affine) @ np.array([*cw, 1.0]))[:3]
ro, co = int(cv[codes.index("S")]), int(cv[codes.index("R")])
rr, cc = pv4.orig_pt_to_rot_pt((ro, co), atlas_shape_SR, k)
w = pv4.world_of_rotvox((rr, cc), atlas_shape_SR, k, t2s_affine, ap_axis, ap_vox)
print(f"ROI center orig vox (S={ro},R={co}) -> rot ({rr},{cc}) -> world "
      f"R={w[codes.index('R')]:.3f} S={w[codes.index('S')]:.3f} "
      f"(expect ~{center_R}, {center_S})")

# label slice bbox in rotated frame
ls = pv4.extract_label_slice(labels_data, ap_vox, ap_axis)
ls_k = pv4.rotate_k(ls, k)
nzc = np.argwhere(ls_k > 0)
print("rotated label slice nonzero extent rows", nzc[:,0].min(), nzc[:,0].max(),
      "cols", nzc[:,1].min(), nzc[:,1].max(), "of", ls_k.shape)

# now probe the X map at hist center
H, W = hf["shape"]
q = ((H-1)/2*pv4.WORKING_PIXEL_SIZE_MM, (W-1)/2*pv4.WORKING_PIXEL_SIZE_MM)
A2 = np.array([A_vox3[codes.index("R")], A_vox3[codes.index("S")]])
A2inv = np.linalg.inv(A2)
o = np.array(ff["origin_RS"]); b = np.array([b3[codes.index("R")], b3[codes.index("S")]])
Maff = pv4.ATLAS_PIXEL_SIZE_MM * A2inv
taff = Maff @ (o - b)
print("Maff:\n", np.round(Maff, 4)); print("taff:", np.round(taff, 3))
manual = Maff @ np.array([0.0, 0.0]) + taff   # Cinv = identity at center (T1 has small tx/ty though)
print("manual label-phys at center (ignoring Cinv):", np.round(manual, 2))
print("label image extent (phys mm):", ls_k.shape[0]*pv4.ATLAS_PIXEL_SIZE_MM,
      ls_k.shape[1]*pv4.ATLAS_PIXEL_SIZE_MM)
