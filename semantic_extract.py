#!/usr/bin/env python3
"""Graphify semantic extraction (in-process, no API).

Grounded in: PLAN.md, PLAN_v2.md, PLAN_v3.md, STRATEGIC_PLAN.md,
BUGS_AND_FIXES.md, README.md, config_v4.yaml (all read in full) plus the
thread's own verified findings (probe results, QA renders). Image nodes cover
only artifacts whose content was directly established in this thread.
Token cost is 0 by construction: no LLM API was called.
"""
import json
from pathlib import Path

N, E, H = [], [], []

def node(id_, label, ftype, src, loc=None):
    N.append({"id": id_, "label": label, "file_type": ftype, "source_file": src,
              "source_location": loc, "source_url": None, "captured_at": None,
              "author": None, "contributor": None})

def edge(s, t, rel, conf, score, src, loc=None):
    E.append({"source": s, "target": t, "relation": rel, "confidence": conf,
              "confidence_score": score, "source_file": src, "source_location": loc,
              "weight": 1.0})

R = "golgi_cox_registration_"

# ── Documents ────────────────────────────────────────────────────────────
node("plan_golgi_waxholm_registration", "Golgi-Cox to Waxholm registration (project goal)", "document", "PLAN.md")
node("plan_strategy_a_volume_reconstruction", "Strategy A: 3D volume reconstruction then atlas registration", "rationale", "PLAN.md", "§3.1")
node("plan_strategy_b_slice_to_volume", "Strategy B: direct 2D slice-to-volume registration", "rationale", "PLAN.md", "§3.2")
node("plan_modality_transfer_cyclegan", "CycleGAN modality transfer (proposed, never implemented)", "rationale", "PLAN.md", "§2.3")
node("plan_unet_slice_segmentation", "U-Net segmentation of contours/ventricles (proposed)", "rationale", "PLAN.md", "§3.2")
node("plan_mind_metric", "MIND descriptor for multi-modal registration", "rationale", "PLAN.md", "§4")
node("plan_validation_landmarks", "Landmark-based TRE validation", "rationale", "PLAN.md", "§6")
node("plan_v2_pyramid_workflow", "Compute-transform-apply DVF pyramid workflow", "rationale", "PLAN_v2.md", "§5")
node("plan_v2_pseudo_nissl", "Pseudo-Nissl from Golgi background texture", "rationale", "PLAN_v2.md", "§2.2")
node("plan_v2_target_tre", "Target registration error < 50 um", "rationale", "PLAN_v2.md", "§6")
node("plan_v3_scoped_data", "v3 scoping: 6 ROI slices, 2050x1566, nominal 1.6141 um/px, AP +2.5 mm (later proven wrong)", "rationale", "PLAN_v3.md", "Data Summary")
node("plan_v3_four_layer_masking", "4-layer tissue masking (binary, holes, edge confidence, saliency)", "rationale", "PLAN_v3.md", "§1")
node("strategic_modality_bridge", "Histology-to-histology bridge concept for the modality gap", "rationale", "STRATEGIC_PLAN.md", "Executive Answer")
node("strategic_paxinos_watson_rejected", "Paxinos & Watson rejected: commercial, no digital volume", "rationale", "STRATEGIC_PLAN.md", "§1")
node("strategic_quicknii", "QuickNII semi-manual landmark anchoring fallback", "rationale", "STRATEGIC_PLAN.md", "§2 Alternative A")
node("strategic_antspy_unlock", "ANTsPy unlocked by scipy downgrade to 1.15.3", "rationale", "STRATEGIC_PLAN.md", "§4")
node("bugs_64x84_downsample", "BUG 1: histology downsampled to 64x84 px for affine registration", "rationale", "BUGS_AND_FIXES.md")
node("bugs_unused_features", "BUG 2: MIND/NGF features computed but never used", "rationale", "BUGS_AND_FIXES.md")
node("bugs_similarity2d", "BUG 3: Similarity2DTransform (4 DOF) instead of affine", "rationale", "BUGS_AND_FIXES.md")
node("bugs_elastic_grid_full_brain", "BUG 4: B-spline grid spread over full atlas slice", "rationale", "BUGS_AND_FIXES.md")
node("bugs_premature_convergence", "BUG 5: elastic optimizer converges in 4-5 iterations", "rationale", "BUGS_AND_FIXES.md")
node("bugs_s003_degenerate", "BUG 6: s003 degenerate affine (1 iteration, MI = 0)", "rationale", "BUGS_AND_FIXES.md")
node("bugs_weight_binarized", "BUG 7: continuous weight map binarized at 0.1", "rationale", "BUGS_AND_FIXES.md")
node("bugs_ap_nmi_noise", "BUG 9: AP matching at raw-NMI noise level", "rationale", "BUGS_AND_FIXES.md")
node("bugs_calib_first_slice", "BUG 10: ROI calibration uses only the first slice", "rationale", "BUGS_AND_FIXES.md")
node("readme_v4_pipeline", "pipeline_v4: priors + bounded optimization + acceptance gates", "document", "README.md")
node("readme_orientation_constant", "Orientation is a discrete config constant (90 deg x k), not a DOF", "rationale", "README.md")
node("readme_ap_prior", "AP position from section-order prior with bounded refinement", "rationale", "README.md")
node("readme_acceptance_gates", "Bounded search with acceptance gates; best-so-far wins", "rationale", "README.md")
node("readme_jacobian_guard", "Jacobian clamping guards elastic stage against folding", "rationale", "README.md")
node("readme_pixel_calibration", "Pixel size measured at runtime by area conservation", "rationale", "README.md", "Pixel-size calibration")
node("readme_nominal_pixel_bug", "Nominal 1.6141 um/px ~3.9x too small -> magnified-atlas failure", "rationale", "README.md", "Pixel-size calibration")
node("config_v4", "config_v4.yaml: single tuning surface for pipeline_v4", "document", "config_v4.yaml")
node("env_golgi_reg", "environment.yml: Python 3.13, SimpleITK 2.5.2, ANTsPy 0.6.1", "document", "environment.yml")
node("transforms_affine_dumps", "v1 affine transform parameter dumps (6 files, mechanical)", "document", "transforms/3_MIA_vetrino3_s000_affine.txt")
node("transforms_bspline_dumps", "v1 B-spline transform parameter dumps (6 files, mechanical)", "document", "transforms/elastic/3_MIA_vetrino3_s000_bspline.txt")

# ── Thread-established findings (grounded, not invented) ────────────────
node("disc_ap_prior_wrong", "Unrestricted NMI AP scan: s000 peaks at -1.3 mm, old +2.5 prior sat in a trough; hindlimb S1 unreachable", "rationale", "probe_ap_scan.py")
node("disc_blackout_ring", "s000 contour traced an exterior total-black scanner ring; tissue redefined as mid-gray class (low_cut..bright_cut)", "rationale", "slice_detection.py")
node("disc_bright_margin", "Bright mountant margin (~20% of old mask) excluded via speckle-texture annexation", "rationale", "slice_detection.py")
node("disc_frame_bridge", "Closing fused section to saturated frame-edge line, faking clipped=TBLR; broken by post-close saturated cut", "rationale", "slice_detection.py")
node("disc_scale_anchor", "Stage-1 scale anchored to area-conservation estimate (+/-12% band); NMI alone texture-locked to 1.32 vs geometric 0.94", "rationale", "pipeline_v4.py")
node("disc_ellipse_completion", "Clipped sections contribute ellipse-completed area to pixel calibration (6/6 valid)", "rationale", "pipeline_v4.py")
node("disc_final_calibration", "Final calibration 8.257 um/px after mid-gray fix; AP band -1.37..-2.05 mm, all elastic", "rationale", "pipeline_v4.py")
node("disc_bilateral_symmetry", "Bilateral-symmetry metric vs independently estimated midline as registration check", "rationale", "extract_s1.py")

# ── Images (only QA artifacts established in this thread) ───────────────
node("img_overlay_summary_all", "Final registration gallery: tissue Dice 0.76-0.95 across 6 slices", "image", "v4/qa/overlay_summary_all.png")
node("img_s1_summary_strip", "S1 extraction summary strip, hindlimb highlighted in bold red", "image", "v4/qa/s1_check/s1_summary_strip.png")
node("img_s000_s1_check", "s000 S1 check: hindlimb/barrel-field anatomy at AP -1.37, symmetric to 0.12 mm", "image", "v4/qa/s1_check/3_MIA_vetrino3_s000_s1_check.png")
node("img_s005_s1_check", "s005 S1 check: known in-plane residual, asymmetry up to 2.7 mm", "image", "v4/qa/s1_check/3_MIA_vetrino3_s005_s1_check.png")
node("img_detect_qa", "Slice-detection QA montages (masks_v2/qa): contours vs adaptive cuts", "image", "masks_v2/qa/3_MIA_vetrino3_s000_detect_qa.png")
node("img_rim_qa", "Rim close-ups (v4/qa/rim_qa) that exposed the bright-margin bug", "image", "v4/qa/rim_qa/rim_qa.html")

# ── Edges: docs → code (EXTRACTED = explicitly cited in source) ─────────
CG = "golgi_cox_registration_"
edge("readme_v4_pipeline", "pipeline_v4_py", "references", "EXTRACTED", 1.0, "README.md")
edge("readme_orientation_constant", CG+"pipeline_v4_stage0_orientation", "rationale_for", "EXTRACTED", 1.0, "README.md")
edge("readme_ap_prior", CG+"pipeline_v4_ap_prior_mm", "rationale_for", "EXTRACTED", 1.0, "README.md")
edge("readme_acceptance_gates", CG+"pipeline_v4_register_slice", "rationale_for", "EXTRACTED", 1.0, "README.md")
edge("readme_jacobian_guard", CG+"pipeline_v4_stage3_elastic", "rationale_for", "EXTRACTED", 1.0, "README.md")
edge("readme_pixel_calibration", CG+"pipeline_v4_calibrate_pixel_size", "rationale_for", "EXTRACTED", 1.0, "README.md")
edge("readme_nominal_pixel_bug", CG+"pipeline_v4_calibrate_pixel_size", "references", "EXTRACTED", 1.0, "README.md")
edge("config_v4", CG+"pipeline_v4_load_config", "references", "EXTRACTED", 1.0, "config_v4.yaml")
edge("plan_golgi_waxholm_registration", "readme_v4_pipeline", "conceptually_related_to", "INFERRED", 0.95, "PLAN.md")
edge("plan_strategy_a_volume_reconstruction", "plan_golgi_waxholm_registration", "rationale_for", "EXTRACTED", 1.0, "PLAN.md")
edge("plan_strategy_b_slice_to_volume", "plan_golgi_waxholm_registration", "rationale_for", "EXTRACTED", 1.0, "PLAN.md")
edge("plan_strategy_b_slice_to_volume", CG+"pipeline_v4_register_slice", "references", "INFERRED", 0.85, "PLAN.md")
edge("plan_modality_transfer_cyclegan", "plan_golgi_waxholm_registration", "rationale_for", "EXTRACTED", 1.0, "PLAN.md")
edge("plan_unet_slice_segmentation", "plan_golgi_waxholm_registration", "rationale_for", "EXTRACTED", 1.0, "PLAN.md")
edge("plan_mind_metric", CG+"pipeline__compute_mind_2d", "rationale_for", "EXTRACTED", 1.0, "PLAN.md")
edge("plan_validation_landmarks", "plan_v2_target_tre", "conceptually_related_to", "INFERRED", 0.85, "PLAN.md")
edge("plan_v2_pseudo_nissl", CG+"pipeline_v3_extract_pseudo_nissl", "rationale_for", "EXTRACTED", 1.0, "PLAN_v2.md")
edge("plan_v2_pyramid_workflow", CG+"pipeline_v2_resize_to_working", "rationale_for", "EXTRACTED", 1.0, "PLAN_v2.md")
edge("plan_v3_four_layer_masking", CG+"pipeline_mask_layer1_binary", "rationale_for", "EXTRACTED", 1.0, "PLAN_v3.md")
edge("plan_v3_four_layer_masking", CG+"pipeline_mask_layer2_holes", "rationale_for", "EXTRACTED", 1.0, "PLAN_v3.md")
edge("plan_v3_four_layer_masking", CG+"pipeline_mask_layer3_edge_confidence", "rationale_for", "EXTRACTED", 1.0, "PLAN_v3.md")
edge("plan_v3_four_layer_masking", CG+"pipeline_mask_layer4_saliency", "rationale_for", "EXTRACTED", 1.0, "PLAN_v3.md")
edge("plan_v3_four_layer_masking", CG+"pipeline_combine_weight_map", "rationale_for", "EXTRACTED", 1.0, "PLAN_v3.md")
edge("plan_v3_scoped_data", CG+"pipeline_v3_run_phase3_v3", "references", "EXTRACTED", 1.0, "PLAN_v3.md")
edge("strategic_modality_bridge", CG+"pipeline_v3_extract_pseudo_nissl", "rationale_for", "INFERRED", 0.85, "STRATEGIC_PLAN.md")
edge("strategic_modality_bridge", "strategic_paxinos_watson_rejected", "conceptually_related_to", "EXTRACTED", 1.0, "STRATEGIC_PLAN.md")
edge("strategic_modality_bridge", "strategic_quicknii", "conceptually_related_to", "EXTRACTED", 1.0, "STRATEGIC_PLAN.md")
edge("strategic_antspy_unlock", CG+"pipeline_v3_ants_syn_registration", "references", "EXTRACTED", 1.0, "STRATEGIC_PLAN.md")
edge("env_golgi_reg", CG+"pipeline_v3_ants_syn_registration", "references", "INFERRED", 0.95, "environment.yml")
edge("bugs_64x84_downsample", CG+"pipeline_affine_registration_2d", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_64x84_downsample", CG+"pipeline_v2_affine_registration_2d_v2", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_unused_features", CG+"pipeline_precompute_features", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_unused_features", CG+"pipeline_affine_registration_2d", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_similarity2d", CG+"pipeline_affine_registration_2d", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_elastic_grid_full_brain", CG+"pipeline_elastic_registration_bspline", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_elastic_grid_full_brain", CG+"pipeline_run_phase4", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_premature_convergence", CG+"pipeline_elastic_registration_bspline", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_s003_degenerate", CG+"pipeline_affine_registration_2d", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_weight_binarized", CG+"pipeline_affine_registration_2d", "references", 1.0, 1.0, "BUGS_AND_FIXES.md") if False else edge("bugs_weight_binarized", CG+"pipeline_affine_registration_2d", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_ap_nmi_noise", CG+"pipeline_ap_slice_matching", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_calib_first_slice", CG+"pipeline_run_phase3", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("bugs_calib_first_slice", CG+"pipeline_calibrate_roi_position_2d", "references", "EXTRACTED", 1.0, "BUGS_AND_FIXES.md")
edge("transforms_affine_dumps", CG+"pipeline_sitk_affine_to_rigid_params", "references", "INFERRED", 0.85, "transforms/")
edge("transforms_bspline_dumps", CG+"pipeline_elastic_registration_bspline", "references", "INFERRED", 0.85, "transforms/")

# Thread findings → code/config
edge("disc_ap_prior_wrong", CG+"pipeline_v4_ap_prior_mm", "rationale_for", "EXTRACTED", 1.0, "probe_ap_scan.py")
edge("disc_ap_prior_wrong", "config_v4", "references", "EXTRACTED", 1.0, "config_v4.yaml", "ap_prior.first_slice_ap_mm")
edge("disc_blackout_ring", CG+"slice_detection_find_bright_cut", "rationale_for", "EXTRACTED", 1.0, "slice_detection.py")
edge("disc_blackout_ring", CG+"slice_detection_detect_slice", "rationale_for", "EXTRACTED", 1.0, "slice_detection.py")
edge("disc_bright_margin", CG+"slice_detection_detect_slice", "rationale_for", "EXTRACTED", 1.0, "slice_detection.py")
edge("disc_frame_bridge", CG+"slice_detection_drop_thin_frame_components", "rationale_for", "EXTRACTED", 1.0, "slice_detection.py")
edge("disc_scale_anchor", CG+"pipeline_v4_stage1_rigid", "rationale_for", "EXTRACTED", 1.0, "pipeline_v4.py")
edge("disc_ellipse_completion", CG+"slice_detection_ellipse_area_px", "rationale_for", "EXTRACTED", 1.0, "pipeline_v4.py")
edge("disc_ellipse_completion", CG+"pipeline_v4_calibrate_pixel_size", "rationale_for", "EXTRACTED", 1.0, "pipeline_v4.py")
edge("disc_final_calibration", "readme_pixel_calibration", "conceptually_related_to", "INFERRED", 0.85, "pipeline_v4.py")
edge("disc_bilateral_symmetry", CG+"extract_s1_hemi_symmetry", "rationale_for", "EXTRACTED", 1.0, "extract_s1.py")
edge("disc_bilateral_symmetry", CG+"extract_s1_tissue_midline_row", "rationale_for", "EXTRACTED", 1.0, "extract_s1.py")
edge("bugs_ap_nmi_noise", "disc_ap_prior_wrong", "conceptually_related_to", "INFERRED", 0.85, "BUGS_AND_FIXES.md")

# Images → generators (explicitly produced by this thread)
edge("img_overlay_summary_all", CG+"make_overlay_render", "references", "EXTRACTED", 1.0, "make_overlay.py")
edge("img_overlay_summary_all", CG+"make_overlay_verify_chains", "references", "EXTRACTED", 1.0, "make_overlay.py")
edge("img_s1_summary_strip", CG+"extract_s1_main", "references", "EXTRACTED", 1.0, "extract_s1.py")
edge("img_s000_s1_check", CG+"extract_s1_process", "references", "EXTRACTED", 1.0, "extract_s1.py")
edge("img_s005_s1_check", CG+"extract_s1_process", "references", "EXTRACTED", 1.0, "extract_s1.py")
edge("img_detect_qa", CG+"slice_detection_save_outputs", "references", "EXTRACTED", 1.0, "slice_detection.py")
edge("img_rim_qa", CG+"render_rim_qa_contour_overlay", "references", "EXTRACTED", 1.0, "render_rim_qa.py")
edge("img_detect_qa", "disc_blackout_ring", "references", "EXTRACTED", 1.0, "slice_detection.py")
edge("img_s005_s1_check", "disc_bilateral_symmetry", "references", "EXTRACTED", 1.0, "extract_s1.py")

# Cross-version semantic similarity (same problem, different solutions)
for a, b in [("golgi_cox_registration_pipeline_ap_slice_matching", "golgi_cox_registration_pipeline_v2_ap_slice_matching_v2"),
             ("golgi_cox_registration_pipeline_affine_registration_2d", "golgi_cox_registration_pipeline_v2_affine_registration_2d_v2"),
             ("golgi_cox_registration_pipeline_elastic_registration_bspline", "golgi_cox_registration_pipeline_v2_elastic_registration_bspline_v2")]:
    edge(a, b, "semantically_similar_to", "INFERRED", 0.95, "pipeline_v2.py")
edge("golgi_cox_registration_pipeline_v2_ap_slice_matching_v2", CG+"probe_ap_scan_scan", "semantically_similar_to", "INFERRED", 0.85, "probe_ap_scan.py")
edge("golgi_cox_registration_pipeline_v2_affine_registration_2d_v2", CG+"pipeline_v4_stage2_affine", "semantically_similar_to", "INFERRED", 0.85, "pipeline_v4.py")
edge("plan_mind_metric", "plan_v2_pseudo_nissl", "semantically_similar_to", "INFERRED", 0.75, "PLAN.md")
edge("plan_mind_metric", "strategic_modality_bridge", "semantically_similar_to", "INFERRED", 0.85, "STRATEGIC_PLAN.md")

# ── Hyperedges ───────────────────────────────────────────────────────────
H.append({"id": "v4_structural_safeguards", "label": "v4 structural safeguards (priors, gates, calibration)",
          "nodes": ["readme_orientation_constant", "readme_ap_prior", "readme_acceptance_gates",
                    "readme_jacobian_guard", "readme_pixel_calibration", "disc_scale_anchor",
                    "disc_ellipse_completion"],
          "relation": "participate_in", "confidence": "EXTRACTED", "confidence_score": 1.0, "source_file": "README.md"})
H.append({"id": "modality_gap_strategy", "label": "Modality-gap strategies (Golgi vs MRI)",
          "nodes": ["plan_mind_metric", "plan_v2_pseudo_nissl", "strategic_modality_bridge",
                    CG+"pipeline_v2_compute_gradient_feature", "plan_modality_transfer_cyclegan"],
          "relation": "participate_in", "confidence": "EXTRACTED", "confidence_score": 1.0, "source_file": "STRATEGIC_PLAN.md"})
H.append({"id": "tissue_masking_chain", "label": "Tissue-masking chain (v1 layers -> v2 detector)",
          "nodes": [CG+"pipeline_mask_layer1_binary", CG+"pipeline_mask_layer2_holes",
                    CG+"pipeline_mask_layer3_edge_confidence", CG+"pipeline_mask_layer4_saliency",
                    CG+"pipeline_combine_weight_map", CG+"slice_detection_detect_slice",
                    "disc_blackout_ring", "disc_bright_margin"],
          "relation": "participate_in", "confidence": "EXTRACTED", "confidence_score": 1.0, "source_file": "PLAN_v3.md"})

out = {"nodes": N, "edges": E, "hyperedges": H, "input_tokens": 0, "output_tokens": 0}
Path("graphify-out/.graphify_semantic_new.json").write_text(json.dumps(out, indent=2))
print(f"Semantic (in-process): {len(N)} nodes, {len(E)} edges, {len(H)} hyperedges, 0 API tokens")
