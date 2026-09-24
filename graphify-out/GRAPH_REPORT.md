# Graph Report - /media/antonio/data/golgi-cox-registration  (2026-09-22)

## Corpus Check
- Large corpus: 139 files · ~2,742,801 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder, or use --no-semantic to run AST-only.

## Summary
- 326 nodes · 609 edges · 15 communities (13 shown, 2 thin omitted)
- Extraction: 84% EXTRACTED · 16% INFERRED · 0% AMBIGUOUS · INFERRED: 97 edges (avg confidence: 0.81)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_v4 Registration Core|v4 Registration Core]]
- [[_COMMUNITY_v1 Pipeline & Bug Log|v1 Pipeline & Bug Log]]
- [[_COMMUNITY_Overlay & Calibration QA|Overlay & Calibration QA]]
- [[_COMMUNITY_v2 Gradient Rewrite|v2 Gradient Rewrite]]
- [[_COMMUNITY_Slice Detection|Slice Detection]]
- [[_COMMUNITY_v1 Tissue Masking|v1 Tissue Masking]]
- [[_COMMUNITY_S1 Extraction & Symmetry|S1 Extraction & Symmetry]]
- [[_COMMUNITY_Affine Bug Analysis|Affine Bug Analysis]]
- [[_COMMUNITY_Modality Gap Strategies|Modality Gap Strategies]]
- [[_COMMUNITY_Rotation Frame Geometry|Rotation Frame Geometry]]
- [[_COMMUNITY_Project Vision & Strategy|Project Vision & Strategy]]
- [[_COMMUNITY_Atlas Exploration|Atlas Exploration]]
- [[_COMMUNITY_Rim QA Rendering|Rim QA Rendering]]
- [[_COMMUNITY_AP Prior & Config|AP Prior & Config]]
- [[_COMMUNITY_Validation & TRE|Validation & TRE]]

## God Nodes (most connected - your core abstractions)
1. `register_slice()` - 25 edges
2. `process_slice()` - 16 edges
3. `run_phase3_v3()` - 16 edges
4. `detect_slice()` - 15 edges
5. `run_phase3()` - 15 edges
6. `run_phase3_v2()` - 14 edges
7. `load_histology_data()` - 14 edges
8. `load_atlas_volume()` - 13 edges
9. `load_brainmask()` - 13 edges
10. `main()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `Strategy B: direct 2D slice-to-volume registration` --references--> `register_slice()`  [INFERRED]
  PLAN.md → pipeline_v4.py
- `environment.yml: Python 3.13, SimpleITK 2.5.2, ANTsPy 0.6.1` --references--> `ants_syn_registration()`  [INFERRED]
  environment.yml → pipeline_v3.py
- `ap_slice_matching()` --semantically_similar_to--> `ap_slice_matching_v2()`  [INFERRED] [semantically similar]
  pipeline.py → pipeline_v2.py
- `ap_slice_matching_v2()` --semantically_similar_to--> `scan()`  [INFERRED] [semantically similar]
  pipeline_v2.py → probe_ap_scan.py
- `affine_registration_2d_v2()` --semantically_similar_to--> `stage2_affine()`  [INFERRED] [semantically similar]
  pipeline_v2.py → pipeline_v4.py

## Hyperedges (group relationships)
- **v4 structural safeguards (priors, gates, calibration)** — readme_orientation_constant, readme_ap_prior, readme_acceptance_gates, readme_jacobian_guard, readme_pixel_calibration, disc_scale_anchor, disc_ellipse_completion [EXTRACTED 1.00]
- **Modality-gap strategies (Golgi vs MRI)** — plan_mind_metric, plan_v2_pseudo_nissl, strategic_modality_bridge, golgi_cox_registration_pipeline_v2_compute_gradient_feature, plan_modality_transfer_cyclegan [EXTRACTED 1.00]
- **Tissue-masking chain (v1 layers -> v2 detector)** — golgi_cox_registration_pipeline_mask_layer1_binary, golgi_cox_registration_pipeline_mask_layer2_holes, golgi_cox_registration_pipeline_mask_layer3_edge_confidence, golgi_cox_registration_pipeline_mask_layer4_saliency, golgi_cox_registration_pipeline_combine_weight_map, golgi_cox_registration_slice_detection_detect_slice, disc_blackout_ring, disc_bright_margin [EXTRACTED 1.00]

## Communities (15 total, 2 thin omitted)

### Community 0 - "v4 Registration Core"
Cohesion: 0.05
Nodes (76): Stage-1 scale anchored to area-conservation estimate (+/-12% band); NMI alone texture-locked to 1.32 vs geometric 0.94, _affine_parts(), ap_mm_to_voxel(), ap_prior_mm(), apply_shift(), as_affine(), atlas_coronal_rotated(), atlas_crop_working_k() (+68 more)

### Community 1 - "v1 Pipeline & Bug Log"
Cohesion: 0.05
Nodes (57): BUG 10: ROI calibration uses only the first slice, BUG 4: B-spline grid spread over full atlas slice, BUG 5: elastic optimizer converges in 4-5 iterations, ap_slice_matching(), calibrate_roi_position_2d(), _compute_mind_2d(), _compute_ngf_2d(), elastic_registration_bspline() (+49 more)

### Community 2 - "Overlay & Calibration QA"
Cohesion: 0.09
Nodes (44): Final calibration 8.257 um/px after mid-gray fix; AP band -1.37..-2.05 mm, all elastic, main(), blend_red_over_gray(), _centers(), checkerboard(), composite_inverse(), label_edges(), load_calibrated_px() (+36 more)

### Community 3 - "v2 Gradient Rewrite"
Cohesion: 0.07
Nodes (40): environment.yml: Python 3.13, SimpleITK 2.5.2, ANTsPy 0.6.1, ap_slice_matching_v2(), compute_gradient_feature(), elastic_registration_bspline_v2(), extract_atlas_crop_working(), generate_elastic_qa_v2(), generate_registration_qa_v2(), _plot_nmi_profiles_v2() (+32 more)

### Community 4 - "Slice Detection"
Cohesion: 0.1
Nodes (29): s000 contour traced an exterior total-black scanner ring; tissue redefined as mid-gray class (low_cut..bright_cut), Bright mountant margin (~20% of old mask) excluded via speckle-texture annexation, Clipped sections contribute ellipse-completed area to pixel calibration (6/6 valid), Closing fused section to saturated frame-edge line, faking clipped=TBLR; broken by post-close saturated cut, clear_frame_border(), clipped_sides(), close_union_sub_dropped(), detect_slice() (+21 more)

### Community 5 - "v1 Tissue Masking"
Cohesion: 0.12
Nodes (21): combine_weight_map(), _estimate_perimeter(), generate_mask_qa_figure(), load_histology_slices(), mask_layer1_binary(), mask_layer2_holes(), mask_layer3_edge_confidence(), mask_layer4_saliency() (+13 more)

### Community 6 - "S1 Extraction & Symmetry"
Cohesion: 0.29
Nodes (10): Bilateral-symmetry metric vs independently estimated midline as registration check, bbox_of(), hemi_symmetry(), process(), Bilateral-symmetry metrics for one S1 subregion.      Returns (top_px, bot_px, a, Independent midline estimate: the row that splits tissue area 50/50     (the mid, s1_union(), tissue_midline_row() (+2 more)

### Community 7 - "Affine Bug Analysis"
Cohesion: 0.25
Nodes (9): BUG 1: histology downsampled to 64x84 px for affine registration, BUG 6: s003 degenerate affine (1 iteration, MI = 0), BUG 3: Similarity2DTransform (4 DOF) instead of affine, BUG 2: MIND/NGF features computed but never used, BUG 7: continuous weight map binarized at 0.1, affine_registration_2d(), 2D affine registration using SimpleITK with masked mutual information.      Pre-, affine_registration_2d_v2() (+1 more)

### Community 8 - "Modality Gap Strategies"
Cohesion: 0.33
Nodes (7): extract_pseudo_nissl(), Extract pseudo-Nissl background tissue texture from Golgi-Cox image.      Golgi-, MIND descriptor for multi-modal registration, Pseudo-Nissl from Golgi background texture, Histology-to-histology bridge concept for the modality gap, Paxinos & Watson rejected: commercial, no digital volume, QuickNII semi-manual landmark anchoring fallback

### Community 9 - "Rotation Frame Geometry"
Cohesion: 0.33
Nodes (6): World mm of a (possibly continuous) frame-k rotated-atlas voxel., Linear map A, b with world = A @ (rotated-voxel row, col) + b,     derived by fi, (row, col) in rotate_k(orig, k) array -> (row, col) in orig.     Continuous-safe, rot_pt_to_orig_pt(), rotframe_voxel_affine(), world_of_rotvox()

### Community 10 - "Project Vision & Strategy"
Cohesion: 0.33
Nodes (6): Golgi-Cox to Waxholm registration (project goal), CycleGAN modality transfer (proposed, never implemented), Strategy A: 3D volume reconstruction then atlas registration, Strategy B: direct 2D slice-to-volume registration, U-Net segmentation of contours/ventricles (proposed), pipeline_v4: priors + bounded optimization + acceptance gates

### Community 11 - "Atlas Exploration"
Cohesion: 0.6
Nodes (4): extract_label_contours(), main(), parse_label_file(), Extract boundaries between label regions for lightweight overlay.

### Community 13 - "AP Prior & Config"
Cohesion: 0.67
Nodes (3): BUG 9: AP matching at raw-NMI noise level, config_v4.yaml: single tuning surface for pipeline_v4, Unrestricted NMI AP scan: s000 peaks at -1.3 mm, old +2.5 prior sat in a trough; hindlimb S1 unreachable

## Knowledge Gaps
- **144 isolated node(s):** `Adaptive brightness thresholds separating tissue from black and white     non-ti`, `Which frame sides does the tissue genuinely run into?      A side counts as clip`, `Distance in px from the mask bounding box to each frame side.`, `Full-ellipse area fitted to the outer contour (for clipped sections     where th`, `C2: main object + policy-filtered secondary components.      Keeps the main obje` (+139 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `calibrate_pixel_size()` connect `Overlay & Calibration QA` to `v4 Registration Core`, `Slice Detection`?**
  _High betweenness centrality (0.185) - this node is a cross-community bridge._
- **Why does `Clipped sections contribute ellipse-completed area to pixel calibration (6/6 valid)` connect `Slice Detection` to `Overlay & Calibration QA`?**
  _High betweenness centrality (0.158) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `process_slice()` (e.g. with `_effective_working_px_um()` and `ap_mm_to_voxel()`) actually correct?**
  _`process_slice()` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Are the 10 inferred relationships involving `run_phase3_v3()` (e.g. with `load_histology_data()` and `load_atlas_volume()`) actually correct?**
  _`run_phase3_v3()` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Adaptive brightness thresholds separating tissue from black and white     non-ti`, `Which frame sides does the tissue genuinely run into?      A side counts as clip`, `Distance in px from the mask bounding box to each frame side.` to the rest of the system?**
  _144 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `v4 Registration Core` be split into smaller, more focused modules?**
  _Cohesion score 0.05 - nodes in this community are weakly interconnected._
- **Should `v1 Pipeline & Bug Log` be split into smaller, more focused modules?**
  _Cohesion score 0.05 - nodes in this community are weakly interconnected._