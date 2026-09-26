# s000 reference registration

User-rated "basically perfect" (2026-09-24): the target quality for every
slice. Produced by `pipeline_v4.py all` after the dorsal-ventral orientation
fix (`orientation.histology_rotation_k: 2`, rostral face scanned) with the
config in this folder: AP +2.88 mm (WHS), final stage elastic, NMI 0.0525.
The code was uncommitted on top of the commit in BASE_COMMIT.txt.

Its centroid shift was only 0.05 mm, so the shifted/unshifted grid mix-up
fixed right after this snapshot (parcels.csv tissue mask, parcel edges in
QA figures) barely affected it. Use these transforms and this overlay as the
regression reference: re-running or relabeling must not change the
registration (the .tfm files) and should keep this visual quality.
