# SNI and SNI_sham — out of scope

Decision (user, 2026-10-17): the SNI group (4 slides, animal 49) and SNI_sham (7 slides, animal 22) are discarded.

Why it was a question: both folders hold CZIs only. There are no `brainreg_input` TIFFs, so the registration
pipeline had nothing to read, and reproducing the 1/19.95 scene export was never verified.

Effect on the workflow: `config_v4.yaml` lists `exclude_groups: [SNI, SNI_sham]` so the coverage report does not
count them as incomplete; `config/animals.yaml` has no SNI animals. Re-adding them later needs the TIFF export first.
