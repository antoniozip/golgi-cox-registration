# Branch-level directionality in the rest of the cerebral cortex

Written 2026-12-16, before any result outside SSp-hl was seen. Extends
`plan/2026-12-15-lateral-branch-analysis-design.md` (its "other regions" family) at the user's request.

**Question.** Do the branch-level measures of SSp-hl (direction of the smaller arbors, number and length of lateral
branches, whole-arbor direction) differ between cases and controls in any other area of the cerebral cortex?

**Areas.** Every isocortical WHS parcel of the pipeline (`neurites.pia.cortical_mask`: 400-430 without the claustrum, and
10) except SSp-hl: SSp-fl, -f, -bf, -tr, -dz, SSs, M1, M2, PL, ILA, Cg1, Cg2, retrosplenial (2), insular (5), orbital
(5), frontal association (FrA). Auditory, perirhinal, postrhinal and entorhinal cortex have no segmented neurons.

**Neurons.** Same filters as SSp-hl (thickness 1200-2600 um, not near a parcel boundary, stored axis present), relative
depth >= 0.10 (L1 is in no test). At most 600 neurons per animal and area, drawn at random over the animal's sections
(seed 0); all neurons when there are fewer. Reason: about 0.3 s per neuron; with a within-animal SD of about 25 deg the
sampling error of an animal mean is about 1 deg, against an SD between animals of 3-4 deg.

**Measures.** Unchanged: spur 8 um, radius 100 um, lateral >= 50 deg, script 41 extraction.

**Tests.** Unchanged: animal = unit, >= 20 neurons per animal and cell, >= 3 animals per arm, exact two-sided
permutation, both hemispheres and left - right, below L1 and deep L5+L6; MIA, SNL, BTZ. BH within model x family over all
areas together:

- main: lateral share of length, smaller-arbor angle (the pre-specified "exploratory" family of the design);
- further measures: number of lateral branches, lateral length, whole-arbor angle (traced neurons only).

**Reporting.** Descriptive table per area, all raw hits with their adjusted p, and the number of untestable cells. A raw
hit that does not survive BH is reported as such. An area whose neurons mostly fail the thickness filter is flagged.
