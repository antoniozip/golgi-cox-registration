#!/usr/bin/env python3
"""Print a compact per-slice summary table from v4/batch_summary_v4.json."""
import json

s = json.load(open("v4/batch_summary_v4.json"))

hdr = (f"{'slice':>5} {'k':>1} {'AP(mm)':>7} {'st1':>6} {'st2':>6} "
       f"{'st3':>6} {'final':>6} {'stage':>7} {'npar':>4} {'lowconf%':>8}")
print(hdr)
print("-" * len(hdr))


def cell(rec):
    if "nmi" in rec:
        return f"{rec['nmi']:.3f}"
    return "  rej" if "reject_reason" in rec or "reason" in rec else "  --"


for r in s["slices"]:
    st2 = cell(r["stage2"])
    st3 = cell(r["stage3"])
    ap = r["gates"]["ap"]
    print(f"{r['name'][-4:]:>5} {r['orientation_k']:>1} {r['ap_mm']:>7.3f} "
          f"{r['stage1']['nmi']:>6.3f} {st2:>6} {st3:>6} {r['final_nmi']:>6.3f} "
          f"{r['final_stage']:>7} {r['n_parcels']:>4} {r['parcel_low_conf_pct']:>8.1f}")

print()
print("AP deltas vs prior (mm):",
      [round(r["gates"]["ap"]["delta_mm"], 3) for r in s["slices"]])
