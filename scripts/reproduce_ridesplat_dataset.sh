#!/usr/bin/env bash
# RIDE-Splat on the three RIDE-Splat Dataset scenes, then a table next to the paper's numbers.
# Two 30k-iteration passes per scene, roughly 1.5 to 3 hours per scene on one A100. Rerunning
# resumes: finished steps are skipped.
#
#   bash scripts/reproduce_ridesplat_dataset.sh [data root] [output root]
set -euo pipefail
DATA="${1:-data/ride-splat-dataset}"
OUT="${2:-output}"
if [ -d "$DATA" ]; then
  python -m ridesplat.data.prepare --root "$DATA"
else
  python -m ridesplat.data.prepare --root "$DATA" --download
fi
for scene in rs1 rs2 rs3; do
  python run_ridesplat.py -s "$DATA/$scene" -m "$OUT/$scene" --gt "$DATA/$scene/eval"
done
python -m ridesplat.eval.summarize "$OUT"
