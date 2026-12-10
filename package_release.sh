#!/usr/bin/env bash
# package_release.sh <tag>   -- assemble release assets + SHA256SUMS. Run after RUNBOOK steps 0-3 and a clean `git status`.
# GitHub allows 2 GiB per asset: checkpoints are split per model family.
set -euo pipefail
TAG=${1:?usage: package_release.sh vX.Y.Z}
OUT=release_$TAG; mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/GIT_COMMIT.txt"
{ python -V; python -c "import torch,sys;print('torch',torch.__version__,'cuda',torch.version.cuda, 'gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
  pip freeze; nvidia-smi --query-gpu=name,driver_version --format=csv 2>/dev/null || true; } > "$OUT/ENV.txt"
python probe_hash.py --cache gut_minilm.pt > "$OUT/probe_hash.txt"
python ckpt_args.py $(ls ck_*.pt | grep -v '\.pt\.[0-9]') > "$OUT/ckpt_manifest.json"     # final checkpoints only
# the embedding cache is NOT reproducible from a recipe (HF dataset + encoder revisions are unpinned, fp16 / device
# differences): ship the file itself and its hash; prep() is documentation.
cp gut_minilm.pt "$OUT/gut_minilm.pt"
tar czf "$OUT/ckpt_modelA.tgz" ck_A_s?.pt ck_A_post_s?.pt
tar czf "$OUT/ckpt_modelB.tgz" ck_B_base_s?.pt ck_B_s?.pt
ls ck_B_adapt_*.pt >/dev/null 2>&1 && tar czf "$OUT/ckpt_adapt.tgz" ck_B_adapt_*.pt || true
tar czf "$OUT/logs.tgz" *.log logs summaries 2>/dev/null || tar czf "$OUT/logs.tgz" *.log logs
tar czf "$OUT/dumps.tgz" dumps bridge_*.md bridge_*.json band_*.md 2>/dev/null || true
cp README.md RUNBOOK.md CLOSING.md "$OUT/"
( cd "$OUT" && sha256sum * > SHA256SUMS )
echo "assets in $OUT/ ; attach to the GitHub release for $TAG (Zenodo-link the repo for a DOI)"
