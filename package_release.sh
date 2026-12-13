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
REL="ck_p30_pu10.pt ck_p32_base_s1.pt ck_p32_base_s2.pt ck_p32_base_s3.pt ck_A_post_s0.pt ck_A_post_s1.pt ck_A_post_s2.pt ck_A_post_s3.pt \
     ck_p27_heur_th10_long.pt ck_p27_heur_th10_long_s1.pt ck_p27_heur_th10_long_s2.pt ck_p27_heur_th10_long_s3.pt \
     ck_p41_T40_flat.pt ck_p44_T40_base_s1.pt ck_p44_T40_base_s2.pt ck_p44_T40_base_s3.pt \
     ck_p43_T40_coor.pt ck_p44_T40_coor_s1.pt ck_p44_T40_coor_s2.pt ck_p44_T40_coor_s3.pt \
     ck_p29_T40K32.pt ck_p29_LRU.pt ck_p29_T40K32_s0.pt"
python ckpt_args.py $REL > "$OUT/ckpt_manifest.json"     # the release set only (names are the real files; ck_B_* are symlinks)
# the embedding cache is NOT reproducible from a recipe (HF dataset + encoder revisions are unpinned, fp16 / device
# differences): ship the file itself and its hash; prep() is documentation.
cp gut_minilm.pt "$OUT/gut_minilm.pt"
tar czf "$OUT/ckpt_modelA.tgz" ck_p30_pu10.pt ck_p32_base_s?.pt ck_A_post_s?.pt ck_p27_heur_th10_long*.pt
tar czhf "$OUT/ckpt_modelB.tgz" ck_B_base_s?.pt ck_B_s?.pt ck_p29_T40K32.pt ck_p29_LRU.pt ck_p29_T40K32_s0.pt   # -h: store targets, not symlinks
ls ck_B_adapt_*.pt >/dev/null 2>&1 && tar czf "$OUT/ckpt_adapt.tgz" ck_B_adapt_*.pt || true
tar czf "$OUT/logs.tgz" *.log logs summaries 2>/dev/null || tar czf "$OUT/logs.tgz" *.log logs
tar czf "$OUT/dumps.tgz" dumps bridge_*.md bridge_*.json arc_*.md digest.txt b_*.md 2>/dev/null || true
cp README.md RUNBOOK.md CLOSING.md CLOSING_FINAL.md "$OUT/"; cp ckpt_manifest.json "$OUT/ckpt_manifest_all.json" 2>/dev/null || true
( cd "$OUT" && sha256sum * > SHA256SUMS )
echo "assets in $OUT/ ; attach to the GitHub release for $TAG (Zenodo-link the repo for a DOI)"
