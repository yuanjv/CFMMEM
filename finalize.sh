set -euo pipefail
python -V
BASE=e793fae
git merge-base --is-ancestor $BASE origin/main || { echo "STOP: $BASE not in origin/main"; exit 1; }
n=$(git ls-tree -r --name-only $BASE | grep -cE '\.(npz|pt|log)$' || true)
test "$n" = 0 || { echo "STOP: base has $n binaries"; exit 1; }

python probe_hash.py --cache gut_minilm.pt | tee probe_hash.txt
grep -q ROBUST probe_hash.txt || { echo "STOP: old probe_hash.py (no ROBUST line); copy the new one from the card"; exit 1; }

for p in 'dumps/' 'logs/' '*.npz' 'release_*/'; do grep -qxF "$p" .gitignore || echo "$p" >> .gitignore; done
git tag -d v1.1.0 || true
git reset --soft $BASE
git rm -r --cached --ignore-unmatch -q dumps logs
git add -A
echo "--- files changed vs $BASE:"; git status --short | head -40
if git diff --cached --name-only | grep -E '\.(npz|pt|log)$'; then echo "STOP: binaries staged"; exit 1; fi
git commit -q -m "v1.1.0 closing release: default-off bridge (evict_policy, dump_probes), analysis tools, banded headlines, closing record (section 13), robust probe hash"
git tag -a v1.1.0 -m "closing release: default-off bridge (evict_policy, dump_probes), banded headlines, closing record"
git reflog expire --expire=now --all; git gc --prune=now -q
echo "--- .git size after gc:"; du -sh .git

rm -rf release_v1.1.0; bash package_release.sh v1.1.0
echo "--- commit in release vs HEAD:"; cat release_v1.1.0/GIT_COMMIT.txt; git rev-parse HEAD
echo "--- probe hash in release:"; cat release_v1.1.0/probe_hash.txt
echo "--- checksum failures (must be 0):"; (cd release_v1.1.0 && sha256sum -c SHA256SUMS | grep -vc ': OK') || true
git tag -l; git log --oneline | head -4
