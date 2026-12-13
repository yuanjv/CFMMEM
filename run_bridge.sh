set -euo pipefail
mkdir -p logs dumps
COMMON="--cache gut_minilm.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 --surprise_src novelty --p_uniform 1.0 --T 40 --K 32 --tau0 120 --decay_s 2.0 --tau_r 120 --teacher_sel importance --fixed_eval"

# 1. bridge dumps: 4 seeds x {base,post} x 4 policies (first run is the canary: any error aborts)
for s in 0 1 2 3; do for stage in base post; do
  CK=ck_B_s$s.pt; [ $stage = base ] && CK=ck_B_base_s$s.pt
  for pol in strength reset merge lru; do
    python cfmmem.py $COMMON --load $CK --seed $s --evict_policy $pol \
      --dump_probes dumps/dump_${stage}_${pol}_s$s.npz > logs/dump_${stage}_${pol}_s$s.log 2>&1
    echo "done $stage $pol s$s $(date +%T)"
  done
done; done

# 2. sigma curve for the sampled-absent gate (post checkpoints; sigma 0.05 comes from the dump logs)
for s in 0 1 2 3; do for sg in 0 0.01 0.02 0.03; do
  python cfmmem.py $COMMON --load ck_B_s$s.pt --seed $s --sigma $sg > logs/sig_${sg}_s$s.log 2>&1
  echo "done sigma $sg s$s $(date +%T)"
done; done

# 3. analysis
python bridge_analyze.py --dir dumps --stage post --json bridge_post.json > bridge_post.md
python bridge_analyze.py --dir dumps --stage base --json bridge_base.json > bridge_base.md

# 4. digest
{
  echo "== Model B bands (strength arm == the v1.0.0 scoring config, oracle flags, n=4)"
  python band.py --group "B_post=logs/dump_post_strength_s?.log" --group "B_base=logs/dump_base_strength_s?.log"
  echo; echo "== per-seed headline lines, post stage, all arms"
  for f in logs/dump_post_*_s?.log; do echo "-- $f"; grep -E "W \(written\)|\(CONTENT\)|HEADROOM|dF_b|absent probes" "$f"; done
  echo; echo "== sigma curve (absent probes line per sigma)"
  grep -H "absent probes" logs/sig_*_s?.log logs/dump_post_strength_s?.log
} > digest.txt
echo ALL DONE
