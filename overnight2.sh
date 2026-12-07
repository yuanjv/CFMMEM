#!/bin/bash
cd ~/CFMMEM
R() { tag="$1"; shift; echo "### $tag  $(date +%H:%M)"; python cfmmem.py "$@" 2>&1 | tee "$tag.log"; }
BASE="--cache gut_minilm.pt --lam_v 0 --alloc anchor --writer heur --p_uniform 1.0 \
      --surprise_src novelty --theta_grade 0.60 --grade_center --grade_norm --fixed_eval"

# A) theta_bar sweep — now an exact knob (mean_tscale == 1.000)
for tw in 0.80 0.85 0.90; do
  R p40_tw${tw/./} $BASE --theta_write $tw --steps 12000 --save ck_p40_tw${tw/./}.pt --save_all
done

# B) seed band at the predicted sweet spot
for s in 1 2 3; do
  R p40_tw085_s$s $BASE --theta_write 0.85 --steps 12000 --seed $s --save ck_p40_tw085_s$s.pt --save_all
done

# C) one long run: reader ceiling on a graded store
R p40_tw085_long $BASE --theta_write 0.85 --steps 36000 --save ck_p40_tw085_long.pt --save_all

# D) correntropy post-training ON THE GRADED STORE (lam_adv=0; GAN shown inert)
echo "### post-train $(date +%H:%M)"
python adv.py --load ck_p40_tw085.pt --steps 3000 --lam_adv 0 --lam_cor 0.5 \
  --theta_write 0.85 --theta_grade 0.60 --grade_center --grade_norm --surprise_src novelty \
  --eval_every 250 --save ck_p40_coor.pt 2>&1 | tee p40_coor.log
R p40_coor_rescore --cache gut_minilm.pt --load ck_p40_coor.pt --steps 0 --alloc anchor \
  --writer heur --p_uniform 1.0 --surprise_src novelty --theta_grade 0.60 --grade_center \
  --grade_norm --theta_write 0.85 --fixed_eval

# E) all wins combined under capacity pressure
R p40_T40K32 $BASE --theta_write 0.85 --T 40 --K 32 --tau0 120 --decay_s 2.0 \
  --steps 12000 --save ck_p40_T40K32.pt --save_all

python summarize.py p40_*.log 2>&1 | tee p40_summary.log
echo "### DONE $(date +%H:%M)"
