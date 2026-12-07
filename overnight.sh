#!/bin/bash
cd ~/CFMMEM
# 1) lock the baseline seed band (12k, ambient, uniform t). seed0 already exists.
for s in 1 2 3; do
  python cfmmem.py --cache gut_minilm.pt --steps 12000 --lam_v 0 --alloc anchor --writer heur \
    --theta_write 1.0 --p_uniform 1.0 --seed $s --fixed_eval \
    --save ck_p32_base_s$s.pt --save_all 2>&1 | tee p32_base_s$s.log
done
# 2) smoke-test adv.py (200 steps). Only proceed if it passes.
if python adv.py --load ck_p30_pu10.pt --steps 200 --lam_adv 0.05 --save ck_p32_smoke.pt 2>&1 | tee p32_smoke.log; then
  # 3a) correntropy-ONLY (control): does the Gaussian profile fix without a GAN?
  python adv.py --load ck_p30_pu10.pt --steps 4000 --lam_adv 0 --lam_cor 0.5 \
    --save ck_p32_coor.pt 2>&1 | tee p32_coor.log
  # 3b) correntropy + small adversarial: does the GAN add anything?
  python adv.py --load ck_p30_pu10.pt --steps 4000 --lam_adv 0.05 --lam_cor 0.5 \
    --save ck_p32_adv.pt 2>&1 | tee p32_adv.log
else
  echo "ADV SMOKE FAILED — see p32_smoke.log; baseline band still completed."
fi
python summarize.py p32_*.log 2>&1 | tee p32_summary.log
