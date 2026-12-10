#!/usr/bin/env python3
"""ckpt_args.py -- dump the args every checkpoint was actually trained with (run with torch, CPU).

  python ckpt_args.py ck_A_s?.pt ck_B_base_s?.pt ck_B_s?.pt ck_p29_*.pt > ckpt_manifest.json

Why: the v1.0.0 log header did not print --p_uniform / --strength_s / --decay_s, so logs alone cannot tell
whether the 'n=4 Model A' band is tilted-t (default --p_uniform 0.2) or uniform-t, nor whether the 'LRU' control
had strength_s=0 AND decay_s=0 (pure recency) or only strength_s=0 (tau still depends on surprise).
adv.py checkpoints carry only adv.py's args (no alloc/writer/S_w/sigma...): that is expected.
"""
import hashlib, json, os, sys
import torch

KEYS = ["p_uniform", "strength_s", "decay_s", "tau0", "tau_r", "theta_write", "theta_grade", "surprise_src",
        "alloc", "writer", "T", "K", "steps", "seed", "lam_cor", "cor_flat", "lam_adv", "h0", "eval_every",
        "fixed_eval", "teacher_sel", "load"]
out = {}
for p in sys.argv[1:]:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    out[os.path.basename(p)] = dict(step=ck.get("step"), size=os.path.getsize(p), sha256=h,
                                    has_s_ema="s_ema" in ck["model"],
                                    s_ema=float(ck["model"]["s_ema"]) if "s_ema" in ck["model"] else None,
                                    args={k: a.get(k, "<absent>") for k in KEYS}, n_args=len(a))
print(json.dumps(out, indent=1, default=str))
