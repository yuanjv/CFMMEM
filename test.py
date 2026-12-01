import torch, torch.nn.functional as F
from cfmmem_data import Episodes
import cfmmem as M
dev="cuda"; ep=Episodes("gut_minilm.pt",T=20,n_probe=4,seed=0)
m=M.CFMMEM(K=32,d=384).to(dev)
m.load_state_dict(torch.load("ck_p23_v0_s1.pt",map_location=dev,weights_only=False)["model"],strict=False)
m.eval(); bt={k:v.to(dev) for k,v in ep.batch(64).items()}; T=bt["Z"].shape[1]

def attn(W,Z):
    b=m.writer.blocks[0]; e=m.writer.t(torch.zeros(W.shape[0],1,device=dev))
    _,a=b.wh(b.n2(W*m.writer.s,e), m.writer.zin(Z), return_attn=True)
    return a.mean(1).squeeze(1)

with torch.no_grad():
    Wt=M.teacher_state(m,bt["Z"]); acc=[]; hist=torch.zeros(32,device=dev)
    for t in range(T):
        p=attn(Wt,bt["Z"][:,t:t+1]).argmax(-1)
        acc.append((p==t).float().mean().item()); hist+=torch.bincount(p,minlength=32)
    print("acc by slot:",[round(x,3) for x in acc]); print("overall",sum(acc)/T,"chance",1/32)
    print("argmax top5 slots:",hist.topk(5).indices.tolist(),hist.topk(5).values.tolist())
    W,_=M.run_episode(m,bt,6,"full",grad=False)
    z=F.normalize(bt["Z"][:,-1],dim=-1).unsqueeze(1)
    cs=(F.normalize(W,dim=-1)*z).sum(-1)
    print("mem max_k",cs.max(-1).values.mean().item(),"mean_k",cs.mean(-1).mean().item())
    print("attn hits best-cos row:",(attn(W,bt["Z"][:,-1:]).argmax(-1)==cs.argmax(-1)).float().mean().item())


with torch.no_grad():
    W, _ = M.run_episode(m, bt, 6, "full", grad=False)
    Wn = F.normalize(W, dim=-1)
    Z  = F.normalize(bt["Z"], dim=-1)                    # (B,T,d)
    C  = torch.einsum('bkd,btd->btk', Wn, Z)             # item x row alignment
    own = C.argmax(-1)                                   # best row per item
    # collisions: how many items share their best row?
    coll = [ (own[b].bincount(minlength=32) > 1).sum().item() for b in range(own.shape[0]) ]
    print("rows holding >1 item:", sum(coll)/len(coll))
    print("items per used row:", 20/ (own.unique(dim=1).numel()/own.shape[0]))
    # store as a function of items-per-row, on the real state
    for m_ in (1,2,3):
        sel = [ (own[b].bincount(minlength=32)==m_) for b in range(own.shape[0]) ]
        print(m_, "rows:", sum(s.sum().item() for s in sel)/len(sel))