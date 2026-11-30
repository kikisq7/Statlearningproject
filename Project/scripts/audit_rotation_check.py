# Input-rotation control: usage  PYTHONPATH=src python3 scripts/audit_rotation_check.py orcd-relu-20seeds 0.20 0.12 300
import sys, dataclasses, torch, numpy as np, pandas as pd
from optimizer_bias.config import load_config
from optimizer_bias.data import make_data, DataBundle, TensorSplit
from optimizer_bias.train import train_base_model
from optimizer_bias.metrics import loss_and_accuracy, input_sensitivity
run=sys.argv[1]; targets={"early":float(sys.argv[2]),"middle":float(sys.argv[3])}; steps=int(sys.argv[4])
cfg=load_config(f"outputs/{run}/resolved_config.yaml")
cfg=dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, steps=steps, target_losses=targets),
                        experiment=dataclasses.replace(cfg.experiment, deterministic=False))
torch.set_num_threads(8)
base=make_data(cfg.data)
Q,_=torch.linalg.qr(torch.randn(20,20,generator=torch.Generator().manual_seed(7)))
def rot(b):
    f=lambda s: TensorSplit(s.x@Q, s.y)
    return DataBundle(f(b.train),f(b.validation),f(b.test),f(b.shifted),b.mean,b.scale)
rows=[]
for rotated in [False,True]:
    data=rot(base) if rotated else base
    for opt in ["sgd","adam","muon"]:
        for seed in range(10):
            r=train_base_model(cfg,data,opt,seed,torch.device("cpu"))
            for lab,ck in r.checkpoints.items():
                from optimizer_bias.models import TwoLayerClassifier
                m=TwoLayerClassifier(20,cfg.model); m.load_state_dict(ck["state_dict"])
                _,acc=loss_and_accuracy(m,data.shifted,512)
                # sensitivity in ORIGINAL feature coordinates: grad_x f = Q grad_{x'} f
                x=data.test.x.clone().requires_grad_(True); out=m(x)
                g=torch.autograd.grad(out.sum(),x)[0]
                g0=g@Q.T if rotated else g
                spur=float(g0[:,1].square().sum()/out.detach().square().sum())
                rows.append(dict(rotated=rotated,opt=opt,seed=seed,ckpt=lab,loss=float(ck["record"]["train_loss"]),ok=ck["within_tolerance"],shifted_acc=acc,spur_sens=spur))
d=pd.DataFrame(rows); d.to_csv(f"rotation_{run}.csv",index=False)
pd.set_option("display.width",200)
print(d.groupby(["ckpt","rotated","opt"])[["loss","shifted_acc","spur_sens"]].agg(["mean","sem"]).round(3).to_string()); print("all within tol:",d.ok.all())
