"""Train small, reproducible PINN demonstration models for a 2-D wave equation.

This is an educational prototype, not a scientific benchmark.
Run: python train_models.py [--steps 1250]
The frontend works without Python after this script exports web/model_data.js.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)
PI = math.pi


def exact(z):
    # z[:,0] = time, z[:,1] = x, z[:,2] = y
    t, x, y = z[:,0:1], z[:,1:2], z[:,2:3]
    # Sum of two standing-wave eigenmodes, each solving u_tt = u_xx + u_yy
    return (0.76 * torch.sin(PI*x) * torch.sin(PI*y) * torch.cos(PI*math.sqrt(2)*t)
       + 0.24 * torch.sin(2*PI*x) * torch.sin(PI*y) * torch.cos(PI*math.sqrt(5)*t))


def make_model():
    return nn.Sequential(
        nn.Linear(3,48), nn.Tanh(), nn.Linear(48,48), nn.Tanh(),
        nn.Linear(48,48), nn.Tanh(), nn.Linear(48,1))


def physics_residual(model, points):
    z=points.detach().clone().requires_grad_(True)
    u=model(z)
    grad=torch.autograd.grad(u,z,torch.ones_like(u),create_graph=True)[0]
    u_tt=torch.autograd.grad(grad[:,0:1],z,torch.ones_like(grad[:,0:1]),create_graph=True,retain_graph=True)[0][:,0:1]
    u_xx=torch.autograd.grad(grad[:,1:2],z,torch.ones_like(grad[:,1:2]),create_graph=True,retain_graph=True)[0][:,1:2]
    u_yy=torch.autograd.grad(grad[:,2:3],z,torch.ones_like(grad[:,2:3]),create_graph=True)[0][:,2:3]
    return u_tt-u_xx-u_yy


def samples():
    torch.manual_seed(2026)
    # 56 sparse labeled observations, mostly from the first 65% of time domain
    obs=torch.rand(56,3);obs[:,0]*=.67
    target=exact(obs) + 0.008*torch.randn(56,1)
    ic=torch.rand(56,3);ic[:,0]=0
    # Boundary u=0 on x=0, x=1, y=0, y=1
    bc=torch.rand(72,3)
    for i in range(4):
        chunk=bc[i*18:(i+1)*18]
        if i<2: chunk[:,1]=i
        else: chunk[:,2]=i-2
    vi=torch.rand(34,3); vi[:,0]=0
    return obs,target,ic,bc,vi


def train_run(weight,steps=1250,seed=52):
    torch.manual_seed(seed)
    model=make_model()
    opt=torch.optim.Adam(model.parameters(), lr=.003)
    obs, target, ic, bc, vi=samples()
    h=[]
    for step in range(steps):
        opt.zero_grad()
        d=((model(obs)-target)**2).mean()
        ic_loss=((model(ic)-exact(ic))**2).mean()
        bc_loss=(model(bc)**2).mean()
        points=vi.detach().clone().requires_grad_(True)
        pred=model(points)
        g=torch.autograd.grad(pred,points,torch.ones_like(pred),create_graph=True)[0]
        vel_loss=(g[:,0:1]**2).mean()
        if weight:
            # Fresh collocation points, no target temperatures attached
            colloc=torch.rand(112,3)
            phy_loss=(physics_residual(model,colloc)**2).mean()
        else:
            phy_loss=torch.tensor(0.)
        total=4*d+2*ic_loss+1.5*bc_loss+.22*vel_loss+weight*phy_loss
        total.backward(); opt.step()
        if step%25==0 or step==steps-1:
            h.append([step+1,round(float(total.detach()),6),round(float(d.detach()),6),round(float(phy_loss.detach()),6)])
    return model,h


def arrays(model):
    layers=[]
    for layer in model:
        if isinstance(layer, nn.Linear):
            layers.append({'weights':layer.weight.detach().cpu().numpy().round(7).tolist(),
                           'bias':layer.bias.detach().cpu().numpy().round(7).tolist()})
    return layers


def diagnostics(model):
    with torch.no_grad():
        allcoords=torch.rand(1200,3)
        y=exact(allcoords)
        yh=model(allcoords)
        rel=float((torch.linalg.vector_norm(y-yh)/torch.linalg.vector_norm(y)).item())
    res=physics_residual(model,torch.rand(180,3))
    return {'relativeL2':round(rel,4),'residualRms':round(float(torch.sqrt(torch.mean(res.detach()**2))),4)}


def main(steps):
    # Restore same test points for all models to make diagnostics directly comparable.
    export={'metadata':{
        'problem':'2-D wave equation; u_tt = u_xx + u_yy',
        'reference':'two analytic standing-wave eigenmodes on unit square',
        'inputs':['t','x','y'], 'output':'u(t,x,y)', 'steps':steps,
        'architecture':'3-48-48-48-1 tanh MLP','seed':52,
        'trainingSet':'same 56 labeled observations, 56 IC, 72 BC, 34 initial-velocity points across runs',
        'note':'Illustrative offline-trained models; not a published benchmark or proof of general PINN superiority.'},
        'models':{}}
    for name,weight in [('data',0.0),('pinn',0.3),('strong',2.0)]:
        print(f'Training {name}, physics weight={weight}, steps={steps}',flush=True)
        model,h=train_run(weight,steps)
        torch.save({'model_state_dict':model.state_dict(),'lambda_physics':weight,
                    'loss_history':h,'metadata':export['metadata']},ROOT/'checkpoints'/f'{name}.pt')
        # Deterministic evaluation points for the measured summary
        torch.manual_seed(819)
        m=diagnostics(model)
        export['models'][name]={
            'id':name,'label':{'data':'Data-only NN','pinn':'PINN · λ = 0.3','strong':'PINN · λ = 2.0'}[name],
            'lambda':weight,'layers':arrays(model),'history':h,'metrics':m}
        print('  ',m,flush=True)
    (ROOT/'web'/'model_data.js').write_text('window.PINN_MODELS = '+json.dumps(export,separators=(',',':'))+';\n')
    (ROOT/'checkpoints'/'model_info.json').write_text(json.dumps(export['metadata'],indent=2))
    print('Exported real PyTorch-trained models to web/model_data.js',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=1250);args=p.parse_args();main(args.steps)
