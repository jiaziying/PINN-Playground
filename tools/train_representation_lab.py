"""Controlled coordinate-representation experiments on two exact standing-wave problems.

Run from anywhere with Python, PyTorch and NumPy: python tools/train_representation_lab.py
Existing smooth tanh/Fourier/SIREN checkpoints are reused. A separate --output-root
is supported for independent verification. The original checkpoints are kept intact.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import train_architectures as base

ROOT = base.ROOT
LABELS = {'tanh':'Tanh MLP','fourier':'Fourier-feature MLP','siren':'SIREN',
          'gated':'Modified MLP','rbf':'Gaussian RBF network'}
CASES = {'smooth':2,'higher':6}
LR = 0.003
RBF_GRID = 10
WIDTH_FLOOR = 0.025
PILOT_OPTIONS = {
    'gated':[{'width':46,'learningRate':lr} for lr in (0.001,0.003)],
    'rbf':[{'initialSigma':s,'learningRate':LR} for s in (0.15,0.25)],
}


def exact_parts(z, k):
    t,x,y=z.split(1,dim=-1)
    a=.76*(math.pi*x).sin()*(math.pi*y).sin()*(math.pi*math.sqrt(2)*t).cos()
    b=.24*(k*math.pi*x).sin()*(math.pi*y).sin()*(math.pi*math.sqrt(k*k+1)*t).cos()
    return a,b


def exact(z,k):
    a,b=exact_parts(z,k)
    return a+b


class Gated(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        w=cfg['width']
        self.u,self.v,self.h=[nn.Linear(3,w) for _ in range(3)]
        self.gates=nn.ModuleList([nn.Linear(w,w),nn.Linear(w,w)])
        self.out=nn.Linear(w,1)

    def trace(self,z):
        u,v,h=self.u(z).tanh(),self.v(z).tanh(),self.h(z).tanh()
        state={'u':u,'v':v,'h0':h}
        for i,layer in enumerate(self.gates):
            gate=layer(h).tanh()
            h=(1-gate)*u+gate*v
            state['g'+str(i)]=gate
            state['h'+str(i+1)]=h
        return self.out(h),state

    def forward(self,z):
        return self.trace(z)[0]


class GaussianRBF(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        a=(torch.arange(RBF_GRID)+.5)/RBF_GRID
        self.centers=nn.Parameter(torch.stack(torch.meshgrid(a,a,a,indexing='ij'),dim=-1).reshape(-1,3))
        log_scale=math.log(math.expm1(cfg['initialSigma']-WIDTH_FLOOR))
        self.raw_width=nn.Parameter(torch.full((self.centers.shape[0],),log_scale))
        self.out=nn.Linear(self.centers.shape[0],1)

    def widths(self):
        return F.softplus(self.raw_width)+WIDTH_FLOOR

    def differences(self,z):
        return z[:,0:1]-self.centers[:,0], z[:,1:2]-self.centers[:,1], z[:,2:3]-self.centers[:,2]

    def basis(self,z):
        dt,dx,dy=self.differences(z)
        beta=self.widths().reciprocal().square()
        return (-.5*beta*(dt.square()+dx.square()+dy.square())).exp()

    def forward(self,z):
        return self.out(self.basis(z))

    def derivative(self,z,mode):
        # Closed Gaussian derivatives preserve the parameter gradient graph.
        dt,dx,dy=self.differences(z)
        beta=self.widths().reciprocal().square()
        dt2,dx2,dy2=dt.square(),dx.square(),dy.square()
        phi=(-.5*beta*(dt2+dx2+dy2)).exp()
        if mode=='velocity':
            factors=-dt*beta
        else:
            factors=(dt2-dx2-dy2)*beta.square()+beta
        return F.linear(phi*factors,self.out.weight)


def model_for(kind,cfg):
    if kind=='rbf':
        return GaussianRBF(cfg)
    if kind=='gated':
        return Gated(cfg)
    return base.WaveNet(kind,cfg)


def training_targets(data,k):
    # Same measurement noise realization across the two different wave equations' solutions.
    if k==2:
        return data['target'],base.original.exact(data['initial'])
    return exact(data['obs'],k)+(data['target']-base.original.exact(data['obs'])),exact(data['initial'],k)


def fit(kind,cfg,seed,steps,data,k):
    torch.manual_seed(seed)
    model=model_for(kind,cfg)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learningRate'])
    obs_y,initial_y=training_targets(data,k)
    observations=data['obs']
    dirichlet=torch.cat([observations,data['initial'],data['boundary']])
    lengths=[len(observations),len(initial_y),len(data['boundary'])]
    history=[]
    start=time.perf_counter()
    for i in range(steps):
        opt.zero_grad()
        predictions=model(dirichlet).split(lengths)
        obs=(predictions[0]-obs_y).square().mean()
        displacement=(predictions[1]-initial_y).square().mean()
        boundary=predictions[2].square().mean()
        if kind=='rbf':
            velocity=model.derivative(data['velocity'],'velocity').square().mean()
            physics=model.derivative(data['collocation'][i],'residual').square().mean()
        else:
            z=data['velocity'].detach().requires_grad_(True)
            v=model(z)
            velocity=torch.autograd.grad(v.sum(),z,create_graph=True)[0][:,:1].square().mean()
            physics=base.original.physics_residual(model,data['collocation'][i]).square().mean()
        total=4*obs+2*displacement+1.5*boundary+.22*velocity+.3*physics
        total.backward()
        opt.step()
        if i%25==0 or i==steps-1:
            history.append([i+1,*[float(v.detach()) for v in (total,obs,physics)]])
    return model.eval(),history,time.perf_counter()-start


def train_checkpoints(out,data):
    directory=out/'representation_runs'
    dest=directory/'checkpoints'
    dest.mkdir(parents=True,exist_ok=True)
    configs=json.loads((ROOT/'architecture_runs'/'protocol.json').read_text())['configurations']
    pilots=[]
    for kind,candidates in PILOT_OPTIONS.items():
        seen=[]
        for cfg in candidates:
            m,h,seconds=fit(kind,cfg,base.PILOT_SEED,base.PILOT_STEPS,data,2)
            with torch.no_grad():
                val=base.relative_l2(m(data['validation']),exact(data['validation'],2))
            pilots.append({'architecture':kind,'seed':base.PILOT_SEED,'case':'smooth','steps':base.PILOT_STEPS,
                           **cfg,'validationRelativeL2':val,'trainSeconds':seconds})
            seen.append((val,cfg))
        configs[kind]=min(seen,key=lambda pair:pair[0])[1]
    for row in pilots:
        row['selected']=all(row[key]==value for key,value in configs[row['architecture']].items())
    base.write_csv(directory/'pilots.csv',pilots)
    base.save_json(directory/'configs.json',configs)
    print('Frozen:',configs,flush=True)
    for case,k in CASES.items():
        for kind in LABELS:
            if case=='smooth' and kind in base.LABELS:
                continue
            for seed in base.INIT_SEEDS:
                cfg=configs[kind]
                model,history,secs=fit(kind,cfg,seed,base.STEPS,data,k)
                target=dest/f'{case}-{kind}-{seed}.pt'
                tmp=target.with_suffix('.tmp')
                torch.save({'architecture':kind,'case':case,'secondaryMode':k,'seed':seed,'config':cfg,
                            'lambda_physics':.3,'steps':base.STEPS,'trainSeconds':secs,'history':history,
                            'state_dict':model.state_dict()},tmp)
                tmp.replace(target)
                print(case,kind,seed,f'{secs:.3f}s',flush=True)


def autograd_terms(model,z):
    z=z.detach().clone().requires_grad_()
    u=model(z)
    first=torch.autograd.grad(u.sum(),z,create_graph=True)[0]
    components=[torch.autograd.grad(first[:,i].sum(),z,retain_graph=True)[0][:,i:i+1].detach()
                for i in range(3)]
    return u.detach(),components


def exact_terms(z,k):
    a,b=exact_parts(z.double(),k)
    return [-math.pi**2*(2*a+(k*k+1)*b),
            -math.pi**2*(a+k*k*b),
            -math.pi**2*(a+b)]


def curvature_report(model,points,k):
    _,predictions=autograd_terms(model,points)
    targets=exact_terms(points,k)
    pred=[v.double() for v in predictions]
    pred.append(pred[1]+pred[2])
    targets.append(targets[1]+targets[2])
    rms=lambda v:float(v.square().mean().sqrt())
    metrics={'residualRms':rms(pred[0]-pred[3])}
    for name,actual,truth in zip(('T','X','Y','Lap'),pred,targets):
        error=rms(actual-truth)
        metrics['curvature'+name]=error
        metrics['curvatureRelative'+name]=error/rms(truth)
    return metrics


def modal_series(model,k,with_timeline=False):
    a=torch.linspace(0,1,25)
    x,y=torch.meshgrid(a,a,indexing='ij')
    xy=torch.stack([x.flatten(),y.flatten()],dim=-1)
    w=torch.ones(len(a),dtype=torch.float64)
    w[0]=w[-1]=.5
    w=torch.outer(w,w).flatten()
    basis=[(i*math.pi*xy[:,0].double()).sin()*(math.pi*xy[:,1].double()).sin() for i in (1,k)]
    projection=torch.stack([w*p/(w*p.square()).sum() for p in basis])
    probes=torch.arange(1,12,2)/12
    x,y=torch.meshgrid(probes,probes,indexing='ij')
    probe_xy=torch.stack((x.flatten(),y.flatten()),dim=-1)
    trace,timeline=[],[]
    for frame in range(41):
        t=frame/40
        grid=torch.cat((torch.full((len(xy),1),t),xy),dim=1)
        with torch.no_grad():
            estimate=model(grid).flatten()
            coeff=projection@estimate.double()
        trace.append({'t':t,'reference1':.76*math.cos(math.pi*math.sqrt(2)*t),
                      'reference2':.24*math.cos(math.pi*math.sqrt(k*k+1)*t),
                      'predicted1':float(coeff[0]),'predicted2':float(coeff[1])})
        if with_timeline:
            points=torch.cat((torch.full((len(probe_xy),1),t),probe_xy),dim=1)
            timeline.append({'t':t,'relativeL2':base.relative_l2(estimate,exact(grid,k).flatten()),
                             **curvature_report(model,points,k)})
    return trace,timeline


def evaluate(model,data,k,representative):
    with torch.no_grad():
        z=data['test']; p=model(z); y=exact(z,k)
        early=z[:,0]<.67
        metrics={'relativeL2':base.relative_l2(p,y),'earlyL2':base.relative_l2(p[early],y[early]),
                 'lateL2':base.relative_l2(p[~early],y[~early]),
                 'initialMSE':float((model(data['checkInitial'])-exact(data['checkInitial'],k)).square().mean()),
                 'boundaryMSE':float(model(data['checkBoundary']).square().mean())}
    metrics.update(curvature_report(model,data['residualProbes'],k))
    trace,timeline=modal_series(model,k,representative)
    for idx in (1,2):
        metrics[f'mode{idx}MAE']=statistics.mean(abs(row[f'predicted{idx}']-row[f'reference{idx}']) for row in trace)
    assert all(math.isfinite(v) for v in metrics.values())
    return metrics,trace,timeline


def linear(layer):
    return {'weights':layer.weight.detach().tolist(),'bias':layer.bias.detach().tolist()}


def browser_network(model,kind):
    if kind in base.LABELS:
        encoding={'type':'raw','includeRaw':True}
        if kind=='fourier':
            encoding.update(type='fourier',matrix=model.frequencies.tolist())
        layers=[]
        for i,layer in enumerate(model.layers):
            name='linear' if i==len(model.layers)-1 else ('sine' if kind=='siren' else 'tanh')
            layers.append({**linear(layer),'omega':model.omegas[i],'activation':name})
        return {'kind':'mlp','inputEncoding':encoding,'layers':layers}
    if kind=='gated':
        return {'kind':'gated','u':linear(model.u),'v':linear(model.v),'h':linear(model.h),
                'gates':[linear(g) for g in model.gates],'out':linear(model.out)}
    # Compute the softplus of fp32 parameters in float64 for the JS evaluator.
    widths=F.softplus(model.raw_width.detach().double())+WIDTH_FLOOR
    return {'kind':'rbf','centers':model.centers.detach().tolist(),'widths':widths.tolist(),'out':linear(model.out)}


def fixture(model,kind,k):
    # Double precision provides a direct comparison to the browser's JS numbers.
    model=model.double()
    z=torch.tensor(base.FIXTURE_COORDINATES,dtype=torch.float64)
    u,(dtt,dxx,dyy)=autograd_terms(model,z)
    truth=exact_terms(z,k)
    rows=[]
    with torch.no_grad():
        for i,(t,x,y) in enumerate(z.tolist()):
            row={'t':t,'x':x,'y':y,'prediction':float(u[i]),'dtt':float(dtt[i]),'dxx':float(dxx[i]),'dyy':float(dyy[i]),
                 'residual':float(dtt[i]-dxx[i]-dyy[i]),'reference':float(exact(z[i:i+1],k)),
                 'trueDtt':float(truth[0][i]),'trueDxx':float(truth[1][i]),'trueDyy':float(truth[2][i])}
            if i<2 and kind=='rbf':
                phi=model.basis(z[i:i+1]).flatten()
                contribution=phi*model.out.weight.flatten()
                indices=[0,111,555,999,int(contribution.abs().argmax())]
                row['individual']=[{'index':j,'phi':float(phi[j]),'contribution':float(contribution[j])} for j in indices]
            if i<2 and kind=='gated':
                _,state=model.trace(z[i:i+1])
                row['gatedTrace']={key:value.flatten().tolist() for key,value in state.items()}
            rows.append(row)
    return rows


def verify_gaussian_derivatives(model):
    # Autograd of the original coordinate function supplies a separate velocity
    # and PDE residual; also compare parameter gradients of both squared losses.
    model=model.double()
    z=torch.tensor(base.FIXTURE_COORDINATES,dtype=torch.float64).requires_grad_(True)
    parameters=[model.centers,model.raw_width,model.out.weight]
    value=model(z)
    grad=torch.autograd.grad(value.sum(),z,create_graph=True)[0]
    d=[torch.autograd.grad(grad[:,i].sum(),z,create_graph=True)[0][:,i:i+1] for i in range(3)]
    auto_v,auto_r=grad[:,:1],d[0]-d[1]-d[2]
    fast_v,fast_r=model.derivative(z,'velocity'),model.derivative(z,'residual')
    auto_g=torch.autograd.grad(auto_v.square().mean()+auto_r.square().mean(),parameters)
    formula_g=torch.autograd.grad(fast_v.square().mean()+fast_r.square().mean(),parameters)
    mismatch=max(float((a-b).abs().max()) for a,b in zip([auto_v,auto_r]+list(auto_g),[fast_v,fast_r]+list(formula_g)))
    assert mismatch<5e-8, mismatch
    return mismatch


def load_state(root,case,kind,seed,legacy_times):
    if case=='smooth' and kind in base.LABELS:
        path=ROOT/'architecture_runs'/'checkpoints'/f'{kind}-seed{seed}.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        seconds=legacy_times[kind,seed]
    else:
        path=root/'representation_runs'/'checkpoints'/f'{case}-{kind}-{seed}.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        seconds=state['trainSeconds']
    model=model_for(kind,state['config'])
    model.load_state_dict(state['state_dict'])
    assert state['seed']==seed and state['steps']==base.STEPS
    return model.eval(), state, seconds


def evaluate_checkpoints(out,data):
    dest,web=out/'representation_runs',out/'web'
    web.mkdir(parents=True,exist_ok=True)
    configs=json.loads((dest/'configs.json').read_text())
    with (ROOT/'architecture_runs'/'results.csv').open() as source:
        legacy={(r['architecture'],int(r['seed'])):r for r in csv.DictReader(source)}
    legacy_times={key:float(r['trainSeconds']) for key,r in legacy.items()}
    pack={'version':1,'representativeSeed':52,'seeds':list(base.INIT_SEEDS),'observations':data['obs'].tolist(),'cases':{}}
    rows,traces,parity,rbf_errors=[],[],{},[]
    for case,k in CASES.items():
        # Independently validate the case definition, analytic curvature and
        # projection normalisation before reporting any model's discrepancy.
        check=data['residualProbes'][:12].double()
        _,reference_hessian=autograd_terms(lambda z: exact(z,k), check)
        assert all(torch.allclose(a,b,rtol=1e-10,atol=1e-10)
                   for a,b in zip(reference_hessian,exact_terms(check,k)))
        analytic_modes,_=modal_series(lambda z: exact(z,k),k)
        assert max(abs(row[f'predicted{i}']-row[f'reference{i}'])
                   for row in analytic_modes for i in (1,2))<1e-5
        targets,_=training_targets(data,k)
        case_record={'id':case,'secondaryMode':k,'observedValues':targets.flatten().tolist(),'models':{}}
        pack['cases'][case]=case_record
        parity[case]={}
        for kind in LABELS:
            group=[]
            for seed in base.INIT_SEEDS:
                model,state,seconds=load_state(out,case,kind,seed,legacy_times)
                params=sum(p.numel() for p in model.parameters())
                representative=seed==52
                metrics,trace,timeline=evaluate(model,data,k,representative)
                rows.append({'case':case,'architecture':kind,'seed':seed,'parameters':params,'trainSeconds':seconds,**metrics})
                traces.extend({'case':case,'architecture':kind,'seed':seed,**item} for item in trace)
                group.append({'seed':seed,'metrics':metrics,'trainSeconds':seconds})
                if case=='smooth' and kind in base.LABELS:
                    for key in ('relativeL2','earlyL2','lateL2','residualRms','mode1MAE','mode2MAE'):
                        assert abs(metrics[key]-float(legacy[kind,seed][key]))<3e-6, (kind,seed,key)
                if representative:
                    case_record['models'][kind]={'id':kind,'label':LABELS[kind],'parameters':params,'network':browser_network(model,kind),
                                'history':state['history'],'modeTrace':trace,'timeline':timeline,'metrics':metrics,'training':configs[kind]}
                    parity[case][kind]=fixture(model,kind,k)
                    if kind=='rbf':
                        rbf_errors.append(verify_gaussian_derivatives(model))
            rec=case_record['models'][kind]
            rec['runs']=group
            rec['summary']={key:{'mean':statistics.mean(row['metrics'][key] for row in group),
                                 'sampleSD':statistics.stdev(row['metrics'][key] for row in group)} for key in group[0]['metrics']}
    protocol={'version':1,'cases':CASES,'seedList':list(base.INIT_SEEDS),'representativeSeed':52,'steps':1250,'c':1,
              'lossWeights':{'observation':4,'initial':2,'boundary':1.5,'velocity':.22,'physics':.3},
              'widthFloor':WIDTH_FLOOR,'rbfGrid':RBF_GRID,'rbfBasis':'exp(-||z-mu||²/(2 sigma²)), sigma=softplus(raw)+0.025; free learnable centers initialized at midpoints of a 10x10x10 grid; weighted sum and bias.',
              'gated':'U,V,H0=tanh(Az+b) from separate layers, 46 units. Twice G=tanh(WH+b); H=(1-G)*U+G*V. Scalar linear output.',
              'seedData':'Exact same coordinates, noise, IC/BC, and 112 collocation points/update from architecture_runs/shared_inputs.pt and train_architectures.build_protocol_data().',
              'existing':'9 saved smooth tanh/Fourier/SIREN checkpoints reused; 21 additional formal checkpoints.',
              'metrics':'1200 fixed held-out space-time positions, early t<0.67 and late t>=0.67; 180 independent derivative probes. Curvature* = RMSE against analytic second derivatives; curvatureRelative* = derivative RMSE divided by RMS of analytic derivative.',
              'timeline':'41 evenly spaced times; 25x25 field grid and 6x6 derivative probes at odd indices /12. Curvature relative normalized separately in each frame; raw metrics assess absolute mismatch.',
              'modes':'Discrete trapezoid spatial projection over a 25x25 grid and 41 times. Mode 2 means higher spatial mode k=2 or k=6 according to the case.',
              'selection':'Original three recipes fixed at smooth pilot values; gated LR and RBF initial width selected by smallest validation relative L2 for smooth only, seed 71, 400 steps, 1000 independent points. Fixed settings then used on both smooth and higher.',
              'configs':configs,'newCandidates':PILOT_OPTIONS,'torch':str(torch.__version__),'python':platform.python_version(),
              'gaussianDerivativeAndParameterGradientCheckMaxAbs':max(rbf_errors)}
    base.save_json(dest/'protocol.json',protocol)
    base.save_json(dest/'parity.json',parity)
    base.write_csv(dest/'results.csv',rows)
    base.write_csv(dest/'modal_traces.csv',traces)
    temp=web/'representation_data.js.tmp'
    temp.write_text('window.REPRESENTATION_DATA = '+json.dumps(pack,separators=(',',':'),allow_nan=False)+';\n')
    temp.replace(web/'representation_data.js')
    for case in CASES:
        print(case,[(kind,round(100*pack['cases'][case]['models'][kind]['summary']['relativeL2']['mean'],2)) for kind in LABELS],flush=True)
    print(f'Verified {len(rows)} formal models. Maximum Gaussian derivative/parameter gradient mismatch {max(rbf_errors):.2e}.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=ROOT)
    parser.add_argument('--evaluate-only',action='store_true',help='Rebuild exports/verify from previously trained checkpoints')
    args=parser.parse_args()
    root=args.output_root.resolve()
    inputs=base.build_protocol_data()
    if not args.evaluate_only:
        train_checkpoints(root,inputs)
    evaluate_checkpoints(root,inputs)
