"""Reproducible counterexample: train a PINN with an incorrect PDE wave speed.

The reference field satisfies u_tt = u_xx + u_yy, c_true=1.0.
This run uses the same network, seed, observations, sampling schedule,
initial/boundary loss terms, optimization and 1250-step budget as the
published PINN prototype model at lambda_physics=0.3, but trains with
u_tt = c_assumed**2 (u_xx + u_yy).
"""
import json
from pathlib import Path
import torch
from train_models import make_model, samples, exact, arrays, diagnostics

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)
ASSUMED_C = 0.55
LAMBDA = 0.3
SEED = 52
STEPS = 1250


def physics_residual_assumed(model, points, assumed_c):
    z = points.detach().clone().requires_grad_(True)
    u = model(z)
    grad = torch.autograd.grad(u, z, torch.ones_like(u), create_graph=True)[0]
    hess = []
    for i in range(3):
        hess.append(torch.autograd.grad(grad[:, i:i+1], z,
                    torch.ones_like(grad[:, i:i+1]), create_graph=True,
                    retain_graph=True)[0][:, i:i+1])
    return hess[0] - assumed_c**2 * (hess[1] + hess[2])


def main():
    torch.manual_seed(SEED)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    obs, targets, ic, bc, vi = samples()
    history = []
    for step in range(STEPS):
        opt.zero_grad()
        loss_data = ((model(obs) - targets)**2).mean()
        loss_ic = ((model(ic) - exact(ic))**2).mean()
        loss_bc = (model(bc)**2).mean()
        z0 = vi.detach().clone().requires_grad_(True)
        u0=model(z0)
        v0 = torch.autograd.grad(u0, z0, torch.ones_like(u0), create_graph=True)[0][:, 0:1]
        loss_iv = (v0**2).mean()
        points = torch.rand(112,3)
        loss_physics = (physics_residual_assumed(model, points, ASSUMED_C)**2).mean()
        total = 4*loss_data + 2*loss_ic + 1.5*loss_bc + .22*loss_iv + LAMBDA*loss_physics
        total.backward()
        opt.step()
        if step%25==0 or step==STEPS-1:
            history.append([step+1, round(float(total.detach()),6), round(float(loss_data.detach()),6), round(float(loss_physics.detach()),6)])
    torch.manual_seed(819)
    metrics = diagnostics(model)
    # Important: diagnostics() calculates residual of the true PDE c=1, not the incorrect one.
    # diagnostics() uses 1,200 evaluation coordinates followed by 180 residual probes.
    # Reuse that exact set of 180 probes to compare the assumed and true PDE residuals fairly.
    torch.manual_seed(819)
    _ = torch.rand(1200,3)
    matched_residual_points = torch.rand(180,3)
    wrong_assumed_rms = float(torch.sqrt(torch.mean(physics_residual_assumed(model, matched_residual_points, ASSUMED_C).detach()**2)))
    export = {
        'id':'wrong', 'label':'PINN · incorrect wave speed',
        'lambda':LAMBDA,'assumedWaveSpeed':ASSUMED_C,
        'layers':arrays(model),'history':history,'metrics':metrics,
        'assumedResidualRms':round(wrong_assumed_rms,4),
        'note':'Trained with incorrect assumed c=0.55; all evaluated prediction errors use the true reference c=1.0.'
    }
    torch.save({'model_state_dict':model.state_dict(), 'lambda_physics':LAMBDA,
                'assumedWaveSpeed':ASSUMED_C,'loss_history':history,
                'note':export['note']}, ROOT/'checkpoints'/'wrong.pt')
    (ROOT/'web'/'wrong_model_data.js').write_text('window.PINN_WRONG_MODEL = ' + json.dumps(export,separators=(',',':')) + ';\n')
    print('NEW WRONG-PHYSICS MODEL', metrics,'wrong-assumed RMS',round(wrong_assumed_rms,4))

if __name__=='__main__':main()
