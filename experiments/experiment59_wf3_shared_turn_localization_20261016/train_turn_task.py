"""Eight-position task with shared node readout and archived DAB excitation."""
from pathlib import Path
import csv
import json
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'experiment58_wf3_pretrained_task_20261016'))
import run_task as prior

LABELS = ['healthy', 'P1', 'P2', 'P3', 'P4', 'S1', 'S2', 'S3', 'S4']


def setup():
    t = np.load(HERE / 'position_teachers.npz')
    cs = np.concatenate((t['C0'][None], t['C']))
    ls = np.concatenate((t['L0'][None], t['L']))
    replay = prior.module_from_file('position_dab_replay', HERE.parent / 'experiment55_wf1_comsol_dab_replay_20261016' / 'run_replay.py')
    voltage, f0, window = replay.voltage_window()
    harmonics = 1 + 2 * np.rint(np.linspace(0, 35, 16)).astype(int)
    voltage, frequencies = voltage[harmonics], f0 * harmonics
    r = np.r_[np.full(4, .01125), np.full(4, .01325)]
    z = np.tile(np.array([-1.875, -.625, .625, 1.875]) * .001, 2)
    winding = np.r_[-np.ones(4), np.ones(4)]
    c, l = cs[0], ls[0]
    node = np.column_stack((winding, r / .02, z / .005,
                            np.log1p(np.diag(l) / 1e-6), np.log1p(c.sum(1) / 1e-11)))
    edge = np.zeros((8, 8, 6))
    for i in range(8):
        for j in range(8):
            edge[i, j] = [np.log1p(max(-c[i, j], 0) / 1e-11), np.arcsinh(l[i, j] / 1e-6),
                          (r[j] - r[i]) / .002, (z[j] - z[i]) / .005,
                          float(winding[i] == winding[j]), float(abs(i-j) == 1 and winding[i] == winding[j])]
    graph = tuple(torch.tensor(a, dtype=torch.float32)[None] for a in (node, edge, np.ones((8, 8))-np.eye(8)))
    return replay.network, cs, ls, voltage, frequencies, graph, window


def features(current, baseline, voltage, frequencies, noise):
    sensor = 1 / (1 + 1j * frequencies[:, None] / 50e6)
    obs = np.column_stack((voltage / 500, (sensor * (current-baseline) + noise) / 50))
    return np.r_[obs.real.ravel(), obs.imag.ravel()]


def generate(network, cs, ls, voltage, frequencies):
    baseline = prior.response(network, cs[0], ls[0], voltage, frequencies)
    raw, labels, signed, kinds, splits = [], [], [], [], []
    for split, healthy_count, event_count in ((0, 128, 64), (1, 32, 16), (2, 64, 32)):
        rng = np.random.default_rng(59010 + split)
        for kind in range(17):
            for _ in range(healthy_count if kind == 0 else event_count):
                alpha = 0 if kind == 0 else rng.uniform(.15, 1)
                cur = prior.response(network, cs[0]+alpha*(cs[kind]-cs[0]), ls[0]+alpha*(ls[kind]-ls[0]), voltage, frequencies)[0]
                noise = 1e-5 * (rng.normal(size=cur.shape) + 1j*rng.normal(size=cur.shape))
                raw.append(features(cur, baseline[0], voltage, frequencies, noise))
                labels.append(0 if kind == 0 else (kind-1)//2+1)
                signed.append(0 if kind == 0 else alpha*(-1 if kind % 2 else 1))
                kinds.append(kind); splits.append(split)
        print('DATA_SPLIT', split, len(raw), flush=True)
    raw = np.asarray(raw, dtype=np.float32)
    splits = np.asarray(splits)
    mean, std = raw[splits == 0].mean(0), raw[splits == 0].std(0)
    std = np.where(std > 1e-10, std, 1)
    x = (raw-mean)/std
    labels, signed, kinds = np.asarray(labels), np.asarray(signed, dtype=np.float32), np.asarray(kinds)
    np.savez_compressed(HERE/'dataset.npz', x=x, raw=raw, label=labels, signed_amplitude=signed,
                        kind=kinds, split=splits, mean=mean, std=std)
    np.savez_compressed(HERE/'teacher_states.npz', C=cs, L=ls, voltage=voltage, frequencies=frequencies)
    return x, labels, signed, kinds, splits, mean, std, baseline


class SharedTaskModel(prior.TaskModel):
    def __init__(self, graph):
        super().__init__(graph)
        del self.head
        self.node_head = nn.Sequential(nn.LayerNorm(800), nn.Linear(800, 128), nn.SiLU(), nn.Linear(128, 2))
        self.healthy_head = nn.Sequential(nn.LayerNorm(400), nn.Linear(400, 1))

    def forward(self, wave):
        b = len(wave)
        h = self.encoder(self.node.expand(b,-1,-1), self.edge.expand(b,-1,-1,-1), self.adjacency.expand(b,-1,-1), wave)
        pooled = h.mean(1)
        outputs = self.node_head(torch.cat((h, pooled[:,None].expand(-1,8,-1)), -1))
        return torch.cat((self.healthy_head(pooled), outputs[:,:,0]), 1), outputs[:,:,1]


def objective(model, x, labels, signed):
    logits, amplitudes = model(x)
    changed = labels > 0
    regression = F.mse_loss(amplitudes[changed, labels[changed]-1], signed[changed]) if changed.any() else amplitudes.sum()*0
    if (~changed).any():
        regression = regression + .1 * amplitudes[~changed].square().mean()
    return F.cross_entropy(logits, labels) + 4*regression


def train(x, labels, signed, splits, graph):
    torch.manual_seed(5901); torch.set_num_threads(4); torch.set_float32_matmul_precision('high')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SharedTaskModel(graph).to(device)
    x, labels, signed = torch.tensor(x,device=device), torch.tensor(labels,device=device), torch.tensor(signed,device=device)
    ids = torch.tensor(np.flatnonzero(splits == 0),device=device)
    val = torch.tensor(np.flatnonzero(splits == 1),device=device)
    backbone = list(model.encoder.backbone.parameters()); backbone_ids = {id(p) for p in backbone}
    opt = torch.optim.AdamW([{'params':backbone,'lr':1e-5}, {'params':[p for p in model.parameters() if id(p) not in backbone_ids],'lr':1e-3}],weight_decay=1e-5)
    model.encoder.backbone.requires_grad_(False)
    best, stale, best_state, history = float('inf'), 0, None, []
    start = time.monotonic(); stop = 'epoch_limit'
    for epoch in range(150):
        if epoch == 10: model.encoder.backbone.requires_grad_(True)
        model.train(); losses = []
        for batch in ids[torch.randperm(len(ids),device=device)].split(32):
            opt.zero_grad(set_to_none=True)
            loss = objective(model,x[batch],labels[batch],signed[batch])
            if not bool(torch.isfinite(loss)): raise RuntimeError('nonfinite loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True); opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            vl = float(objective(model,x[val],labels[val],signed[val]))
            accuracy = float((model(x[val])[0].argmax(1) == labels[val]).float().mean())
        row = dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=vl,validation_accuracy=accuracy,elapsed_s=time.monotonic()-start)
        history.append(row)
        if vl < best-1e-5:
            best, best_epoch, stale = vl, epoch, 0
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(best_state,HERE/'best_model.pt')
        else: stale += 1
        if epoch % 5 == 0: print(json.dumps(row),flush=True)
        if stale >= 25: stop='validation_early_stop'; break
        if time.monotonic()-start >= 600: stop='training_time_limit'; break
    write_csv('training_history.csv',history)
    model.load_state_dict(best_state); model.eval()
    return model, dict(seed=5901,device=device,torch=torch.__version__,epochs=len(history),best_epoch=best_epoch,best_validation_loss=best,seconds=time.monotonic()-start,stop_reason=stop)


def write_csv(name, rows):
    with (HERE/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def evaluate(model,x,labels,signed,kinds,network,cs,ls,voltage,frequencies,baseline):
    with torch.no_grad():
        logits, amps = model(torch.tensor(x,device=next(model.parameters()).device))
        probs=logits.softmax(1).cpu().numpy(); amps=amps.cpu().numpy()
    pred=probs.argmax(1); rows=[]; confusion=np.zeros((9,9),dtype=int)
    for i,(truth,guess,amount,kind) in enumerate(zip(labels,pred,signed,kinds)):
        guess_amount=0 if guess == 0 else float(np.clip(amps[i,guess-1],-1,1))
        guess_kind=0 if guess == 0 else 1+2*(guess-1)+int(guess_amount >= 0)
        true=prior.response(network,cs[0]+abs(amount)*(cs[kind]-cs[0]),ls[0]+abs(amount)*(ls[kind]-ls[0]),voltage,frequencies)
        estimated=prior.response(network,cs[0]+abs(guess_amount)*(cs[guess_kind]-cs[0]),ls[0]+abs(guess_amount)*(ls[guess_kind]-ls[0]),voltage,frequencies)
        target=np.zeros(8); estimate=np.zeros(8)
        if truth: target[truth-1]=amount
        if guess: estimate[guess-1]=guess_amount
        row=dict(sample=i,true_position=LABELS[truth],predicted_position=LABELS[guess],signed_amplitude=float(amount),predicted_signed_amplitude=guess_amount,
                 confidence=float(probs[i].max()),position_correct=bool(truth == guess),joint_correct=bool(truth == guess and (truth == 0 or np.sign(amount) == np.sign(guess_amount))),coordinate_l2=float(np.linalg.norm(target-estimate)))
        for name,slot in [('turn_voltage',1),('net_displacement',2)]:
            error=np.linalg.norm(estimated[slot]-true[slot]); change=np.linalg.norm(baseline[slot]-true[slot])
            row[name+'_nrmse']=float(error/max(np.linalg.norm(true[slot]),1e-30))
            row['healthy_'+name+'_nrmse']=float(change/max(np.linalg.norm(true[slot]),1e-30))
            row[name+'_change_relative_error']=float(error/max(change,1e-30)) if truth else 0.
        rows.append(row); confusion[truth,guess]+=1
    changed=labels>0; healthy=~changed
    scores=dict(samples=len(labels),position_accuracy=float(np.mean(pred == labels)),fault_position_accuracy=float(np.mean(pred[changed] == labels[changed])),
                fault_joint_position_sign_accuracy=float(np.mean([r['joint_correct'] for r,y in zip(rows,labels) if y])),
                healthy_false_update_count=int(np.sum(pred[healthy] != 0)),healthy_count=int(healthy.sum()),confusion_labels=LABELS,confusion=confusion.tolist(),
                per_position_accuracy={LABELS[j]:float(np.mean(pred[labels == j] == j)) for j in range(9)})
    for key in ['coordinate_l2','turn_voltage_nrmse','healthy_turn_voltage_nrmse','net_displacement_nrmse','healthy_net_displacement_nrmse','turn_voltage_change_relative_error','net_displacement_change_relative_error']:
        values=np.array([r[key] for r in rows])[changed]
        scores[key]=dict(mean=float(values.mean()),p95=float(np.quantile(values,.95)))
    return rows,scores


def main():
    start=time.monotonic(); network,cs,ls,voltage,frequencies,graph,window=setup()
    x,labels,signed,kinds,splits,mean,std,baseline=generate(network,cs,ls,voltage,frequencies)
    model,training=train(x,labels,signed,splits,graph)
    test=splits == 2
    rows,scores=evaluate(model,x[test],labels[test],signed[test],kinds[test],network,cs,ls,voltage,frequencies,baseline)
    write_csv('test_cases.csv',rows)
    raw=np.stack([features(prior.response(network,c,l,voltage,frequencies)[0],baseline[0],voltage,frequencies,0) for c,l in zip(cs,ls)])
    endpoint_labels=np.r_[0,np.repeat(np.arange(1,9),2)]
    endpoint_signed=np.r_[0,np.tile([-1.,1.],8)]
    endpoint_rows,endpoint_scores=evaluate(model,(raw.astype(np.float32)-mean)/std,endpoint_labels,endpoint_signed,np.arange(17),network,cs,ls,voltage,frequencies,baseline)
    write_csv('endpoint_cases.csv',endpoint_rows)
    summary=dict(status='eight_position_shared_readout_training_completed',training=training,test=scores,endpoints=endpoint_scores,dab_window=window,frequencies_Hz=frequencies.tolist(),
                 dataset_counts={str(k):int(np.sum(splits == k)) for k in range(3)},script_sha256=prior.sha(__file__),source_encoder_sha256=prior.sha(prior.PREVIOUS/'pretrained_circuit_encoder.pt'),
                 teacher_manifest_sha256=prior.sha(HERE/'teacher_manifest.json'),seconds=time.monotonic()-start,
                 scope='single seed; all eight positions seen in training; new amplitude/noise only; 8 reflected endpoints derived, not independent FEM',
                 not_claimed=['pretraining gain over scratch','unseen location or geometry generalization','hardware validation','physical accuracy of interpolated intermediate displacements','closed loop DAB'])
    (HERE/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=True,indent=2),flush=True)


if __name__ == '__main__':
    main()
