"""Extract the first three held-out responses per task, pool 0 (not selected by shift)."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from operator_tasks.tasks import OperatorTask

ROOT = Path(__file__).resolve().parent


def main():
    fields = {}
    for task in ('burgers','darcy'):
        p = ROOT/'results/alpha_recalibration/formal'/task
        cfg = json.loads((p/'protocol.json').read_text())['base']
        ident = json.loads((p/'seed_0_calibration.json').read_text())['identity']
        if task == 'burgers':
            op = OperatorTask(task, **{k:cfg[k] for k in (
                'n_sensors','output_grid','n_modes','viscosity','condition_scale')})
            seed = int(np.random.SeedSequence([2026112800,0,2]).generate_state(1)[0])
            x = np.ascontiguousarray(op.sample_conditions(400,seed))
            h = hashlib.sha256(str((x.shape,x.dtype.str)).encode())
            h.update(memoryview(x).cast('B'))
            assert h.hexdigest()==ident['hashes'][2][0]
            from experiment_bin_control import predict_bins, allocate, seedof
            from util.input_matched_geometry import normalized_input_cost, input_profile
            # Replay one pre-specified evaluation allocation, never select by outcome.
            refs=op.solve_batch(op.sample_conditions(1060,seedof(613407,0))[:160])
            y=op.solve_batch(x)
            lab=predict_bins(refs.astype(float),y.astype(float),10,0)
            rec=json.loads((p/'seed_0_calibration.json').read_text())
            alpha=rec['choices']['dense13']['solution'][2]
            groups=allocate(lab,10,10,alpha,seedof(0,2,0,290))
            counts=np.stack([np.bincount(lab[g],minlength=10) for g in groups])
            assert np.all(counts.sum(1)==40)
            cost=normalized_input_cost(y)
            w=np.zeros((10,10))
            for i in range(10):
                for j in range(i+1,10):
                    w[i,j]=w[j,i]=input_profile(cost,groups[[i,j]])[0]
            scan=json.loads((p/'seed_0_evaluation.json').read_text())['scan']
            row=next(r for r in scan if r['method']=='solution' and r['alpha']==alpha and r['rep']==0)
            np.testing.assert_allclose(w[np.triu_indices(10,1)].mean(),row['yw'],rtol=1e-6)
            fields.update(counts=counts, pair_w1=w, chosen_alpha=alpha, example_shift=row['excess'])
            refbins=predict_bins(refs.astype(float),refs.astype(float),10,0)
            reps=[]
            for b in range(10):
                candidates=refs[refbins==b]
                reps.append(candidates[np.linalg.norm(candidates-candidates.mean(0),axis=1).argmin()])
            fields['reference_bins']=np.array(reps).reshape(10,op.output_grid,op.output_grid).transpose(0,2,1)
            fields[task]=y[:3].reshape(3,op.output_grid,op.output_grid).transpose(0,2,1)
        else:
            ids = ident['ids'][2][:3]
            ds = cfg['dataset']
            with h5py.File(ROOT/ds['path']) as h:
                s=ds['spatial_stride']
                fields[task]=np.stack([h['tensor'][i,-1,::s,::s].T for i in ids])
            fields['darcy_ids']=ids
    out=ROOT/'output/fig2_calibration'
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'held_out_fields.npz',**fields)


if __name__=='__main__':
    main()
