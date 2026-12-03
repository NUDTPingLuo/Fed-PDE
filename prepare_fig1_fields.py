"""Rebuild spatial summaries from the frozen partitions (no model training)."""
import csv
import json
from pathlib import Path
import numpy as np
import yaml
from experiment import make_task
from geometry_main import array_hash
from real_world.benchmark import _normalize_data
from real_world.datasets import load_public_dataset
from util.io_utils import load_config
from util.partitioning import cluster_solution_responses, partition_clients, client_bin_count_matrix


def main():
    root = Path(__file__).resolve().parent
    out = root/'output/fig1_four_panels'
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((root/'results/input_matched_geometry_pool1536_v3/darcy/partitions/seed_0.json').read_text())
    cfg = yaml.safe_load((root/'config/real_darcy.yaml').read_text())
    data = _normalize_data(load_public_dataset(cfg['dataset']))
    maps = []
    for k in ['train_x','train_y']:
        field = data[k]
        assert array_hash(field) == frozen['specification']['train_hashes'][k]
        for arm in ['low','high']:
            ids = frozen['arms'][arm]['indices']
            assert sorted(sum(ids, [])) == list(range(len(field)))
            maps.append(np.std([field[g,0].mean(0) for g in ids], axis=0))
    cfg = load_config(root/'config/config_burgers.yaml')
    cfg['viscosity'] = .005
    task = make_task(cfg)
    y = task.solve_batch(task.sample_conditions(cfg['sampling_pool_size'], cfg['seed_base']+10000))
    b = cluster_solution_responses(y,cfg['n_bins'],cfg['seed_base']+20000)
    groups,_,_ = partition_clients(b.labels,cfg['n_clients'],.1,cfg['min_client_samples'],cfg['seed_base']+30000)
    counts = client_bin_count_matrix(b.labels,groups,cfg['n_bins'])
    raw = next((root/'results/ablation_viscosity/burgers').glob('*0p005*alpha_seed_raw.csv'))
    with raw.open() as f:
        row = next(z for z in csv.DictReader(f) if float(z['severity_value'])==.1 and int(z['seed'])==0)
    assert np.array_equal(counts,[[int(t) for t in col.split(';')] for col in row['client_bin_counts'].split('|')])
    reps = []
    for i in range(cfg['n_bins']):
        ix=np.flatnonzero(b.labels==i)
        reps.append(ix[np.linalg.norm(y[ix]-y[ix].mean(0),axis=1).argmin()])
    centered=y-y.mean(0)
    val,vec=np.linalg.eigh(centered@centered.T)
    np.savez_compressed(out/'panel_fields.npz', maps=maps, rep_ids=reps,
        fields=y[reps].reshape(10,cfg['output_grid'],cfg['output_grid']), labels=b.labels,
        pcs=vec[:,-2:]*np.sqrt(val[-2:]),counts=counts)


if __name__ == '__main__':
    main()
