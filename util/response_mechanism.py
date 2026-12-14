"""Exact pooled-bin gradient accounting at a shared initialization."""
import numpy as np
import torch
from scipy.stats import t

from experiment_c3 import one_partition
from real_world import training as tr
from util.schedules import round_learning_rate


def coordinates(parts):
    # Inner products are real Euclidean, including both FNO components.
    return torch.cat([(torch.view_as_real(v.resolve_conj()) if v.is_complex() else v)
                      .detach().reshape(-1) for v in parts])


def decomposition(clients, prototypes, proportions, weights):
    """Gradients have rows indexed by client and bin respectively."""
    p = weights.double()
    q = proportions.double()
    delta = q - p @ q
    acc = np.zeros(6)
    # Bound transient double-precision storage for Fourier operators.
    for g, mu in zip(clients.split(65536, 1), prototypes.split(65536, 1)):
        g, mu = g.double(), mu.double()
        centre = p @ g
        diff = g - centre
        mix = delta @ mu
        res = g - q @ mu
        def dot(x, y):
            return (x*y).sum(1) @ p
        acc += torch.stack([dot(diff, diff), dot(mix, mix), dot(res, res),
                            2*dot(mix, res), dot(g, g), (p @ res).square().sum()]).cpu().numpy()
    hg, hm, hr, hc, energy, drift = acc
    den = max(energy, 1.e-12)
    err = abs(hg-hm-hr-hc)/den
    if not np.isfinite(acc).all() or drift/den > 1.e-7 or err > 1.e-6:
        raise ValueError(f'Gradient identity failed: centre={drift/den}, closure={err}')
    return dict(H_g=hg, H_mix=hm, H_res=hr, H_cross=hc, gradient_energy=energy,
                V_g=hg/den, V_mix=hm/den, V_res=hr/den, V_cross=hc/den,
                closure_error=err, pooled_residual_sq_rel=drift/den)


class InitialProbe:
    """Reuse bin gradients across allocations; never update the reference model."""
    def __init__(self, model, train, cfg, seed, partitions):
        self.model, self.cfg, self.seed = model, cfg, seed
        self.device = next(model.parameters()).device
        self.x, self.y = train
        self.state = tr._state(model)
        self.bank = {}
        for name, labels in partitions.items():
            _, ids = np.unique(labels, return_inverse=True)
            ids = ids.reshape(-1)
            if len(ids) != len(self.x):
                raise ValueError('Incorrect bin label length')
            self.bank[name] = ids, torch.stack([self.mean_grad(np.flatnonzero(ids == i))
                                               for i in range(ids.max()+1)])

    def mean_grad(self, ix):
        model, bs = self.model, self.cfg['batch_size']
        model.train()
        model.zero_grad(set_to_none=True)
        for offset in range(0, len(ix), bs):
            j = ix[offset:offset+bs]
            x, y = [torch.as_tensor(a[j], dtype=torch.float32, device=self.device)
                    for a in (self.x, self.y)]
            ((model(x)-y).square().mean()*(len(j)/len(ix))).backward()
        return coordinates(p.grad for p in model.parameters()).cpu()

    def measure(self, groups):
        groups = [np.asarray(g, dtype=np.int64) for g in groups]
        if min(map(len, groups)) < 1 or not np.array_equal(
                np.sort(np.concatenate(groups)), np.arange(len(self.x))):
            raise ValueError('Groups must be nonempty and exhaustive')
        self.model.load_state_dict(self.state)
        grads = torch.stack([self.mean_grad(j) for j in groups])
        weights = torch.tensor(list(map(len, groups)), dtype=torch.double)/len(self.x)
        out = {}
        for name, (labels, mu) in self.bank.items():
            q = np.stack([np.bincount(labels[g], minlength=len(mu))/len(g) for g in groups])
            out[name] = decomposition(grads, mu, torch.from_numpy(q), weights)
        del grads
        # Reuse FedAvg round-one minibatch positions; support unequal sizes.
        from experiment_c3 import vector
        cfg = dict(self.cfg, lr=round_learning_rate(self.cfg, 0))
        batches = [np.array(list(tr._batch_indices(len(g), cfg['batch_size'], cfg['local_steps'],
                           np.random.RandomState(self.seed+1009*(i+1))))) for i,g in enumerate(groups)]
        tensors = [torch.as_tensor(a, device=self.device, dtype=torch.float32) for a in (self.x, self.y)]
        self.model.load_state_dict(self.state)
        update = one_partition(self.model, self.state, vector(self.model), *tensors, groups, batches, cfg)
        self.model.load_state_dict(self.state)
        return {name: dict(values, **update) for name, values in out.items()}


def interval(values):
    x = np.asarray(values, float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Empty or non-finite contrast')
    m = x.mean()
    h = t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else None
    return dict(n=len(x), mean=m, positive=int(sum(x>0)),
                ci_low=None if h is None else m-h, ci_high=None if h is None else m+h)
