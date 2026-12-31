"""Group-relative advantages and asymmetric clipping (Supplementary Table S6)."""

import torch


def advantages(rewards, groups):
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim != 1 or len(groups) != len(r) or not len(r) or not torch.isfinite(r).all():
        raise ValueError("Finite rewards and aligned group ids required")
    result = torch.empty_like(r)
    for group in set(groups):
        indices = [i for i, key in enumerate(groups) if key == group]
        if len(indices) != 8:
            raise ValueError("Each prompt needs eight independent rollouts")
        x = r[indices]
        result[indices] = (x - x.mean()) / (x.std(correction=1) + 1e-6)
    return result.detach()


def clipped_loss(logp, old_logp, ref_logp, advantage, *, beta=0.005):
    if logp.ndim != 1 or not len(logp) or any(x.shape != logp.shape for x in (old_logp, ref_logp)):
        raise ValueError("Aligned response-token log probabilities required")
    if not all(torch.isfinite(x).all() for x in (logp, old_logp, ref_logp)):
        raise ValueError("Nonfinite log probability")
    current = logp.float()
    ratio = (current - old_logp.detach().float()).clamp(-20, 20).exp()
    a = torch.as_tensor(advantage, device=current.device).detach()
    pg = -torch.minimum(ratio * a, ratio.clamp(0.80, 1.28) * a).mean()
    delta = (ref_logp.detach().float() - current).clamp(-20, 20)
    kl = (torch.expm1(delta) - delta).mean()
    return pg + beta * kl, {"policy": float(pg.detach()), "kl": float(kl.detach())}
