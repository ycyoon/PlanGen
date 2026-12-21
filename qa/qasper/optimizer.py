import torch


class Optimizer:
    def __init__(self, params):
        self.params = list(params)
        self.master = [p.detach().float().clone().requires_grad_() for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=5e-5, betas=(0.9, 0.95), weight_decay=0)

    def zero(self):
        self.opt.zero_grad(set_to_none=True)
        for p in self.params:
            p.grad = None

    def accumulate(self):
        for p, m in zip(self.params, self.master):
            assert p.grad is not None and torch.isfinite(p.grad).all()
            if m.grad is None:
                m.grad = p.grad.detach().float().clone()
            else:
                m.grad.add_(p.grad.detach().float())
            p.grad = None

    @torch.no_grad()
    def step(self, lr):
        for g in self.opt.param_groups:
            g["lr"] = lr
        norm = torch.nn.utils.clip_grad_norm_(self.master, 1, error_if_nonfinite=True)
        self.opt.step()
        for p, m in zip(self.params, self.master):
            p.copy_(m)
        return float(norm)
