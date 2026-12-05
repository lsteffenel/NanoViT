import math

import torch

from models.nanovit import gated_mvit_block


class CarvingController:
    """Model Carving (arXiv:2611.27962) adapted to image classification.

    Each gated block u carries a pressure pi_u = lambda * ln(1 + rho * phi_u / (1 - phi_u)),
    where rho is the remaining fraction of the training image budget and phi_u the fraction
    of per-image FLOPs of block u. Gates receive a log penalty (pi/ln20) * ln(g), applied
    outside autograd: after each optimizer step we subtract P'(g)/(sqrt(s_hat)+eps) from the
    gate (Adam denominator of the gate, as in the paper) and clip the gate to 0. A gate at 0
    deactivates its block (skipped in forward, so real FLOP saving). Pressure is switched off
    during the warmup epochs and the final LR cooldown (last 20% of epochs).
    """

    def __init__(self, model, total_images, lam, images_per_iter, ln_margin=20.0, input_size=256, device="cpu",
                 warmup_epochs=5):
        self.model = model
        self.blocks = [m for m in model.modules() if isinstance(m, gated_mvit_block)]
        self.gates = [m.gate for m in self.blocks]
        self.total_images = float(total_images)
        self.images_per_iter = float(images_per_iter)
        self.lam = float(lam)
        self.ln_margin = float(ln_margin)
        self.warmup_epochs = int(warmup_epochs)
        self.gate_opt = None
        self.phi = self._flop_fractions(input_size, device)

    def _flop_fractions(self, input_size, device):
        n = max(len(self.blocks), 1)
        try:
            from fvcore.nn import FlopCountAnalysis
            x = torch.ones(1, 3, input_size, input_size, device=device)
            was_training = self.model.training
            self.model.eval()
            flops = FlopCountAnalysis(self.model, x)
            by = flops.by_module()
            total = flops.total()
            if was_training:
                self.model.train()
            named = dict(self.model.named_modules())
            phi = []
            for b in self.blocks:
                key = next(k for k, v in named.items() if v is b)
                phi.append(by.get(key, 0.0) / max(total, 1e-9))
            s = sum(phi)
            return [p / s for p in phi] if s > 0 else [1.0 / n] * n
        except Exception:
            return [1.0 / n] * n

    def images_seen(self, global_data_iter):
        return global_data_iter * self.images_per_iter

    def in_cooldown(self, epoch, total_epochs, frac=0.2):
        return total_epochs is not None and epoch >= (1.0 - frac) * total_epochs

    def pressure_off(self, epoch, total_epochs):
        return self.in_cooldown(epoch, total_epochs) or epoch < self.warmup_epochs

    def pressure(self, global_data_iter, cooldown=False):
        if cooldown:
            return [0.0] * len(self.gates)
        rho = max(0.0, (self.total_images - self.images_seen(global_data_iter)) / max(self.total_images, 1.0))
        out = []
        for p in self.phi:
            p = min(max(p, 0.0), 0.999)
            out.append(self.lam * math.log(1.0 + rho * p / (1.0 - p)))
        return out

    def step_gates(self, global_data_iter, cooldown=False):
        if self.gate_opt is None:
            return
        self.gate_opt.step()
        self.gate_opt.zero_grad()
        pis = self.pressure(global_data_iter, cooldown)
        group = self.gate_opt.param_groups[0]
        lr = group["lr"]
        with torch.no_grad():
            for g, pi in zip(self.gates, pis):
                if pi <= 0.0 or float(g) <= 0.0:
                    continue
                state = self.gate_opt.state.get(g)
                if not state or "exp_avg_sq" not in state:
                    continue
                step = float(state["step"])
                s_hat = state["exp_avg_sq"] / (1.0 - group["betas"][1] ** step)
                denom = s_hat.sqrt() + group["eps"]
                g -= lr * ((pi / math.log(self.ln_margin)) / max(float(g), 1e-8)) / denom
                g.clamp_(min=0.0)

    def sync_active(self):
        for m in self.blocks:
            m.active = float(m.gate) > 0.0

    def gate_values(self):
        return [round(float(g), 6) for g in self.gates]
