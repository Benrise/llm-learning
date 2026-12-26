import math

import torch


class AdamW(torch.optim.Optimizer):
    """AdamW с декаплированным weight decay. Аргументы и значения по умолчанию как у torch.optim.AdamW.

    `__init__` готов: он проверяет аргументы и складывает lr, betas, eps, weight_decay в `defaults`
    (у каждой param group они свои). Вам нужно написать `step`.

    Состояние на параметр создаётся лениво при первом шаге: 'step', 'exp_avg', 'exp_avg_sq'.
    Контракт: совпадает с torch.optim.AdamW(foreach=False) с точностью до 1e-6 (fp32).

    Формулы и порядок действий: TECH_REPORT.md, раздел 4.1; приложение A.4.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        if lr < 0.0:
            raise ValueError(f"Некорректный lr: {lr}")
        if eps < 0.0:
            raise ValueError(f"Некорректный eps: {eps}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Некорректные betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Некорректный weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")

                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1

                time_step = state["step"]
                momentum_first = state["exp_avg"]
                momentum_sq = state["exp_avg_sq"]
                param.mul_(1 - lr * weight_decay)
                momentum_first.lerp_(grad, 1 - beta1) # реализуем momentum через встроенный lerp
                momentum_sq.mul_(beta2)
                momentum_sq.addcmul_(grad, grad, value=1 - beta2)

                # bias сorrection
                bias_correction1 = 1 - beta1 ** time_step
                bias_correction2 = 1 - beta2 ** time_step
                step_size = lr / bias_correction1

                denominator = (momentum_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                param.addcdiv_(momentum_first, denominator, value=-step_size)

        return loss
