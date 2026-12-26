import torch
from torch import nn

from kestrel.model.expert import SwiGLUExpert


def route(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Выбор top-k экспертов для каждого токена.

    logits: [N, E] -- логиты роутера. Возвращает (weights [N, k], indices [N, k]); weights[n, j]
    -- вес эксперта indices[n, j], веса токена в сумме дают 1. Формулы: TECH_REPORT.md, раздел 2.4;
    приложение A.3.
    """

    vals, indices = logits.topk(top_k, dim=-1)
    return nn.functional.softmax(vals, dim=-1), indices


def switch_aux_loss(logits: torch.Tensor, indices: torch.Tensor, alpha: float) -> torch.Tensor:
    """Балансировочный лосс Switch Transformer -- скаляр.

    logits: [N, E] -- логиты роутера; indices: [N, k] -- выбранные эксперты (из route).
    Формулы: TECH_REPORT.md, раздел 2.4; приложение A.3.
    """
    
    """
    * концептуально мы просто вводим доп. ветку, которая позволит нам сформировать дифференцируемый лосс
    """
    # n_tokens = logits.shape[0] # N = 3
    # top_k = indices.shape[-1] # k = 2
    n_experts = logits.shape[-1]

    """
    сохрянаем дифференцируемость: сможем пройти от вспомогательного лосса через P, probs и logits к обучаемой матрице роутера
    """
    
    # ветка 1
    probs = nn.functional.softmax(logits, dim=-1)
    P = probs.mean(dim=0) # интересует среднее предпочтение роутера к каждому эксперту по всем токенам, а не предпочтение для конкретного токена
    
    # ветка 2
    counts = torch.bincount(
        indices.reshape(-1),
        minlength=n_experts,
    )
    f = counts.to(probs.dtype) / indices.numel()

    return alpha * n_experts * (f * P).sum()


class MoE(nn.Module):
    """Смесь из E SwiGLU-экспертов с top-k роутингом (без capacity, токены не выбрасываются).

    Готовые атрибуты (имена не менять): router (Linear(D, E) без bias), experts (ModuleList из
    SwiGLUExpert), last_load (None до первого forward). Описание: TECH_REPORT.md, раздел 2.4;
    приложение A.3.
    """

    def __init__(self, d_model: int, d_ff: int, n_experts: int, top_k: int, aux_alpha: float):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.aux_alpha = aux_alpha
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_ff) for _ in range(n_experts)])
        self.last_load = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, T, D] -> (y [B, T, D], aux_loss -- скаляр).

        Побочный эффект: self.last_load = [E] -- доля токен-слотов у каждого эксперта на этом
        forward (detached, сумма равна 1). Логиты роутера считаются минимум в fp32. Алгоритм:
        TECH_REPORT.md, раздел 2.4 и приложение A.3.
        """

        # сохраняем исходную форму + flatten
        B, T, D = x.shape
        N = B * T
        x = x.reshape(N, D)

        logits = self.router(x)

        """  повышаем точность для маршрутизации
        FP16/BF16 -> FP32, FP64 остается FP64
        При FP32 мы можем определить порядок:
        E_2>E_0>E_1>E_3

        а при FP16 мы можем не определить порядок, напр:
        E0 - 1.5002 (FP32) -> 1.5000 (FP16)
        E1 - 15001 (FP32) -> 1.5000 (FP16)
        E_n ...
        """
        logits = logits.to(
            torch.promote_types(logits.dtype, torch.float32)
        )
        weights, indices = route(logits, self.top_k)
        y = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            # expert dispatch
            token, slot = (indices == e).nonzero(as_tuple=True)
            # если эксперту не назначили токЭны
            if token.numel() == 0:
                continue

            expert_input = x[token]
            expert_output = expert(expert_input)
            expert_weights = weights[token, slot].unsqueeze(-1)
            weighted_output = (
                expert_weights.to(expert_output.dtype)
                * expert_output
            )
            y.index_add_(0, token, weighted_output.to(y.dtype))
        aux_loss = switch_aux_loss(logits, indices, self.aux_alpha)
        counts = torch.bincount(
            indices.reshape(-1),
            minlength=self.n_experts
        )

        self.last_load = (
            counts.to(logits.dtype) / indices.numel()
        ).detach()

        y = y.reshape(B, T, D)
        return y, aux_loss
