import math

import torch
import torch.nn.functional as F
from torch import nn

from kestrel.model.kv_cache import KVCache
from kestrel.model.norm import RMSNorm
from kestrel.model.rope import RotaryEmbedding


def expand_kv(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Размножает KV-головы до числа голов запросов: [B, Hkv, T, Dh] -> [B, H, T, Dh].

    Какая KV-голова достаётся голове запросов h, описано в TECH_REPORT.md, раздел 2.2; приложение A.2.
    Если n_heads не делится на Hkv, бросает ValueError.
    """

    '''
    При восьми головах и при разбивке 2 получим:

    головы 0-3 -> kv-голова 0,
    головы 4-7 -> kv-голова 1
    и тд
    '''
    h_kv = x.size(dim=1)
    if n_heads % h_kv != 0:
        raise ValueError("https://www.youtube.com/shorts/hFqfgK-ShJI")
    g = n_heads // h_kv
    return x.repeat_interleave(g, dim=1) # [A, B, A, B, A, B] (x.repeat) и [A, A, A, B, B, B] (x.repeat_interleave - то, что нужно)


class GQAttention(nn.Module):
    """Grouped-Query Attention с QK-Norm и RoPE/YaRN (MQA: n_kv_heads = 1, MHA: n_kv_heads = n_heads).

    Готовые атрибуты (имена не менять -- по ним загружаются веса в тестах):
    q_proj, k_proj, v_proj, o_proj (Linear без bias), q_norm, k_norm (RMSNorm по оси головы),
    rotary -- общий RotaryEmbedding модели (ссылка, не копия).

    Описание: TECH_REPORT.md, раздел 2.2; пошаговый алгоритм -- приложение A.2.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        norm_eps: float,
        rotary: RotaryEmbedding,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0, "n_heads должно делиться на n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(head_dim, norm_eps)
        self.k_norm = RMSNorm(head_dim, norm_eps)
        self.rotary = rotary

    def forward(self, x: torch.Tensor, layer_idx: int, cache: KVCache | None = None) -> torch.Tensor:
        """x: [B, T, D] -> [B, T, D].

        cache -- KVCache или None. С кэшем новые k, v дописываются в него, а внимание смотрит на весь
        накопленный префикс; должны работать и prefill (T > 1, в том числе при непустом кэше), и
        декодирование (T = 1).

        Внимание считается ТОЛЬКО через F.scaled_dot_product_attention(q, k, v, attn_mask=..., is_causal=...,
        scale=self.rotary.mscale ** 2 / math.sqrt(head_dim)):
        - offset == 0 -> is_causal=True, attn_mask=None;
        - offset > 0  -> булева маска [T, T_k], True = «можно смотреть», is_causal=False;
        - scale передаётся обязательно (иначе теряется m^2).
        Алгоритм: TECH_REPORT.md, раздел 2.2 и приложение A.2.
        """

        """
        не забываем что у каждого блока свой kv-cache, поэтому проверяем его по индексу блока
        """
        offset = cache.seq_len(layer_idx) if cache is not None else 0
        B, T, _ = x.shape
        q = self.q_proj(x)   # [B, T, H*D_h]
        k = self.k_proj(x)   # [B, T, H_kv*D_h]
        v = self.v_proj(x)   # [B, T, H_kv*D_h]

        # ключевой момент GQA
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_kv_heads, self.head_dim)
        v = v.view(B, T, self.n_kv_heads, self.head_dim)

        # v не нормируем, потому что не участвует в скалярном произведении
        q = self.q_norm(q)
        k = self.k_norm(k)

        q = q.transpose(1, 2)   # -> [B, H, T, D_h]
        k = k.transpose(1, 2)   # -> [B, H_kv, T, D_h]
        v = v.transpose(1, 2)   # -> [B, H_kv, T, D_h]

        # во время префилла токены с нуля, при генерации с offest до offset+T-1
        positions = torch.arange(offset, offset + T, device=x.device)
        q = self.rotary(q, positions)
        k = self.rotary(k, positions)

        if cache is not None:
            k, v = cache.update(layer_idx, k, v)

        k = expand_kv(k, self.n_heads)   # -> [B, H, T_k, D_h]
        v = expand_kv(v, self.n_heads)   # -> [B, H, T_k, D_h]

        scale = self.rotary.mscale ** 2 / math.sqrt(self.head_dim)
        if offset == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        else:
            T_k = k.shape[2]
            i = torch.arange(T, device=x.device)[:, None] + offset  # позиции запросов
            j = torch.arange(T_k, device=x.device)[None, :]  # позиции ключей
            mask = j <= i # [T, T_k], bool
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, scale=scale)

        out = out.transpose(1, 2)                    # [B, T, H, D_h]
        out = out.reshape(B, T, self.n_heads * self.head_dim)  # [B, T, H*D_h]
        out = self.o_proj(out)                       # [B, T, D]
        return out
