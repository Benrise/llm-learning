from torch import nn

from kestrel.model.model import Kestrel
from kestrel.model.norm import RMSNorm


def split_params(model: Kestrel) -> dict[str, list[nn.Parameter]]:
    """Разбивает ВСЕ параметры модели на три группы: 'matrix', 'vector_decay' и 'no_decay'.

    Состав групп -- таблица 3 в TECH_REPORT.md (раздел 4.1); заметки по реализации -- приложение A.5.
    Возвращает словарь ровно с этими тремя ключами; значения -- списки параметров. Группы не
    пересекаются и вместе покрывают model.parameters(); если какой-то параметр не попал ни в одну
    группу, бросает ValueError.
    """
    groups = {
        "matrix": [],
        "vector_decay": [],
        "no_decay": [],
    }

    modules = dict(model.named_modules())
    for name, param in model.named_parameters():
        module_name, _, param_name = name.rpartition(".")
        module = modules[module_name]

        if isinstance(module, (nn.Embedding, RMSNorm)):
            groups["no_decay"].append(param)
        elif module_name.split(".")[-1] in ("lm_head", "router"):
            groups["vector_decay"].append(param)
        elif (
            isinstance(module, nn.Linear)
            and param_name == "weight"
            and param.ndim == 2
            and any(
                part in ("attn", "attention", "experts")
                for part in module_name.split(".")
            )
        ):
            groups["matrix"].append(param)
        else:
            raise ValueError(
                f"Unclassified parameter: {name}, "
                f"shape={tuple(param.shape)}"
            )
    return groups
