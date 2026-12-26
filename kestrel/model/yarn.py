import math

import torch


def yarn_inv_freq(inv_freq: torch.Tensor, scale: float, l_train: int, alpha: float, beta: float) -> torch.Tensor:
    """YaRN-интерполяция частот RoPE для контекста в `scale` раз длиннее обучающего.

    inv_freq: частоты θ формы [Dh/2] (их возвращает `rope_inv_freq`); scale = L_new / l_train;
    alpha, beta -- границы рампы. Возвращает тензор той же формы и dtype (все вычисления в dtype
    входа, сам `inv_freq` не изменяется). При scale == 1.0 нужно вернуть `inv_freq` без изменений:
    тест проверяет точное равенство.

    Формулы: TECH_REPORT.md, раздел 2.3; заметки по реализации: приложение A.1.
    """
    if scale == 1.0:
        return inv_freq

    '''
    чем больше угол поворота за одну позицию, тем меньше позиций требуется для полного оборота

    Длину волны получаем из исходной формулы расчета угла поворота для любой позиции в RoPE
    phi=2pi, потому что нас интересует полный оборот

    вычисляем lambda_i
    '''
    wavelength = 2 * math.pi / inv_freq

    '''
    вычисляем r_i коэффициент линейной интерполяции
    '''
    rotations = l_train / wavelength

    '''
    коэффициент интерполяции
    '''
    gamma = torch.clamp(
        (rotations - alpha) / (beta - alpha),
        min=0.0,
        max=1.0,
    )

    return (1 - gamma) * inv_freq / scale + gamma * inv_freq


def yarn_mscale(scale: float) -> float:
    """Температурный множитель внимания YaRN (python float); при scale == 1.0 ровно 1.0.

    Формула: TECH_REPORT.md, раздел 2.3; приложение A.1.
    """
    if scale == 1.0:
        return 1.0

    return 0.1 * math.log(scale) + 1.0
