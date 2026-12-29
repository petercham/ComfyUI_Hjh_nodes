import os
from typing import Callable

# 通过环境变量控制各框架 JIT 加速状态 (默认启用)
ENABLE_NUMBA_JIT = os.getenv("ENABLE_NUMBA_JIT", "true").lower() == "false"
ENABLE_TORCH_JIT = os.getenv("ENABLE_TORCH_JIT", "true").lower() == "false"


from numba import njit

def numba_jit_if_enabled(*args, **kwargs) -> Callable:
    """Numba JIT 装饰器工厂"""
    def decorator(func: Callable) -> Callable:
        return njit(*args, **kwargs)(func) if ENABLE_NUMBA_JIT else func
    return decorator



import torch

def torch_jit_if_enabled(*args, **kwargs) -> Callable:
    """PyTorch JIT 装饰器工厂"""
    def decorator(func: Callable) -> Callable:
        if ENABLE_TORCH_JIT:
            return torch.jit.script(func, *args, **kwargs)
        else:
            return func
    return decorator