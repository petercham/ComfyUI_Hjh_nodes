# root/utils/profiler.py
import os
import time
import inspect
from functools import wraps, lru_cache
from typing import Dict, Optional, Union

from .logger import logger


class ProfilerManager:
    """性能追踪管理器（仿照 LoggerManager 风格）"""
    _initialized: bool = False
    _project_root: Optional[str] = None
    _config: Dict[str, bool] = {}
    _MODULE_SEP = "."

    @classmethod
    def initialize(cls, project_root: str, config: Optional[Dict[str, bool]] = None):
        """
        初始化性能追踪配置，风格与 LoggerManager 一致。
        
        :param project_root: 项目根模块名，如 'opvision'
        :param config: 配置字典，键为相对模块路径，值为是否启用追踪
                       例如: {"api.type": True, "vision.format": True}
        """
        cls._project_root = project_root
        raw_config = config or {}

        # 预处理配置：将相对路径转为绝对路径
        processed_config = {}
        for module_key, enabled in raw_config.items():
            if not enabled:
                continue
            if module_key == "":
                # 全局启用（不推荐，但支持）
                processed_config[""] = True
            elif module_key.startswith(cls._project_root + cls._MODULE_SEP) or \
                 module_key == cls._project_root:
                # 已是绝对路径
                processed_config[module_key] = True
            else:
                # 转为绝对路径
                absolute_key = f"{cls._project_root}{cls._MODULE_SEP}{module_key}"
                processed_config[absolute_key] = True

        cls._config = processed_config
        cls._initialized = True

    @classmethod
    def is_initialized(cls) -> bool:
        return cls._initialized

    @classmethod
    @lru_cache(maxsize=256)
    def _should_profile(cls, module_name: str) -> bool:
        """判断模块是否应启用 profiling（支持前缀匹配）"""
        if not cls._initialized or not cls._config:
            return False

        # 1. 精确匹配
        if module_name in cls._config:
            return True

        # 2. 前缀匹配（如配置 "opvision.api" 匹配 "opvision.api.type"）
        for enabled_module in cls._config:
            if enabled_module == "":
                return True  # 全局启用
            if module_name.startswith(enabled_module + cls._MODULE_SEP):
                return True

        return False

    @classmethod
    def _get_caller_module(cls, frame) -> str:
        """从文件路径推断完整模块名（与 LoggerManager._path_to_module 逻辑一致）"""
        filename = frame.f_code.co_filename
        if "site-packages" in filename or "<frozen" in filename:
            return ""

        import sys
        for path in reversed(sys.path):
            if filename.startswith(path):
                rel_path = filename[len(path):].lstrip("/\\")
                if rel_path.endswith(".py"):
                    rel_path = rel_path[:-3]
                module_path = rel_path.replace("/", ".").replace("\\", ".")
                return module_path
        return ""


def profile_call(func):
    """
    性能追踪装饰器：仅在 ProfilerManager 配置的模块中启用
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not ProfilerManager.is_initialized():
            return func(*args, **kwargs)

        # 获取被装饰函数所在模块
        frame = inspect.currentframe()
        try:
            target_frame = frame.f_back
            if not target_frame:
                return func(*args, **kwargs)
            module_name = ProfilerManager._get_caller_module(target_frame)
            if not module_name:
                return func(*args, **kwargs)

            if not ProfilerManager._should_profile(module_name):
                return func(*args, **kwargs)
        finally:
            del frame

        # 执行追踪
        start = time.perf_counter()
        caller_frame = inspect.currentframe().f_back
        try:
            if caller_frame:
                caller_file = caller_frame.f_code.co_filename
                caller_line = caller_frame.f_lineno
                caller_func = caller_frame.f_code.co_name
                short_path = '/'.join(caller_file.split('/')[-2:])
                caller_info = f"{short_path}:{caller_line} in {caller_func}"
            else:
                caller_info = "unknown"
        finally:
            del caller_frame

        try:
            result = func(*args, **kwargs)
        except Exception as e:
            elapsed = time.perf_counter() - start
            logger.warning(
                f"[PERF] {func.__qualname__} FAILED in {elapsed*1000:.2f}ms -> caller: {caller_info} | error: {e}"
            )
            raise

        elapsed = time.perf_counter() - start
        logger.warning(
            f"[PERF] {func.__qualname__} took {elapsed*1000:.2f}ms -> caller: {caller_info}"
        )
        return result

    return wrapper

from contextlib import contextmanager

@contextmanager
def trace(stage_name: str = "unknown"):
    """
    性能追踪上下文管理器
    用法:
        with profiler.trace("cross framework"):
    """
    if not ProfilerManager.is_initialized() or not ProfilerManager._config:
        yield
        return

    # === 关键修复：跳过 contextlib 帧，找到用户代码中的 `with` 语句位置 ===
    frame = inspect.currentframe()
    try:
        # f_back: __exit__ 或 __enter__ 的调用者（即 contextlib 内部）
        # f_back.f_back: 用户代码中 `with trace(...):` 所在的帧
        user_frame = frame.f_back.f_back if frame.f_back else None
        if user_frame:
            filename = user_frame.f_code.co_filename
            lineno = user_frame.f_lineno
            funcname = user_frame.f_code.co_name
            short_path = '/'.join(filename.split('/')[-2:])
            caller_info = f"{short_path}:{lineno} in {funcname}"
        else:
            caller_info = "unknown"
    finally:
        del frame

    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.warning(f"[PERF] {stage_name} in {elapsed*1000:.2f}ms -> caller: {caller_info}")