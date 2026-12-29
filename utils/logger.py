# root/core/logger.py

import os
import sys
import logging
import inspect
from functools import lru_cache  # 缓存函数结果，避免重复计算
from typing import Dict, Optional, Union

class ModuleLevelFilter(logging.Filter):
    def __init__(self, module_levels: Dict[str, int] = None, default_level: int = logging.INFO):
        self.module_levels = module_levels or {}
        self.default_level = default_level
        # --- 新增：为匹配逻辑创建一个带缓存的辅助方法 ---
        # maxsize 可根据预期的不同模块数量调整，128 或 256 通常是合理的
        # 将绑定方法传递给 lru_cache 需要小心，更好的方式是缓存一个独立的函数
        # 或者在 __init__ 中创建一个局部函数并缓存它
        # 这里采用在 __init__ 中创建并缓存一个局部函数的方式
        self._cached_get_effective_level = lru_cache(maxsize=256)(self._get_effective_level_no_cache)
        # --- 新增结束 ---

    # --- 新增：提取核心匹配逻辑到一个独立方法 ---
    def _get_effective_level_no_cache(self, record_name: str) -> int:
        """
        根据 record.name 确定其有效的日志级别阈值 (不带缓存)。
        这是原始匹配逻辑的核心部分。
        """
        matched_level = self.default_level
        # matched_rule = "default" # 如果需要调试信息，可以保留
        # 1. 精确匹配
        if record_name in self.module_levels:
            matched_level = self.module_levels[record_name]
            # matched_rule = "exact" # 如果需要调试信息，可以保留
        else:
            # 2. 后缀匹配
            for module_name, level in self.module_levels.items():
                if record_name.endswith("." + module_name):
                    matched_level = level
                    # matched_rule = f"suffix ({module_name})" # 如果需要调试信息，可以保留
                    break
            else:
                # 3. 前缀匹配
                for module_name, level in self.module_levels.items():
                    if record_name.startswith(module_name + "."):
                        matched_level = level
                        # matched_rule = f"prefix ({module_name})" # 如果需要调试信息，可以保留
                        break
        # 如果需要调试信息，可以在这里打印 matched_rule
        # print(f"DEBUG Filter (Internal): record.name='{record_name}', matched_level='{logging.getLevelName(matched_level)}'({matched_level})")
        return matched_level
    # --- 新增结束 ---

    def filter(self, record: logging.LogRecord) -> bool:
        # --- 修改：使用带缓存的方法来获取匹配级别 ---
        # 传入 record.name 作为参数
        matched_level = self._cached_get_effective_level(record.name)
        # --- 修改结束 ---
        
        result = record.levelno >= matched_level
        
        # --- 调试打印 (可选，用于验证) ---
        # if "api" in record.name or record.levelno < logging.INFO:
        #      print(f"DEBUG Filter: record.name='{record.name}', level='{record.levelname}'({record.levelno}), matched_level='{logging.getLevelName(matched_level)}'({matched_level}), result={result}")
        # --- 调试打印结束 ---
        
        return result

    # --- 可选：添加一个方法来清除缓存，如果未来支持动态重新配置 ---
    def clear_cache(self):
        """清除内部的匹配结果缓存。"""
        if hasattr(self, '_cached_get_effective_level'):
            self._cached_get_effective_level.cache_clear()
    # --- 可选结束 ---

class HandlerFactory:
    @staticmethod
    def create_console_handler(formatter: logging.Formatter) -> logging.StreamHandler:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        handler.setLevel(logging.DEBUG) # Handler 通常设为最低，由 Logger 和 Filter 控制
        logging.debug("===== 创建控制台处理器 =====")
        logging.debug(f"处理器级别: {logging.getLevelName(handler.level)}")
        logging.debug(f"处理器格式化器: {type(formatter).__name__}")
        logging.debug("==========================")
        return handler

class CustomFormatter(logging.Formatter):
    COLORS = {
        'DEBUG': '\033[94m',    # 蓝色
        'INFO': '\033[37m',     # 白色
        'WARNING': '\033[93m',  # 黄色
        'ERROR': '\033[91m',    # 红色
        'CRITICAL': '\033[95m', # 紫色
        'RESET': '\033[0m'      # 重置颜色
    }
    FORMAT = (
        "[Ops]"                             # 项目标识前缀
        "[%(asctime)s.%(msecs)03d]"         # 日期时间（毫秒）
        "[%(levelname)s]"                   # 日志级别
        "[%(name)s:%(funcName)s:%(lineno)d]"# 模块名、函数名、行号
        "%(message)s"                       # 日志消息
    )

    def format(self, record: logging.LogRecord) -> str:
        log_fmt = f"{self.COLORS[record.levelname]}{self.FORMAT}{self.COLORS['RESET']}"
        return logging.Formatter(log_fmt, datefmt='%Y-%m-%d %H:%M:%S').format(record)

class LoggerManager:
    """日志管理器"""
    _root_logger: Optional[logging.Logger] = None
    _default_config = {"": "INFO"}
    _formatter = CustomFormatter()
    # _PROJECT_ROOT = "ops_vision"  # <-- 移除硬编码
    _MODULE_SEP = "."
    _ROOT_MODULE_NAME: Optional[str] = None # <-- 新增：存储动态传入的根模块名

    @classmethod
    def _is_initialized(cls) -> bool:
        """检查 LoggerManager 是否已初始化"""
        return cls._ROOT_MODULE_NAME is not None

    @classmethod
    def initialize(cls, root_module_name: str, config: Optional[Dict[str, Union[str, int]]] = None):
        """
        初始化日志管理器。
        :param root_module_name: 项目的根模块名称 (例如 'opvision')。
        :param config: 日志配置字典。
        """
        if cls._is_initialized():
            # 可选：添加警告或错误处理，如果已经初始化
            logging.warning("LoggerManager 已经初始化，此次调用将覆盖之前的配置。")
            pass

        cls._ROOT_MODULE_NAME = root_module_name
        effective_config = config if config is not None else cls._default_config
        
        # --- 核心修改：预处理配置 ---
        # 将相对模块名 (如 "api", "core.accelerator") 转换为绝对模块名 (如 "opvision.api", "opvision.core.accelerator")
        processed_config = {}
        for module_key, level in effective_config.items():
            if module_key == "": # 全局默认级别保持不变
                processed_config[module_key] = level
            elif module_key.startswith(cls._ROOT_MODULE_NAME + cls._MODULE_SEP) or \
                 module_key == cls._ROOT_MODULE_NAME:
                # 如果已经是绝对路径或就是根模块名，则直接使用
                processed_config[module_key] = level
            else:
                # 否则，认为是相对于根模块的路径，需要加上根模块前缀
                absolute_module_key = f"{cls._ROOT_MODULE_NAME}{cls._MODULE_SEP}{module_key}"
                processed_config[absolute_module_key] = level
        # --- 核心修改结束 ---
        
        cls._apply_config(processed_config) # 使用处理后的配置

    # --- 修改 _parse_level, _path_to_module ---
    @classmethod
    def _parse_level(cls, level: Union[str, int]) -> int:
        if isinstance(level, int):
            return level
        level_name = level.upper()
        level_value = getattr(logging, level_name, logging.INFO)
        # logging.debug(f"解析日志级别: '{level}' -> {level_name} ({level_value})") # 可选调试
        return level_value

    @classmethod
    @lru_cache(maxsize=128)
    def _path_to_module(cls, file_path: str) -> str:
        """将文件路径转换为相对模块名 (相对于项目根)"""
        # 确保已初始化
        if not cls._is_initialized():
             # 可选：抛出异常或返回默认值
             # raise RuntimeError("LoggerManager 未初始化，请先调用 initialize(root_module_name, config)")
             logging.debug(f"LoggerManager 未初始化，无法转换路径: '{file_path}'")
             return file_path.replace(os.sep, "/").rsplit(".", 1)[0] # 尝试简单处理

        try:
            file_path = file_path.replace(os.sep, "/")
            # 使用动态传入的根模块名
            root_index = file_path.find(cls._ROOT_MODULE_NAME) 
            if root_index == -1:
                logging.debug(f"文件路径中未找到根模块 '{cls._ROOT_MODULE_NAME}': '{file_path}'")
                return file_path # 或者返回一个特殊标记？
            relative_path = file_path[root_index:]
            if "." in relative_path:
                relative_path = relative_path.rsplit(".", 1)[0]
            # 转换为模块名 (使用相对于根的路径)
            module_name = relative_path.replace("/", cls._MODULE_SEP)
            # logging.debug(f"文件路径转模块名: '{file_path}' -> '{module_name}'") # 可选调试
            return module_name
        except Exception as e:
            logging.debug(f"文件路径转模块名失败: {str(e)}")
            return file_path

    # --- 修改 _get_or_create_root_logger ---
    @classmethod
    def _get_or_create_root_logger(cls) -> logging.Logger:
        # 确保已初始化
        if not cls._is_initialized():
             raise RuntimeError("LoggerManager 未初始化，请先调用 initialize(root_module_name, config)")

        if cls._root_logger is None:
            # 使用动态传入的根模块名作为 Logger 名称
            root_logger = logging.getLogger(cls._ROOT_MODULE_NAME) 
            # 初始化属性，级别设置逻辑保持不变或按之前讨论优化
            # root_logger.setLevel(logging.NOTSET) # 初始设为 NOTSET
            # 或者根据配置设置最低级别
            root_logger.handlers = []
            root_logger.propagate = False
            cls._root_logger = root_logger
        return cls._root_logger

    # --- 修改 _apply_config ---
    @classmethod
    def _apply_config(cls, config: Dict[str, Union[str, int]]) -> None:
         # 确保已初始化
        if not cls._is_initialized():
             raise RuntimeError("LoggerManager 未初始化，请先调用 initialize(root_module_name, config)")

        root_logger = cls._get_or_create_root_logger()
        # logging.debug(f"===== 应用日志配置 =====") # 可选调试
        # logging.debug(f"配置内容: {config}") # 可选调试

        global_level = cls._parse_level(config.get("", "INFO"))
        module_levels = {
            name: cls._parse_level(level)
            for name, level in config.items()
            if name != ""
        }
        # logging.debug(f"全局级别: {logging.getLevelName(global_level)}") # 可选调试
        # for name, level in module_levels.items(): # 可选调试
        #     logging.debug(f"模块 '{name}' 级别: {logging.getLevelName(level)}") # 可选调试

        # 创建模块级别过滤器
        level_filter = ModuleLevelFilter(module_levels, global_level)
        # 清除现有处理器
        root_logger.handlers = []
        # 创建并添加新的处理器
        console_handler = HandlerFactory.create_console_handler(cls._formatter)
        console_handler.addFilter(level_filter)
        root_logger.addHandler(console_handler)

        # --- 确保根日志器级别足够低 (保持不变) ---
        all_configured_levels = [global_level] + list(module_levels.values())
        min_level = min(all_configured_levels) if all_configured_levels else logging.DEBUG
        root_logger.setLevel(min_level)
        # --- 修改结束 ---

        # logging.debug(f"根日志器有效级别: {logging.getLevelName(root_logger.getEffectiveLevel())}") # 可选调试
        # ... (其余调试打印保持不变或移除) ...

    # --- 修改 get_logger ---
    @classmethod
    def get_logger(cls, name: str = None) -> logging.Logger:
        """获取调用模块对应的日志器"""
        # 确保已初始化
        if not cls._is_initialized():
             raise RuntimeError("LoggerManager 未初始化，请先调用 initialize(root_module_name, config)")

        # print(f"===== 获取日志器 =====") # 可选调试
        # print(f"请求的日志器名称: {name}") # 可选调试
        if name:
            # 如果手动指定了名称，直接使用（通常应包含根模块名）
            # 可以添加逻辑确保名称以根模块名开头，或者自动加上
            if not name.startswith(cls._ROOT_MODULE_NAME):
                 # 可选：自动加上根模块名前缀，或者抛出警告/错误
                 # name = f"{cls._ROOT_MODULE_NAME}{cls._MODULE_SEP}{name}"
                 pass # 暂时保持原样，由调用者保证
            logger = logging.getLogger(name)
            # print(f"返回指定日志器: {logger.name}") # 可选调试
            return logger

        # 动态获取调用模块 (逻辑保持不变，但依赖于修改后的 _path_to_module)
        frame = inspect.currentframe().f_back.f_back
        file_path = frame.f_globals.get('__file__', '')
        if file_path:
            # _path_to_module 现在返回的是相对于根的完整模块名
            module_name = cls._path_to_module(file_path) 
            # module_name 已经是 "opvision.x.y.z" 的格式了
            logger = logging.getLogger(module_name)
            # print(f"返回动态日志器: {logger.name}") # 可选调试
            return logger

        logger = cls._get_or_create_root_logger()
        # print(f"返回根日志器: {logger.name}") # 可选调试
        return logger

# --- DynamicProxyLogger 类保持不变 ---
class DynamicProxyLogger:
    """
    一个动态代理日志器。
    每次调用日志方法时，都会动态解析调用来源的模块，并委托给该模块对应的 Logger 实例。
    """
    def __getattr__(self, name: str):
        """
        当访问 logger.info, logger.error 等属性时被调用。
        """
        # 获取调用 logger.info() 的用户代码的帧
        frame = inspect.currentframe().f_back
        file_path = frame.f_globals.get('__file__', '')
        logger_instance = None

        if file_path and LoggerManager._is_initialized(): # 检查是否已初始化
            # 使用 LoggerManager 的逻辑将文件路径转换为模块名 (现在是完整模块名)
            module_name = LoggerManager._path_to_module(file_path)
            # module_name 已经是 "opvision.x.y.z" 的格式了
            logger_instance = logging.getLogger(module_name)
        elif LoggerManager._is_initialized():
            # 如果无法获取文件路径，回退到根 Logger
            logger_instance = LoggerManager._get_or_create_root_logger()
        else:
            # LoggerManager 未初始化，回退到一个默认的 Logger 或抛出异常
            # 为了防止完全崩溃，可以创建一个临时的根 Logger
            logger_instance = logging.getLogger("default_uninitialized_logger")
            # 或者抛出异常: raise RuntimeError("LoggerManager 未初始化")

        # 获取该 Logger 实例的实际方法（如 .info, .error）
        method = getattr(logger_instance, name)
        return method

# 创建动态代理日志器实例
logger = DynamicProxyLogger()
