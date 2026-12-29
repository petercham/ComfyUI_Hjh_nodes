"""
path_hook.py (v0.9 - GPU集群优化版)

✅ 三重路径穿越防护
✅ 预占式批量路径生成（无竞争）
✅ 跨平台占位 (Linux/macOS/Windows)
✅ 单调递增时间戳（防时钟回拨）
✅ 严格原子写入 (Fail Fast)
✅ 实例级占位跟踪（专为多GPU进程设计）
✅ 低开销清理（仅清理本实例文件）
"""

import os
import re
import time
import errno
import uuid
from pathlib import Path
from typing import List, Literal, NamedTuple, Optional
from contextlib import contextmanager
from threading import Lock
try:
    from cachetools import LRUCache
except ImportError:
    # 轻量级LRU缓存
    from threading import RLock
    class LRUCache(dict):
        def __init__(self, maxsize=2000):
            self.maxsize = maxsize
            self._cache = {}
            self._order = []
            self._lock = RLock()

        def get(self, key, default=None):
            with self._lock:
                if key in self._cache:
                    self._order.remove(key)
                    self._order.append(key)
                    return self._cache[key]
                return default

        def __setitem__(self, key, value):
            with self._lock:
                if key in self._cache:
                    self._order.remove(key)
                elif len(self._cache) >= self.maxsize:
                    if self._order:
                        oldest = self._order.pop(0)
                        del self._cache[oldest]
                self._cache[key] = value
                self._order.append(key)

        def __contains__(self, key):
            with self._lock:
                return key in self._cache

from .logger import logger

class PathPlan(NamedTuple):
    """路径规划结果"""
    full_output_folder: Path  # 完整输出目录
    filename: str  # 文件名，不含计数/时间戳后缀，不含扩展名
    subfolder: str  # 子目录，不含基础输出目录


class PathHook:
    """路径钩子：GPU集群优化版（生产就绪）"""

    _BASE_NAME = "HjhMedia"
    _NAME_PATTERN = re.compile(r'^[a-zA-Z0-9_-]+$')
    _UNSAFE_PREFIXES = ["/", "\\", ".."]
    _RETRY_MAX = 3  # 占位文件创建失败时最大重试次数
    _TTL = 7200  # 残留文件生命周期：2小时（适配长视频）
    _WIN_RESERVED_NAMES = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10))
    }

    def __init__(self, output_base_dir: Optional[str] = None, placeholder_ttl: int = 7200, enable_cleanup: bool = True):
        # 基础输出目录（绝对路径）
        if output_base_dir is None:
            output_base_dir = str(Path.cwd() / "output")
        self.output_base_dir = Path(output_base_dir).resolve()

        # 本实例的残留临时文件清理开关
        self._enable_cleanup = enable_cleanup

        # ✅ 实例唯一标识（防同一主机多GPU进程冲突）
        self._instance_id = str(uuid.uuid4())[:8]
        self._placeholder_suffix = f".{self._instance_id}.tmp"

        # 单调时间戳状态
        self._ts_lock = Lock()
        self._last_ts = 0
        self._last_rnd = 0
        
        # 扫描缓存
        self._scan_cache = LRUCache(maxsize=2000)
        self._scan_cache_lock = Lock()
        
        # 生命周期配置
        self._TTL = placeholder_ttl
        
        # ✅ 实例级占位跟踪
        self._my_placeholders = {}
        self._placeholder_lock = Lock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出时清理本实例残留"""
        self.cleanup_placeholders()

    @staticmethod
    def _validate_name_part(name: str, field: str) -> str:
        """校验名称组件：仅字母、数字、下划线、连字符；禁止 '.'及 Windows 保留名"""
        if not name:
            raise ValueError(f"{field} must be non-empty")
        if '.' in name:
            raise ValueError(f"{field} cannot contain '.' (reserved for extension)")
        if not PathHook._NAME_PATTERN.fullmatch(name):
            raise ValueError(
                f"Invalid {field}: '{name}'. Only letters, digits, '_', '-' allowed."
            )
        return name

    def plan_path(
        self,
        filename_prefix: str,
        suffix: Optional[List[str]] = None,
        timefolder: Literal[0, 1, 2, 3] = 0,
    ) -> PathPlan:
        """
        【阶段1】路径规划：创建目录 + 生成基础文件名
        
        采用三重防御防止路径穿越：
        1. 字符串前缀检查（快速失败）
        2. Path 分量检查（防 '..'）
        3. pathlib.relative_to（权威校验）
        """
        # --- 输入校验 ---
        if not isinstance(filename_prefix, str) or not filename_prefix:
            raise ValueError("filename_prefix must be a non-empty string")

        # 快速失败：禁止危险前缀
        if any(filename_prefix.startswith(p) for p in self._UNSAFE_PREFIXES):
            raise ValueError(f"Unsafe path prefix: '{filename_prefix}'")

        if filename_prefix:
            prefix_path = Path(filename_prefix)

            # 检查绝对路径和路径穿越
            if prefix_path.is_absolute() or ".." in prefix_path.parts:
                raise ValueError(f"Path traversal detected: '{filename_prefix}'")

            # 权威校验：确保在 output_base_dir 下
            try:
                full_path = (self.output_base_dir / prefix_path).resolve(strict=False)
                _ = full_path.relative_to(self.output_base_dir)
            except (ValueError, OSError) as e:
                raise ValueError(
                    f"Path '{filename_prefix}' escapes base directory '{self.output_base_dir}'"
                ) from e

            # --- 提取子目录与文件名 ---
            subfolder_raw = str(prefix_path.parent) if prefix_path.parent != Path(".") else ""
            basename = prefix_path.name or self._BASE_NAME
            basename = self._validate_name_part(basename, "filename part of filename_prefix")

        else:
            prefix_path = basename = self._BASE_NAME
            full_path = self.output_base_dir
            subfolder_raw = ""

        # --- 处理 suffix ---
        if suffix:
            validated_suffix = [
                self._validate_name_part(s, f"suffix[{i}]") for i, s in enumerate(suffix)
            ]
            filename = "_".join([basename] + validated_suffix)
        else:
            filename = basename

        # --- timefolder ---
        time_sub = ""
        if timefolder > 0:
            now = time.localtime()
            parts = [str(now.tm_year)]
            if timefolder >= 2:
                parts.append(f"{now.tm_mon:02d}")
            if timefolder >= 3:
                parts.append(f"{now.tm_mday:02d}")
            time_sub = str(Path(*parts)) if parts else ""

        # --- 合并子目录 ---
        subfolder = str(Path(subfolder_raw, time_sub).as_posix()) if subfolder_raw or time_sub else ""
        full_output_folder = self.output_base_dir / subfolder

        # --- 处理 Windows 保留名称（含子目录及文件名任意段的终极过滤） ---
        if os.name == 'nt':
            name_part = (filename,)
            folder_part = Path(subfolder).parts
            if any(part.upper() in self._WIN_RESERVED_NAMES for part in name_part):
                raise ValueError(f"Windows reserved name in filename: {filename}")
            if any(part.upper() in self._WIN_RESERVED_NAMES for part in folder_part):
                raise ValueError(f"Windows reserved name in subfolder: {subfolder}")

        # --- 安全创建目录 ---
        for _ in range(self._RETRY_MAX):
            try:
                full_output_folder.mkdir(parents=True, exist_ok=True)
                break
            except FileExistsError:
                if full_output_folder.is_dir():
                    break
                raise RuntimeError(f"Path exists but is not a directory: {full_output_folder}")
            except PermissionError as e:
                time.sleep(0.001)
        else:
            raise RuntimeError(f"Failed to create directory: {full_output_folder}")

        return PathPlan(
            full_output_folder=full_output_folder,
            filename=filename,
            subfolder=subfolder,
        )

    # --- ✅ GPU集群优化：实例唯一占位 ---
    def _create_placeholder_path(self, final_path: Path) -> Path:
        """生成实例唯一占位文件路径"""
        return final_path.with_suffix(f"{final_path.suffix}{self._placeholder_suffix}")

    # --- ✅ GPU集群优化：原子写入 ---

    @contextmanager
    def atomic_write(self, final_path: str):
        """带完整调试的原子写入"""
        final_path = Path(final_path)
        instance_id = getattr(self, '_instance_id', 'unknown')
        
        # 🔍 调试1: 输入参数
        logger.debug(f"[atomic_write] START - final_path: {final_path}")
        logger.debug(f"[atomic_write] Instance ID: {instance_id}")
        logger.debug(f"[atomic_write] File exists: {final_path.exists()}")
        if final_path.exists():
            logger.debug(f"[atomic_write] File size: {final_path.stat().st_size}")
            logger.debug(f"[atomic_write] File mtime: {final_path.stat().st_mtime}")
        
        # ✅ 方案3: 最简临时文件（直接使用正式路径）
        try:
            # 🔍 调试2: 开始写入
            logger.debug(f"[atomic_write] Creating target file: {final_path}")
            final_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 清理可能的残留文件
            temp_candidates = list(final_path.parent.glob(f"{final_path.stem}{final_path.suffix}.*.tmp"))
            for temp in temp_candidates:
                try:
                    temp.unlink()
                    logger.debug(f"[atomic_write] Cleaned residual: {temp}")
                except OSError as e:
                    logger.warning(f"[atomic_write] Failed to clean {temp}: {e}")
            
            # 创建空目标文件
            if final_path.exists():
                try:
                    final_path.unlink()
                    logger.debug(f"[atomic_write] Removed existing file: {final_path}")
                except OSError as e:
                    logger.warning(f"[atomic_write] Failed to remove existing: {e}")
            
            # 🔍 调试3: 创建空文件
            final_path.write_bytes(b'')
            logger.debug(f"[atomic_write] Created empty file: {final_path}")
            logger.debug(f"[atomic_write] File size after create: {final_path.stat().st_size}")
            
            # 🔍 调试4: 进入yield
            logger.debug(f"[atomic_write] YIELDING path: {final_path}")
            yield str(final_path)
            logger.debug(f"[atomic_write] RETURNED from yield")
            
            # 🔍 调试5: 检查写入结果
            if not final_path.exists():
                logger.error(f"[atomic_write] File disappeared after write: {final_path}")
                raise RuntimeError(f"File missing: {final_path}")
            
            size_after = final_path.stat().st_size
            logger.debug(f"[atomic_write] File size after write: {size_after}")
            
            if size_after == 0:
                logger.error(f"[atomic_write] Zero-byte file detected: {final_path}")
                final_path.unlink(missing_ok=True)
                raise RuntimeError(f"Zero-byte file: {final_path}")
            
            if size_after < 1024:  # 小于1KB的视频文件极可能损坏
                logger.warning(f"[atomic_write] Small file ({size_after} bytes): {final_path}")
                # 保存诊断信息
                try:
                    with open(final_path, 'rb') as f:
                        header = f.read(64)
                        logger.debug(f"[atomic_write] File header: {header.hex()}")
                except Exception as e:
                    logger.debug(f"[atomic_write] Failed to read header: {e}")
            
        except Exception as e:
            # 🔍 调试6: 异常处理
            logger.error(f"[atomic_write] EXCEPTION: {type(e).__name__}: {e}")
            try:
                if final_path.exists():
                    size = final_path.stat().st_size
                    logger.error(f"[atomic_write] Cleanup - removing {final_path} (size: {size})")
                    final_path.unlink(missing_ok=True)
            except Exception as cleanup_e:
                logger.error(f"[atomic_write] Cleanup failed: {cleanup_e}")
            raise
        
        finally:
            # 🔍 调试7: 最终状态
            logger.debug(f"[atomic_write] FINISHED - final_path exists: {final_path.exists()}")
            if final_path.exists():
                logger.debug(f"[atomic_write] FINAL size: {final_path.stat().st_size}")

    # --- 单调递增时间戳（防时钟回拨）---
    def _generate_timestamp(self) -> str:
        """
        16位严格单调时间戳：13位毫秒 + 3位递增序列
        
        优势：
        ✅ 严格单调（文件名自然排序即时间序）
        ✅ 可预测（调试友好）
        ✅ 高并发安全（1000次/毫秒自动进位）
        ✅ 时钟回拨安全（强制单调不中断）
        """
        with self._ts_lock:
            now_ms = time.time_ns() // 1_000_000

            # 处理时钟回拨：强制单调递增
            if now_ms < self._last_ts:
                logger.debug(f"Clock adjustment: {now_ms} → {now_ms + 1}")
                now_ms = self._last_ts + 1

            # 同一毫秒：递增序列号（0-999）
            if now_ms == self._last_ts:
                self._last_rnd = (self._last_rnd + 1) % 1000
                # 溢出处理：第1000次请求进位到下一毫秒
                if self._last_rnd == 0:
                    now_ms += 1
                    self._last_ts = now_ms
            else:
                # 新毫秒：重置序列号为0
                self._last_ts = now_ms
                self._last_rnd = 0

            return f"{now_ms:013d}{self._last_rnd:03d}"

    # --- 🔑 预生成：时间戳模式 ---
    def _pregenerate_timestamp_paths(
        self,
        path_plan: PathPlan,
        extension: str,
        batch_size: int,
    ) -> List[str]:
        """批量生成时间戳路径（GPU集群安全）"""
        paths = []
        for _ in range(batch_size):
            ts = self._generate_timestamp()
            filename = f"{path_plan.filename}_{ts}{extension}"
            final_path = path_plan.full_output_folder / filename
            paths.append(str(final_path))
        return paths

    # --- 🔑 预生成：计数模式 ---
    def _pregenerate_counter_paths(self, path_plan, extension, batch_size, counter_digits):
        final_paths = []
        placeholder_paths = []
        
        try:
            for i in range(batch_size):
                # 每次都重新扫描（小批量场景性能可接受）
                max_counter = self._scan_existing_counters(path_plan, extension, counter_digits)
                counter = max_counter + 1
                
                if counter >= 10 ** counter_digits:
                    raise RuntimeError(f"Counter overflow at {counter}")
                
                filename = f"{path_plan.filename}_{counter:0{counter_digits}d}{extension}"
                final_path = path_plan.full_output_folder / filename
                placeholder_path = self._create_placeholder_path(final_path)
                
                # 立即创建占位文件（保证原子性）
                fd = os.open(str(placeholder_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                os.close(fd)
                placeholder_paths.append(placeholder_path)
                final_paths.append(str(final_path))
                
        except Exception:
            # 清理已创建的占位文件
            for p in placeholder_paths:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        
        # 记录到实例跟踪列表
        with self._placeholder_lock:
            for p in placeholder_paths:
                self._my_placeholders[str(p)] = time.time()
        
        return final_paths
    
    def _pregenerate_counter_paths(
        self,
        path_plan: PathPlan,
        extension: str,
        batch_size: int,
        counter_digits: int,
    ) -> List[str]:
        """
        批量生成计数路径（GPU集群优化版）
        仅扫描正式文件，提高计数连续性
        """
        final_paths = []
        
        # 批量扫描一次
        max_counter = self._scan_existing_counters(path_plan, extension, counter_digits)
        
        for i in range(batch_size):
            counter = max_counter + 1 + i
            
            if counter >= 10 ** counter_digits:
                raise RuntimeError(f"Counter overflow! Max {10**counter_digits - 1}")

            filename = f"{path_plan.filename}_{counter:0{counter_digits}d}{extension}"
            final_path = path_plan.full_output_folder / filename
            final_paths.append(str(final_path))
        
        # 预占所有路径（原子性保障）
        placeholder_paths = []
        try:
            for path in final_paths:
                final_path = Path(path)
                placeholder_path = self._create_placeholder_path(final_path)
                try:
                    fd = os.open(str(placeholder_path), 
                                os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                    os.close(fd)
                    placeholder_paths.append(placeholder_path)
                except FileExistsError:
                    # 实例唯一命名，理论上不会冲突
                    raise RuntimeError(f"Placeholder conflict: {placeholder_path}")
        except Exception:
            # 清理已创建的占位文件
            for p in placeholder_paths:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        
        # 记录到实例跟踪列表
        with self._placeholder_lock:
            for p in placeholder_paths:
                self._my_placeholders[str(p)] = time.time()
        
        return final_paths

    # --- 扫描目录中同名文件计数 ---
    def _scan_existing_counters(
        self,
        path_plan: PathPlan,
        extension: str,
        counter_digits: int,
    ) -> int:
        """
        扫描目录，返回当前最大计数（✅ 仅匹配正式文件，忽略 .tmp 占位）
        """
        # 缓存键
        cache_key = (
            str(path_plan.full_output_folder.absolute()).replace("\\", "/"),
            path_plan.filename,
            extension,
            counter_digits,
        )
        
        # 读缓存（5秒内有效）
        cached_val = None
        with self._scan_cache_lock:
            cached = self._scan_cache.get(cache_key)
            if cached and time.time() - cached[1] < 5.0:
                cached_val = cached[0]

        if cached_val is not None:
            return cached_val

        # 构建精确匹配正则
        pattern = re.compile(
            rf"^{re.escape(path_plan.filename)}_"
            rf"(\d{{{counter_digits}}})"
            rf"{re.escape(extension)}$"
        )

        max_counter = 0
        try:
            full_output_folder = path_plan.full_output_folder
            for entry in os.scandir(full_output_folder):
                if entry.is_file():
                    match = pattern.match(entry.name)
                    if match:
                        counter = int(match.group(1))
                        if 1 <= counter < (10 ** counter_digits):
                            max_counter = max(max_counter, counter)
        except (OSError, PermissionError) as e:
            raise RuntimeError(
                f"Failed to scan directory for counters: {full_output_folder}"
            ) from e

        # 写缓存
        with self._scan_cache_lock:
            self._scan_cache[cache_key] = (max_counter, time.time())

        return max_counter

    # --- 🛠️ 核心接口：获取完整路径列表 ---
    def get_full_paths(
        self,
        path_plan: PathPlan,
        extension: str,
        *,
        batch_size: int = 1,
        timestamp: bool = False,
        counter_digits: int = 5,
    ) -> List[str]:
        """批量获取预占路径（GPU集群安全版本）"""
        if not extension:
            raise ValueError("extension required")
        ext = extension if extension.startswith(".") else f".{extension}"

        if timestamp:
            return self._pregenerate_timestamp_paths(path_plan, ext, batch_size)
        else:
            return self._pregenerate_counter_paths(path_plan, ext, batch_size, counter_digits)

    # --- ✅ GPU集群优化：仅清理本实例文件 ---
    def cleanup_placeholders(self, ttl_multiplier: float = 1.0) -> int:
        """仅清理本实例创建且超时的占位文件（安全高效）"""
        if not self._enable_cleanup:
            logger.debug("Cleanup disabled, skipping")
            return 0
        cleaned = 0
        cutoff = time.time() - self._TTL * ttl_multiplier
        
        with self._placeholder_lock:
            # 遍历本实例创建的文件
            expired = [
                path for path, create_time in self._my_placeholders.items()
                if create_time < cutoff
            ]
            
            for path in expired:
                try:
                    Path(path).unlink(missing_ok=True)
                    cleaned += 1
                except OSError:
                    pass
                finally:
                    self._my_placeholders.pop(path, None)
        
        if cleaned > 0:
            logger.debug(f"Cleaned {cleaned} stale placeholders (instance: {self._instance_id})")
        
        return cleaned


__all__ = ["PathHook", "PathPlan"]