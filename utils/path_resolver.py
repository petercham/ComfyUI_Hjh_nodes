"""单条目路径解析层（音视频输入用）。

本模块只处理单条目路径解析：把一个输入源收敛为单个已解析路径，
并提供本地文件的稳定性等待与 HTTP(S) 变临时文件的唯一入口。
本模块与「图像队列（文件集合分批调度）」和「单文件内多帧」无关；
不做分批、打包或目录展开，调用方拿到的是且仅是一个条目。
"""

import contextlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import folder_paths

_CHUNK_SIZE = 256 * 1024
_DEFAULT_WAIT_SEC = 0.1


def _is_http_url(value):
    return isinstance(value, str) and value.lower().startswith(("http://", "https://"))


def resolve_comfyui_path(path: str) -> str:
    """空串抛 ValueError；HTTP(S) 开头原样返回；绝对路径原样返回；
    其余走 folder_paths.get_annotated_filepath(path)。"""
    if not path:
        raise ValueError("Empty path")
    if _is_http_url(path):
        return path
    if os.path.isabs(path):
        return path
    return folder_paths.get_annotated_filepath(path)


def _resolve_single_entry(entry: str, extensions) -> str:
    if not entry or not entry.strip():
        raise ValueError("empty input")
    resolved = resolve_comfyui_path(entry.strip())
    if not _is_http_url(resolved) and os.path.isdir(resolved):
        raise ValueError(f"input resolves to a directory, directory expansion is not allowed: {resolved}")
    if extensions is not None:
        if _is_http_url(resolved):
            suffix = os.path.splitext(urllib.parse.urlsplit(resolved).path)[1]
            if not suffix:
                # URL 无后缀时保留，交后端探针判定，不在此拦截。
                return resolved
        else:
            suffix = os.path.splitext(resolved)[1]
        expected = set()
        for ext in extensions:
            normalized = str(ext).strip().lower()
            if normalized and not normalized.startswith("."):
                normalized = "." + normalized
            if normalized:
                expected.add(normalized)
        if suffix.lower() not in expected:
            raise ValueError(
                f"unexpected extension {suffix!r} for {resolved!r}; "
                f"expected one of: {list(extensions)!r}"
            )
    return resolved


def resolve_single_input(source, *, extensions=None) -> str:
    """把 STRING 输入收敛为单个已解析路径（str）。

    空 / 纯空白抛 ValueError("empty input")。JSON 数组字符串长度恰为 1 时
    解包后按单条目处理；长度为 0 或 >= 2 抛 ValueError 并列出全部条目原文。
    JSON 解析失败退化为单条目处理。解析结果为已存在的本地目录时抛
    ValueError（禁止目录展开）。extensions 非 None 时做大小写不敏感的后缀
    过滤，URL 无后缀时保留。本函数不打开文件、不下载、不递归。
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("empty input")
    text = source.strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
            if len(parsed) == 1:
                return _resolve_single_entry(parsed[0], extensions)
            if len(parsed) == 0:
                raise ValueError("expected exactly one input entry, got an empty JSON array")
            raise ValueError(
                f"expected exactly one input entry, got {len(parsed)} entries: "
                + "; ".join(parsed)
            )
    return _resolve_single_entry(text, extensions)


def _stable_wait_seconds() -> float:
    try:
        return float(os.getenv("FILE_STABLE_WAIT_SEC", str(_DEFAULT_WAIT_SEC)))
    except (TypeError, ValueError):
        return _DEFAULT_WAIT_SEC


def wait_file_stable(path: str) -> bool:
    """仅供本地（含 UNC）文件。

    HTTP(S) 开头直接抛 ValueError。环境变量 FILE_STABLE_CHECK 默认 "true"，
    若为 false 直接返回 True 不等待。否则两次 stat 间隔
    FILE_STABLE_WAIT_SEC 秒：size 变大抛 IOError；文件不可访问返回 False；
    两次 stat 成功且 size 未变大返回 True。
    """
    if _is_http_url(path):
        raise ValueError(f"wait_file_stable is only for local files, not URLs: {path}")
    if os.getenv("FILE_STABLE_CHECK", "true").strip().lower() == "false":
        return True
    try:
        first_size = os.stat(path).st_size
    except OSError:
        return False
    time.sleep(_stable_wait_seconds())
    try:
        second_size = os.stat(path).st_size
    except OSError:
        return False
    if second_size > first_size:
        raise IOError(f"File is being written (size grew): {path}")
    return True


@contextlib.contextmanager
def fetch_to_temp(url: str, *, suffix_hint: str = "", timeout: int = 10):
    """HTTP(S) 变临时文件的唯一入口：256KB 分块流式写系统临时文件，
    退出（含异常）必删。用 urllib.request.urlopen 打开；状态码非 200
    抛 IOError；响应头有 Content-Length 时写完校验实际字节数相等，
    不等抛 IOError。不做任何媒体解码、不读响应内容进内存。
    """
    if not _is_http_url(url):
        raise ValueError(f"fetch_to_temp requires an http(s):// URL: {url!r}")
    tmp_path = None
    try:
        try:
            response = urllib.request.urlopen(url, timeout=timeout)
        except urllib.error.HTTPError as exc:
            raise IOError(f"HTTP {exc.code} fetching {url}") from exc
        with response:
            status = getattr(response, "status", None)
            if status is None:
                getcode = getattr(response, "getcode", None)
                status = getcode() if callable(getcode) else None
            if status is not None and status != 200:
                raise IOError(f"HTTP {status} fetching {url}")
            headers = getattr(response, "headers", None)
            content_length = None
            if headers is not None:
                try:
                    content_length = headers.get("Content-Length")
                except Exception:
                    content_length = None
            if content_length is None and hasattr(response, "getheader"):
                try:
                    content_length = response.getheader("Content-Length")
                except Exception:
                    content_length = None
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix_hint or ".tmp",
                dir=tempfile.gettempdir(),
            ) as handle:
                tmp_path = handle.name
            written = 0
            with open(tmp_path, "wb") as out:
                while True:
                    chunk = response.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    out.write(chunk)
                    written += len(chunk)
            if content_length is not None:
                try:
                    expected = int(content_length)
                except (TypeError, ValueError):
                    expected = None
                if expected is not None and written != expected:
                    raise IOError(
                        f"Content-Length mismatch for {url}: expected {expected}, wrote {written}"
                    )
        yield tmp_path
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
