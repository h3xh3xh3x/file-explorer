import json
import logging
import os
import re
import sys
import asyncio
from collections import deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Optional
from mcp.types import ImageContent

from mcp.server.fastmcp import FastMCP

# -------------------------
# Logging (stderr is MCP-safe)
# -------------------------
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mcp.fs")

# -------------------------
# Vision - read images
# -------------------------
try:
    from mcp.server.fastmcp import Image as MCPImage  # FastMCP's native image type
    from read_image import build_vision_image_payload, ImageFormat
    import base64
    from typing import Union
    _HAS_VISION = True
    logger.info("Vision enabled!")
except Exception as e:
    build_vision_image_payload = None  # type: ignore
    _HAS_VISION = False
    _VISION_IMPORT_ERROR = repr(e)
    logger.info("Vision disabled: %s", _VISION_IMPORT_ERROR)

# -------------------------
# Config / Root jail
# -------------------------
@dataclass(frozen=True)
class ServerConfig:
    roots: list[Path]
    allowed_operations: frozenset[str]
    default_exclude_dirs: tuple[str, ...]


def load_config() -> ServerConfig:
    """Loads config from ./root-jail.config (same directory as this script).

    Returns:
        ServerConfig with:
          - roots: list of resolved absolute directory paths used as the jail roots
          - allowed_operations: frozenset of allowed operation strings (read/list/search)
          - default_exclude_dirs: directory names to skip during traversal
    """
    cfg_path = Path(__file__).resolve().with_name("root-jail.config")
    if not cfg_path.exists():
        raise RuntimeError(
            f"Missing config file: {cfg_path}\n"
            "Create root-jail.config next to the server script."
        )

    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON in {cfg_path}: {e}") from e

    roots_raw = data.get("root_paths")
    root_raw = data.get("root_path") # backwards compatibility
    
    final_roots: list[Path] = []
    
    if roots_raw:
        if not isinstance(roots_raw, list) or not all(isinstance(x, str) for x in roots_raw):
             raise RuntimeError(f"{cfg_path}: 'root_paths' must be a list[str]")
        for r in roots_raw:
             # Expand environment variables (%APPDATA%) and user (~).
             expanded = os.path.expandvars(r)
             p = Path(expanded).expanduser().resolve()
             if not p.exists() or not p.is_dir():
                  raise RuntimeError(f"{cfg_path}: root path must exist and be a directory: {p} (from {r})")
             final_roots.append(p)
    elif root_raw:
        if not isinstance(root_raw, str) or not root_raw.strip():
             raise RuntimeError(f"{cfg_path}: 'root_path' must be a non-empty string")
        expanded = os.path.expandvars(root_raw)
        p = Path(expanded).expanduser().resolve()
        if not p.exists() or not p.is_dir():
             raise RuntimeError(f"{cfg_path}: root_path must exist and be a directory: {p} (from {root_raw})")
        final_roots.append(p)
    else:
         raise RuntimeError(f"{cfg_path}: Must specify 'root_paths' (list) or 'root_path' (string)")

    allowed_raw = data.get("allowed_operations", ["read", "list", "search"])
    if not isinstance(allowed_raw, list) or not all(isinstance(x, str) for x in allowed_raw):
        raise RuntimeError(f"{cfg_path}: 'allowed_operations' must be a list[str]")

    exclude_raw = data.get(
        "default_exclude_dirs",
        [".git", ".hg", ".svn", "node_modules", "bin", "obj", ".venv", "venv", "__pycache__", "dist", "build"],
    )
    if not isinstance(exclude_raw, list) or not all(isinstance(x, str) for x in exclude_raw):
        raise RuntimeError(f"{cfg_path}: 'default_exclude_dirs' must be a list[str]")

    return ServerConfig(
        roots=final_roots,
        allowed_operations=frozenset(allowed_raw),
        default_exclude_dirs=tuple(exclude_raw),
    )


CONFIG = load_config()
# Hard limits:
MAX_CAT_BYTES = 200_000          # 200 KB preview
MAX_FILE_BYTES = 10_000_000      # 10 MB hard scan limit for grep/head/tail/read_range
MAX_RESULTS = 500                # for grep/find
MAX_TREE_ENTRIES = 5000
MAX_LINES = 5000                 # head/tail/read_range line bounds

def require_op(op: str) -> None:
    """Raises if an operation is not permitted by config."""
    if op not in CONFIG.allowed_operations:
        raise PermissionError(f"Operation not allowed: {op}")


def resolve_safe_path(requested_path: str, *, must_exist: bool = True) -> Path:
    """Resolves a relative path under the root jail, preventing escape.

    Args:
        requested_path: Path relative to the configured root (e.g. ".", "src/main.py").
        must_exist: If True, raise if resolved path does not exist.

    Returns:
        Absolute resolved Path guaranteed to be within CONFIG.root_path.

    Raises:
        PermissionError: if the path escapes the root jail.
        FileNotFoundError: if must_exist=True and path doesn't exist.
    """
    primary_root = CONFIG.roots[0]
    
    p = Path(requested_path).expanduser()
    if p.is_absolute():
        resolved = p.resolve()
    else:
        resolved = (primary_root / p).resolve()

    # Check against all configured roots
    in_jail = False
    for root in CONFIG.roots:
        # Note: Path.resolve() follows symlinks; this *helps* prevent symlink-based jail escapes.
        # Python 3.9+: Path.is_relative_to()
        try:
            if resolved.is_relative_to(root):
                in_jail = True
                break
        except AttributeError:
            if root in resolved.parents or resolved == root:
                in_jail = True
                break
    
    if not in_jail:
         raise PermissionError(f"Path escapes root jails: {requested_path}")

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {requested_path}")

    return resolved


def rel_posix(p: Path) -> str:
    """Return repo-relative path in POSIX form (forward slashes).
    
    If in primary root, returns path relative to it.
    If in other roots, returns absolute POSIX path.
    """
    primary = CONFIG.roots[0]
    try:
        return str(p.relative_to(primary)).replace("\\", "/")
    except ValueError:
        return p.as_posix()


def looks_binary(sample: bytes) -> bool:
    """Heuristic: NUL bytes usually indicate binary."""
    return b"\x00" in sample


def path_is_hidden(rel: Path) -> bool:
    """True if any component starts with '.'."""
    return any(part.startswith(".") for part in rel.parts)


# -------------------------
# MCP Server
# -------------------------
mcp = FastMCP("file-explorer")
mcp = FastMCP("file-explorer")
logger.info("Server started | roots=%s | allowed=%s", [str(r) for r in CONFIG.roots], sorted(CONFIG.allowed_operations))

# -------------------------
# Tool: Vision
# -------------------------
if _HAS_VISION:
    @mcp.tool()
    async def load_image(
        source: str,
        *,
        filename: Optional[str] = None,
        target_format: ImageFormat = "png",
        max_side: Optional[int] = 1536,
        jpeg_quality: int = 90,
        webp_quality: int = 85,
        include_metadata: bool = True,
    ) -> list:
        """Create a JSON-serializable image payload suitable for MCP tool output.

        Args:
          - source:
              * repo-relative path under the jail (recommended), OR
              * data URL ("data:image/png;base64,..."), OR
              * "base64:<...>" raw base64 string, OR
              * raw bytes (mostly for internal/testing use; MCP JSON won’t send bytes)
          - filename: optional filename hint (used for base64/bytes inputs)
          - target_format: png/jpeg/webp
          - max_side: if set, downscale so max(width,height) <= max_side
          - jpeg_quality: quality for JPEG encoding (1-100)
          - webp_quality: quality for WebP encoding (1-100)
          - include_metadata: if True, append a short metadata string (cheap)
          
        Returns:
            A list containing:
              - MCPImage content block (native vision - low token cost!)
              - Optional metadata string with dimensions/size/path

        Notes:
          - Returns a native MCP Image content block for efficient vision processing.
          - Token cost is based on image dimensions, NOT base64 string length.
          - A 103x103 image costs ~200-300 tokens instead of ~9000 as text.
        """
        require_op("read")
        
         # Decode source into raw bytes
        raw_bytes, source_path, resolved_filename = _decode_source_to_bytes(
            source, filename=filename
        )

        # Build the processed image payload (resize, format convert, etc.)
        try:
            payload = build_vision_image_payload(
                raw_bytes,
                filename=resolved_filename,
                target_format=target_format,
                max_side=max_side,
                jpeg_quality=jpeg_quality,
                webp_quality=webp_quality,
            )
        except Exception as e:
            raise ValueError(f"Failed to decode/convert image: {e}") from e

        # Return native MCP ImageContent (triggers vision processing!)
        result = [
            ImageContent(
                type="image",
                data=payload["data_base64"],
                mimeType=payload["mime_type"]
            )
        ]

        # Optionally append lightweight metadata (just a few tokens)
        if include_metadata:
            meta_parts = [
                f"{payload['width']}x{payload['height']}",
                f"{payload['byte_size']} bytes",
            ]
            if source_path:
                meta_parts.append(f"path: {source_path}")
            
            result.append(f"[Image: {', '.join(meta_parts)}]")

        return result
    

    def _decode_source_to_bytes(
        source: str,
        *,
        filename: Optional[str],
    ) -> tuple[bytes, Optional[str], str]:
        """
        Decode various source formats into raw bytes.
        
        Returns:
            (raw_bytes, source_path_or_none, filename)
        """
        src = source.strip()
        source_path: Optional[str] = None

        # Handle data URL: "data:image/png;base64,..."
        if src.startswith("data:"):
            header, b64 = src.split(",", 1)
            raw_bytes = base64.b64decode(b64.strip(), validate=False)

            if filename is None:
                media = header[5:]  # after "data:"
                media_type = media.split(";", 1)[0] if "/" in media else ""
                ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}.get(media_type, "png")
                filename = f"image.{ext}"

            return raw_bytes, None, filename

        # Handle raw base64: "base64:..."
        if src.startswith("base64:"):
            raw_bytes = base64.b64decode(src[len("base64:"):].strip(), validate=False)
            return raw_bytes, None, (filename or "image.png")

        # Default: repo-relative file path under jail
        p = resolve_safe_path(src, must_exist=True)
        if not p.is_file():
            raise ValueError(f"Not a file: {source}")

        size = p.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ValueError(f"File too large ({size} bytes); cap is {MAX_FILE_BYTES}")

        raw_bytes = p.read_bytes()
        source_path = src
        return raw_bytes, source_path, (filename or p.name)


    @mcp.tool()
    async def load_thumbnail(
        source: str,
        *,
        filename: Optional[str] = None,
        max_side: int = 96,
        target_format: ImageFormat = "webp",
        webp_quality: int = 60,
        jpeg_quality: int = 75,
        include_metadata: bool = True,
    ) -> list:
        """
        Load an image as a small thumbnail for preview/navigation purposes.
        
        Uses aggressive compression and small dimensions to minimize token cost.
        Ideal for browsing directories of images before loading full resolution.

        Args:
          - source: repo-relative path, data URL, or "base64:..." string
          - filename: optional filename hint
          - max_side: maximum dimension (default 256px - very small!)
          - target_format: webp recommended for smallest size
          - webp_quality: lower = smaller (default 60)
          - jpeg_quality: lower = smaller (default 75)
          - include_metadata: append dimensions/size info

        Returns:
            A list containing:
              - MCPImage content block (native vision)
              - Optional metadata string
        """
        require_op("read")

        raw_bytes, source_path, resolved_filename = _decode_source_to_bytes(
            source, filename=filename
        )

        try:
            payload = build_vision_image_payload(
                raw_bytes,
                filename=resolved_filename,
                target_format=target_format,
                max_side=max_side,
                jpeg_quality=jpeg_quality,
                webp_quality=webp_quality,
            )
        except Exception as e:
            raise ValueError(f"Failed to decode/convert image: {e}") from e

        result = [
            ImageContent(
                type="image",
                data=payload["data_base64"],
                mimeType=payload["mime_type"]
            )
        ]

        if include_metadata:
            meta_parts = [
                f"{payload['width']}x{payload['height']}",
                f"{payload['byte_size']} bytes",
                "thumbnail",
            ]
            if source_path:
                meta_parts.append(f"path: {source_path}")
            
            result.append(f"[Image: {', '.join(meta_parts)}]")

        return result
    
# -------------------------
# Tool: info
# -------------------------
@mcp.tool()
async def info() -> dict[str, Any]:
    """Returns server configuration and capabilities.

    Returns:
        A dict with:
          - 'root': absolute jail root
          - 'allowed_operations': list of allowed operations
          - 'default_exclude_dirs': list of excluded directory names
          - 'vision_enabled': whether this MCP server has vision enabled
    """
    return {
        "roots": [str(r) for r in CONFIG.roots],
        "allowed_operations": sorted(CONFIG.allowed_operations),
        "default_exclude_dirs": list(CONFIG.default_exclude_dirs),
        "vision_enabled": _HAS_VISION,
    }


# -------------------------
# Tool: ls
# -------------------------
@mcp.tool()
async def ls(path: str = ".", include_hidden: bool = False) -> dict[str, Any]:
    """Lists the content of a directory under the configured root jail.

    Args:
        path: Path relative to the configured root (e.g. ".", "src", "src/models").
        include_hidden: Show hidden files and folders? Defaults to False.

    Returns:
        A dict with:
          - 'path': requested relative path
          - 'directories': list of directory names (not full paths)
          - 'files': list of file names (not full paths)
    """
    require_op("list")
    p = resolve_safe_path(path, must_exist=True)

    if not p.is_dir():
        raise ValueError(f"Not a directory: {path}")

    directories: list[str] = []
    files: list[str] = []

    for entry in p.iterdir():
        # Do not follow symlink dirs as dirs for listing; treat as files-ish via stat if needed
        try:
            name = entry.name
            if not include_hidden and name.startswith("."):
                continue

            if entry.is_dir() and not entry.is_symlink():
                directories.append(entry.name)
            elif entry.is_file():
                files.append(entry.name)
            elif entry.is_symlink():
                # Surface symlinks in files list; user can stat() them.
                files.append(entry.name)
        except OSError:
            continue

    return {
        "path": path,
        "directories": sorted(directories),
        "files": sorted(files),
    }


# -------------------------
# Tool: stat
# -------------------------
@mcp.tool()
async def stat(path: str) -> dict[str, Any]:
    """Returns file/directory metadata under the configured root jail.

    Returns:
        A dict with:
          - 'type': 'file' | 'directory' | 'symlink' | 'other'
          - 'size_bytes': size in bytes (for symlink: link itself via lstat)
          - 'modified_epoch': last modified time (epoch seconds)
          - 'created_epoch': creation time (epoch seconds; platform dependent)
          - 'permissions_octal': e.g. '0o644'
          - 'resolved_path': resolved absolute path (follows symlinks)
          - 'link_target': resolved target path (only for symlink)
          - 'target_type': type of link target (only for symlink)
    """
    require_op("list")
    p = resolve_safe_path(path, must_exist=True)

    is_link = p.is_symlink()

    if is_link:
        st = p.lstat()  # metadata about the link itself
        target = p.resolve()  # follows the link (already jail-checked by resolve_safe_path)
        if target.is_dir():
            target_type = "directory"
        elif target.is_file():
            target_type = "file"
        else:
            target_type = "other"

        return {
            "path": path,
            "type": "symlink",
            "size_bytes": st.st_size,
            "modified_epoch": st.st_mtime,
            "created_epoch": st.st_ctime,
            "permissions_octal": oct(st.st_mode & 0o777),
            "resolved_path": str(target),
            "link_target": str(target),
            "target_type": target_type,
        }

    st = p.stat()
    if p.is_dir():
        t = "directory"
    elif p.is_file():
        t = "file"
    else:
        t = "other"

    return {
        "path": path,
        "type": t,
        "size_bytes": st.st_size,
        "modified_epoch": st.st_mtime,
        "created_epoch": st.st_ctime,
        "permissions_octal": oct(st.st_mode & 0o777),
        "resolved_path": str(p),
    }



# -------------------------
# Tool: cat
# -------------------------
@mcp.tool()
async def cat(path: str, max_bytes: int = 50_000) -> dict[str, Any]:
    """Reads a text file under the configured root jail (bounded, truncating).

    Args:
        path: Path relative to the configured root.
        max_bytes: Maximum number of bytes to return from the start of the file.

    Returns:
        A dict with:
          - 'path': requested relative path
          - 'truncated': bool indicating whether output was cut due to max_bytes
          - 'bytes_returned': number of bytes returned (raw, before decoding)
          - 'size_bytes': total file size in bytes
          - 'content': UTF-8 decoded text (invalid bytes replaced)

    Notes:
      - Only reads the first `max_bytes` bytes.
      - Refuses binary files (NUL-byte heuristic in the first 4096 bytes).

    Raises:
        ValueError if the file is binary or not a file.
    """
    require_op("read")

    if max_bytes <= 0:
        raise ValueError("max_bytes must be > 0")
    if max_bytes > MAX_CAT_BYTES:
        raise ValueError(f"max_bytes too large; cap is {MAX_CAT_BYTES}")

    p = resolve_safe_path(path, must_exist=True)
    if not p.is_file():
        raise ValueError(f"Not a file: {path}")

    size = p.stat().st_size

    # Read a small prefix for binary sniff (and also reuse it if max_bytes is small)
    sniff_len = min(4096, size, max_bytes)
    with p.open("rb") as f:
        prefix = f.read(sniff_len)
        if looks_binary(prefix):
            raise ValueError("Refusing to display binary file content")

        # If we haven't read up to max_bytes yet, read the remaining portion
        remaining = max_bytes - len(prefix)
        if remaining > 0:
            prefix += f.read(remaining)

    truncated = size > max_bytes
    content = prefix.decode("utf-8", errors="replace")

    return {
        "path": path,
        "truncated": truncated,
        "bytes_returned": len(prefix),
        "size_bytes": size,
        "content": content,
    }


# -------------------------
# Tools: head / tail / read_range / cat_tail
# -------------------------
@mcp.tool()
async def head(path: str, lines: int = 50, max_file_bytes: int = 2_000_000) -> str:
    """Returns the first N lines of a text file.

    Args:
        path: Path relative to the configured root.
        lines: Number of lines to return.
        max_file_bytes: Refuse files larger than this.

    Returns:
        A single string containing up to `lines` lines separated by '\\n'.
    """
    require_op("read")
    if lines < 0:
        raise ValueError("lines must be >= 0")
    if lines > MAX_LINES:
        raise ValueError(f"lines too large; cap is {MAX_LINES}")
    if max_file_bytes > MAX_FILE_BYTES:
        raise ValueError(f"max_file_bytes too large; cap is {MAX_FILE_BYTES}")
    if max_file_bytes <= 0:
        raise ValueError("max_file_bytes must be > 0")

    p = resolve_safe_path(path, must_exist=True)
    if not p.is_file():
        raise ValueError(f"Not a file: {path}")

    size = p.stat().st_size
    if size > max_file_bytes:
        raise ValueError(f"File too large ({size} bytes) for max_file_bytes={max_file_bytes}")

    with p.open("rb") as f:
        if looks_binary(f.read(4096)):
            raise ValueError("Refusing to display binary file content")

    out: list[str] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for _ in range(lines):
            line = f.readline()
            if line == "":
                break
            out.append(line.rstrip("\n"))

    return "\n".join(out)


@mcp.tool()
async def tail(path: str, lines: int = 50, max_file_bytes: int = 10_000_000) -> str:
    """Returns the last N lines of a text file (streaming, bounded).

    Args:
        path: Path relative to the configured root.
        lines: Number of lines to return.
        max_file_bytes: Refuse files larger than this.

    Returns:
        A single string containing the last up to `lines` lines separated by '\\n'.
    """
    require_op("read")
    if lines < 0:
        raise ValueError("lines must be >= 0")
    if lines > MAX_LINES:
        raise ValueError(f"lines too large; cap is {MAX_LINES}")
    if max_file_bytes > MAX_FILE_BYTES:
        raise ValueError(f"max_file_bytes too large; cap is {MAX_FILE_BYTES}")
    if max_file_bytes <= 0:
        raise ValueError("max_file_bytes must be > 0")

    p = resolve_safe_path(path, must_exist=True)
    if not p.is_file():
        raise ValueError(f"Not a file: {path}")

    size = p.stat().st_size
    if size > max_file_bytes:
        raise ValueError(f"File too large ({size} bytes) for max_file_bytes={max_file_bytes}")

    with p.open("rb") as f:
        if looks_binary(f.read(4096)):
            raise ValueError("Refusing to display binary file content")

    buf: deque[str] = deque(maxlen=lines)
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            buf.append(line.rstrip("\n"))

    return "\n".join(buf)

@mcp.tool()
async def read_range(
    path: str,
    start_line: int,
    end_line: int,
    max_file_bytes: int = 2_000_000,
) -> dict[str, Any]:
    """Reads a specific inclusive line range from a text file.

    Args:
        path: Path relative to the configured root.
        start_line: 1-based starting line number (inclusive).
        end_line: 1-based ending line number (inclusive). Must be >= start_line.
        max_file_bytes: Refuse files larger than this (prevents huge scans).

    Returns:
        A dict with:
          - 'path': the requested relative path
          - 'start_line': echoed start line (1-based)
          - 'end_line': echoed end line (1-based)
          - 'lines_returned': number of lines actually returned
          - 'lines': list of { 'line': int, 'text': str } entries

        Notes:
          - If the file is shorter than end_line, the result is truncated to EOF.
          - Binary files are rejected.
    """
    require_op("read")

    if start_line <= 0:
        raise ValueError("start_line must be >= 1")
    if end_line <= 0:
        raise ValueError("end_line must be >= 1")
    if end_line < start_line:
        raise ValueError("end_line must be >= start_line")
    if end_line-start_line > MAX_LINES:
        raise ValueError(f"too many lines; cap is {MAX_LINES}")
    if max_file_bytes > MAX_FILE_BYTES:
        raise ValueError(f"max_file_bytes too large; cap is {MAX_FILE_BYTES}")
    if max_file_bytes <= 0:
        raise ValueError("max_file_bytes must be > 0")

    p = resolve_safe_path(path, must_exist=True)
    if not p.is_file():
        raise ValueError(f"Not a file: {path}")

    size = p.stat().st_size
    if size > max_file_bytes:
        raise ValueError(f"File too large ({size} bytes) for max_file_bytes={max_file_bytes}")

    # quick binary sniff
    with p.open("rb") as bf:
        if looks_binary(bf.read(4096)):
            raise ValueError("Refusing to display binary file content")

    lines_out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            if i < start_line:
                continue
            if i > end_line:
                break
            lines_out.append({"line": i, "text": line.rstrip("\n")})

    return {
        "path": path,
        "start_line": start_line,
        "end_line": end_line,
        "lines_returned": len(lines_out),
        "lines": lines_out,
    }

@mcp.tool()
async def cat_tail(path: str, max_bytes: int = 50_000) -> dict[str, Any]:
    """Reads the last part of a text file under the configured root jail (bounded, truncating).

    Args:
        path: Path relative to the configured root.
        max_bytes: Maximum number of bytes to return from the end of the file.

    Returns:
        A dict with:
          - 'path': requested relative path
          - 'truncated': bool indicating whether output was cut due to max_bytes
          - 'bytes_returned': number of bytes returned (raw, before decoding)
          - 'size_bytes': total file size in bytes
          - 'content': UTF-8 decoded text (invalid bytes replaced)
          - 'starts_at_byte': byte offset in the file where this content begins

        Notes:
          - Only reads the final `max_bytes` bytes.
          - Refuses binary files (NUL-byte heuristic in the first 4096 bytes of the file).
    """
    require_op("read")

    if max_bytes <= 0:
        raise ValueError("max_bytes must be > 0")
    if max_bytes > MAX_CAT_BYTES:
        raise ValueError(f"max_bytes too large; cap is {MAX_CAT_BYTES}")

    p = resolve_safe_path(path, must_exist=True)
    if not p.is_file():
        raise ValueError(f"Not a file: {path}")

    size = p.stat().st_size

    # Binary sniff from file start (cheap and prevents dumping junk)
    with p.open("rb") as f:
        sniff = f.read(min(4096, size))
        if looks_binary(sniff):
            raise ValueError("Refusing to display binary file content")

    # Read tail bytes
    read_len = min(max_bytes, size)
    starts_at = max(0, size - read_len)

    with p.open("rb") as f:
        if starts_at:
            f.seek(starts_at)
        tail_bytes = f.read(read_len)

    content = tail_bytes.decode("utf-8", errors="replace")
    truncated = size > max_bytes

    return {
        "path": path,
        "truncated": truncated,
        "bytes_returned": len(tail_bytes),
        "size_bytes": size,
        "starts_at_byte": starts_at,
        "content": content,
    }


# -------------------------
# Traversal helper (os.walk w/ pruning)
# -------------------------
def iter_files_walk(
    base: Path,
    *,
    glob_pattern: str,
    include_hidden: bool,
    excludes: tuple[str, ...],
) -> Iterable[Path]:
    """Iterate files under base using os.walk with top-down pruning.

    Notes:
        - followlinks=False prevents symlink dir traversal.
        - excludes/hidden are applied in-place to dirnames to prevent descent.
        - file candidates are still jail-checked via resolve_safe_path by virtue of base being jailed and
          by resolving to absolute paths under CONFIG.root_path.
    """
    if base.is_file():
        yield base
        return

    # topdown=True => prune by mutating dirnames in-place
    for dirpath, dirnames, filenames in os.walk(base, topdown=True, followlinks=False):
        # Prune excluded directories IN PLACE (prevents descent)
        dirnames[:] = [d for d in dirnames if d not in excludes]

        if not include_hidden:
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]

        for fname in filenames:
            if not include_hidden and fname.startswith("."):
                continue

            file_path = Path(dirpath) / fname

            # Enforce glob against repo-relative POSIX path
            if glob_match(rel_posix(file_path), glob_pattern):
                yield file_path


def glob_match(rel_posix_path: str, pattern: str) -> bool:
    return PurePosixPath(rel_posix_path).match(pattern)
# -------------------------
# Tool: grep (with context_lines + proper pruning)
# -------------------------
@mcp.tool()
async def grep(
    query: str,
    path: str = ".",
    glob: str = "**/*",
    regex: bool = False,
    case_sensitive: bool = False,
    context_lines: int = 0,
    max_results: int = 200,
    max_file_bytes: int = 2_000_000,
    include_hidden: bool = False,
    exclude_dirs: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Searches for text within files under the configured root jail.

    Args:
        query: Search string or regex pattern (depending on `regex`).
        path: Directory or file path relative to root. If file, searches only that file.
        glob: Glob pattern matched against paths relative to root (default "**/*" for recursive).
        regex: If True, treat `query` as a regular expression.
        case_sensitive: If False, performs a case-insensitive search.
        context_lines: Number of lines before/after each match to include (0 = only matching line).
        max_results: Maximum number of matches returned.
        max_file_bytes: Skips files larger than this.
        include_hidden: If False, skips hidden files/directories.
        exclude_dirs: Optional override for excluded directory names. If None, uses config excludes.

    Returns:
        A dict with:
          - 'files_scanned': number of files searched
          - 'matches_returned': count of returned matches
          - 'matches': list of matches. Each match is a dict:
              {
                'file': relative file path (posix-style),
                'line': 1-based line number,
                'text': matched line text,
                'before': list of up to context_lines lines before (each: {'line': int, 'text': str}),
                'after':  list of up to context_lines lines after  (each: {'line': int, 'text': str})
              }
    """
    require_op("search")

    if max_results <= 0:
        raise ValueError("max_results must be > 0")
    if context_lines < 0:
        raise ValueError("context_lines must be >= 0")
    if context_lines > MAX_LINES:
        raise ValueError(f"context_lines too large; cap is {MAX_LINES}")
    if max_results > MAX_RESULTS:
        raise ValueError(f"max_results too large; cap is {MAX_RESULTS}")
    if max_file_bytes > MAX_FILE_BYTES:
        raise ValueError(f"max_file_bytes too large; cap is {MAX_FILE_BYTES}")
    if max_file_bytes <= 0:
        raise ValueError("max_file_bytes must be > 0")
    if len(query) < 1:
        raise ValueError("query must not be empty")

    base = resolve_safe_path(path, must_exist=True)
    excludes = tuple(exclude_dirs) if exclude_dirs is not None else CONFIG.default_exclude_dirs

    flags = 0 if case_sensitive else re.IGNORECASE

    if regex:
        try:
            pattern = re.compile(query, flags)
        except re.error as e:
            raise ValueError(f"Invalid regex: {e}") from e

        def is_match(line: str) -> bool:
            return pattern.search(line) is not None
    else:
        needle = query if case_sensitive else query.lower()

        def is_match(line: str) -> bool:
            hay = line if case_sensitive else line.lower()
            return needle in hay

    matches: list[dict[str, Any]] = []
    files_scanned = 0

    for file_path in iter_files_walk(base, glob_pattern=glob, include_hidden=include_hidden, excludes=excludes):
        if len(matches) >= max_results:
            break

        try:
            st = file_path.stat()
        except OSError:
            continue

        if st.st_size > max_file_bytes:
            continue

        try:
            with file_path.open("rb") as bf:
                if looks_binary(bf.read(4096)):
                    continue
        except OSError:
            continue

        try:
            with file_path.open("r", encoding="utf-8", errors="replace") as f:
                files_scanned += 1

                if context_lines > 0:
                    all_lines = [ln.rstrip("\n") for ln in f]
                    for idx, line in enumerate(all_lines, start=1):
                        if len(matches) >= max_results:
                            break
                        if not is_match(line):
                            continue

                        before = [
                            {"line": i, "text": t}
                            for (i, t) in ((j, all_lines[j - 1]) for j in range(max(1, idx - context_lines), idx))
                        ]
                        after = [
                            {"line": i, "text": all_lines[i - 1]}
                            for i in range(idx + 1, min(len(all_lines), idx + context_lines) + 1)
                        ]

                        matches.append(
                            {
                                "file": rel_posix(file_path),
                                "line": idx,
                                "text": line,
                                "before": before,
                                "after": after,
                            }
                        )
                else:
                    # context_lines == 0: streaming scan
                    for i, line in enumerate(f, start=1):
                        if len(matches) >= max_results:
                            break
                        text = line.rstrip("\n")
                        if is_match(text):
                            matches.append(
                                {
                                    "file": rel_posix(file_path),
                                    "line": i,
                                    "text": text,
                                    "before": [],
                                    "after": [],
                                }
                            )

        except OSError:
            continue

    return {
        "path": path,
        "glob": glob,
        "query": query,
        "regex": regex,
        "case_sensitive": case_sensitive,
        "context_lines": context_lines,
        "files_scanned": files_scanned,
        "matches_returned": len(matches),
        "matches": matches,
    }


# -------------------------
# Tool: find (name/path search without reading content)
# -------------------------
@mcp.tool()
async def find(
    pattern: str,
    path: str = ".",
    type: Optional[str] = None,  # "file", "directory", or None
    include_hidden: bool = False,
    exclude_dirs: Optional[list[str]] = None,
    max_results: int = 200,
) -> dict[str, Any]:
    """Find files/directories by glob pattern on repo-relative paths.

    Args:
        pattern: Glob pattern matched against repo-relative POSIX paths (e.g. "**/*.csproj", "src/**/Program.cs").
        path: Base directory (relative to root) to search from.
        type: "file", "directory", or None (both).
        include_hidden: If False, skip hidden components.
        exclude_dirs: Directory names to prune (defaults to config excludes).
        max_results: Maximum number of results returned.

    Returns:
        A dict with:
          - 'results': list of repo-relative POSIX paths matching the pattern
          - 'results_returned': count
    """
    require_op("search")
    if max_results <= 0:
        raise ValueError("max_results must be > 0")
    if max_results > MAX_RESULTS:
        raise ValueError(f"max_results too large; cap is {MAX_RESULTS}")
    if type not in ["file", "directory", None]:
        raise ValueError("type must be 'file', 'directory', or None")

    base = resolve_safe_path(path, must_exist=True)
    excludes = tuple(exclude_dirs) if exclude_dirs is not None else CONFIG.default_exclude_dirs

    want_file = type == "file"
    want_dir = type == "directory"
    want_both = type is None

    results: list[str] = []

    if base.is_file():
        rp = rel_posix(base)
        if glob_match(rp, pattern) and (want_both or want_file):
            results.append(rp)
        return {"pattern": pattern, "path": path, "type": type, "results_returned": len(results), "results": results}

    for dirpath, dirnames, filenames in os.walk(base, topdown=True, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in excludes]
        if not include_hidden:
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]

        # directories
        if want_both or want_dir:
            for d in dirnames:
                p = Path(dirpath) / d
                rp = rel_posix(p)
                # handle hidden checks with careful relative pathing (check against ANY root?)
                # for now, if path is hidden, it's hidden.
                # but path_is_hidden takes relative path.
                # let's try to get relative to current walk base or just check name components
                if not include_hidden and p.name.startswith("."): # simplified check for top level
                   # deeper check:
                   pass
                
                # Check path_is_hidden against *primary* root was the old way.
                # Now we should check component-wise.
                # The existing path_is_hidden uses rel path.
                # Let's simple check:
                if not include_hidden and any(part.startswith(".") for part in p.parts[-1:]): # very loose
                    continue

                if glob_match(rp, pattern):
                    results.append(rp)
                    if len(results) >= max_results:
                        return {"pattern": pattern, "path": path, "type": type, "results_returned": len(results), "results": results}

        # files
        if want_both or want_file:
            for f in filenames:
                if not include_hidden and f.startswith("."):
                    continue
                p = Path(dirpath) / f
                rp = rel_posix(p)
                # Similar hidden check simplification or fix
                if not include_hidden and any(part.startswith(".") for part in p.parts[-1:]):
                     continue

                if glob_match(rp, pattern):
                    results.append(rp)
                    if len(results) >= max_results:
                        return {"pattern": pattern, "path": path, "type": type, "results_returned": len(results), "results": results}

    return {"pattern": pattern, "path": path, "type": type, "results_returned": len(results), "results": results}


# -------------------------
# Tool: tree (bounded)
# -------------------------
@mcp.tool()
async def tree(
    path: str = ".",
    max_depth: int = 3,
    include_hidden: bool = False,
    exclude_dirs: Optional[list[str]] = None,
    max_entries: int = 2000,
) -> str:
    """Returns an indented tree view of directories and files.

    Args:
        path: Path relative to the configured root.
        max_depth: Maximum depth to traverse (1 = immediate children only).
        include_hidden: If False, skips hidden files/directories.
        exclude_dirs: Directory names to skip. Defaults to config excludes.
        max_entries: Hard cap on printed entries (prevents huge trees).

    Returns:
        A string with indented tree structure, e.g.:
            src/
              models/
                user.py
              main.py
            README.md
    """
    require_op("list")
    if max_depth < 0:
        raise ValueError("max_depth must be >= 0")
    if max_entries <= 0:
        raise ValueError("max_entries must be > 0")
    if max_entries > MAX_TREE_ENTRIES:
        raise ValueError(f"max_entries too large; cap is {MAX_TREE_ENTRIES}")

    base = resolve_safe_path(path, must_exist=True)
    if not base.is_dir():
        raise ValueError(f"Not a directory: {path}")

    excludes = tuple(exclude_dirs) if exclude_dirs is not None else CONFIG.default_exclude_dirs

    lines: list[str] = []
    count = 0

    def add_line(s: str) -> None:
        nonlocal count
        if count >= max_entries:
            return
        lines.append(s)
        count += 1

    def walk_dir(dir_path: Path, depth: int, indent: str) -> None:
        nonlocal count
        if depth > max_depth or count >= max_entries:
            return

        try:
            entries = sorted(dir_path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return

        for entry in entries:
            if count >= max_entries:
                return

            name = entry.name
            if not include_hidden and name.startswith("."):
                continue

            if entry.is_dir() and name in excludes and not entry.is_symlink():
                continue

            suffix = "/" if entry.is_dir() and not entry.is_symlink() else ""
            add_line(f"{indent}{name}{suffix}")

            if entry.is_dir() and not entry.is_symlink():
                walk_dir(entry, depth + 1, indent + "  ")

    add_line(f"{Path(path).as_posix().rstrip('/') or '.'}/")
    walk_dir(base, depth=1, indent="  ")

    if count >= max_entries:
        add_line("  ... (truncated)")

    return "\n".join(lines)

# -------------------------
# Debugging helpers
# -------------------------

async def pick_first_nonempty_text_file(
    *,
    search_root: str = ".",
    max_candidates: int = 200,
    max_probe_bytes: int = 4096,
) -> str | None:
    """
    Find the first file under search_root that is:
      - non-empty
      - not binary (NUL-byte heuristic)

    Returns:
        Relative path (posix-ish) suitable for passing back into tools, or None.
    """
    # 1) Get a bounded list of files without assuming extensions
    found = await find("*", path=search_root, type="file", max_results=max_candidates)
    if not isinstance(found, dict):
        return None

    results = found.get("results", [])
    if not isinstance(results, list):
        return None

    # 2) Sort to keep selection deterministic across runs
    #    (otherwise os.walk order can vary)
    results = sorted([r for r in results if isinstance(r, str)])

    for rel_path in results:
        try:
            meta = await stat(rel_path)
            if not isinstance(meta, dict):
                continue
            size = int(meta.get("size_bytes", 0))
            if size <= 0:
                continue

            # 3) Probe first bytes via direct file read (bounded)
            #    We deliberately don't rely on extension/mime.
            p = resolve_safe_path(rel_path, must_exist=True)
            with p.open("rb") as bf:
                sample = bf.read(min(max_probe_bytes, size))
                if looks_binary(sample):
                    continue

            return rel_path
        except Exception:
            # Ignore unreadable files, permission issues, etc.
            continue

    return None

async def debug_main() -> None:
    """Smoke-test each tool once.

    Notes:
      - Uses only repo-relative paths (stateless, root-jailed).
      - Logs to stderr via logger.
      - Continues even if one tool fails.
    """

    async def safe_call(name: str, coro):
        try:
            limit = 400
            result = await coro
            # Keep logs readable; avoid dumping megabytes
            preview = result
            if isinstance(result, str) and len(result) > limit:
                preview = result[:limit] + "\n... (truncated)"
            elif isinstance(result, dict) and "content" in result and isinstance(result["content"], str):
                c = result["content"]
                if len(c) > limit:
                    result = dict(result)
                    result["content"] = c[:limit] + "\n... (truncated)"
            logger.info("[debug] %s OK: %r", name, preview)
            return result
        except Exception:
            logger.exception("[debug] %s FAILED", name)
            return None

    # 1) info
    await safe_call("info()", info())

    # 2) ls + tree on root
    await safe_call("ls('.')", ls("."))
    await safe_call("tree('.', max_depth=2)", tree(".", max_depth=2))

    # 3) Find a representative text file to use for read-ish tools
    test_file = await pick_first_nonempty_text_file(search_root=".")
    if not test_file:
        logger.warning("[debug] No suitable non-empty, non-binary file found for read tests.")
        return

    logger.info("[debug] Using test_file=%s", test_file)

    # 4) stat on file and root dir
    await safe_call("stat('.')", stat("."))
    await safe_call(f"stat('{test_file}')", stat(test_file))

    # 5) cat/head/tail/read_range on the chosen file
    await safe_call(f"head('{test_file}', lines=20)", head(test_file, lines=20))
    await safe_call(f"tail('{test_file}', lines=20)", tail(test_file, lines=20))
    await safe_call(f"read_range('{test_file}', 1..30)", read_range(test_file, start_line=1, end_line=30))

    # cat can be noisy; cap bytes aggressively in debug
    await safe_call(f"cat('{test_file}', max_bytes=2000)", cat(test_file, max_bytes=2000))

    # 6) grep: pick a query likely to exist in many repos
    await safe_call(
        f"grep('def ', glob='*.py', context_lines=1)",
        grep("def ", glob="*.py", context_lines=1, max_results=5),
    )


if __name__ == "__main__":
    if "--debug" in sys.argv:
        asyncio.run(debug_main())
    else:
        mcp.run()