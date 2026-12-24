"""Security enforcement: workspace sandboxing, auth, WS origin, safe JSON validation."""

from __future__ import annotations

import hmac
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from plotscope.config import ServerConfig


class SecurityError(Exception):
    """Raised when a security constraint is violated."""

    def __init__(self, message: str, status_code: int = 403, code: str = "security_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


_FORBIDDEN_KEY_PATTERNS = re.compile(
    r"(__proto__|constructor|prototype|^on[a-z]+$)",
    re.IGNORECASE,
)
_FORBIDDEN_VALUE_PATTERNS = re.compile(
    r"(javascript\s*:|<\s*script|</\s*script|data\s*:\s*text/html)",
    re.IGNORECASE,
)


class SecurityManager:
    def __init__(self, config: ServerConfig) -> None:
        self.config = config

    def resolve_workspace_path(
        self,
        raw_path: str | Path,
        *,
        must_exist: bool = True,
        for_write: bool = False,
    ) -> Path:
        """Resolve a user-supplied path and ensure it remains inside a registered workspace root.

        Prevents path traversal (`../`) and symlink escapes outside workspace roots.
        """
        if not raw_path or "\x00" in str(raw_path):
            raise SecurityError("Invalid path.", status_code=400, code="invalid_path")

        candidate = Path(raw_path)
        roots = self.config.workspace_roots

        if not candidate.is_absolute():
            # Resolve relative to the first matching workspace root (or primary root for write)
            if for_write:
                candidate = roots[0] / candidate
            else:
                found: Path | None = None
                for root in roots:
                    attempt = root / candidate
                    if attempt.exists():
                        found = attempt
                        break
                candidate = found if found is not None else (roots[0] / candidate)

        # Resolve symlinks strictly for existing paths or parent directories for writes
        try:
            if must_exist:
                resolved = candidate.resolve(strict=True)
            else:
                # Resolve existing ancestor to catch symlinked parent dirs escaping root
                resolved = candidate.resolve(strict=False)
        except FileNotFoundError as exc:
            raise SecurityError(
                f"Path does not exist: {raw_path}",
                status_code=404,
                code="file_not_found",
            ) from exc

        if not self._is_within_roots(resolved):
            raise SecurityError(
                f"Access denied: path '{raw_path}' resolves outside registered workspace roots.",
                status_code=403,
                code="path_outside_workspace",
            )

        # Also check every existing ancestor symlink along the path
        if not must_exist:
            parent = candidate.parent
            while parent != parent.parent:
                if parent.exists():
                    if not self._is_within_roots(parent.resolve(strict=True)):
                        raise SecurityError(
                            f"Access denied: parent symlink resolves outside workspace roots.",
                            status_code=403,
                            code="symlink_escape",
                        )
                    break
                parent = parent.parent

        return resolved

    def _is_within_roots(self, resolved: Path) -> bool:
        for root in self.config.workspace_roots:
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def check_export_target(self, raw_path: str | Path, *, overwrite: bool = False) -> Path:
        resolved = self.resolve_workspace_path(raw_path, must_exist=False, for_write=True)
        if resolved.exists():
            if resolved.is_dir():
                raise SecurityError(
                    f"Export target is a directory: {raw_path}",
                    status_code=400,
                    code="invalid_export_target",
                )
            if not overwrite:
                raise SecurityError(
                    f"File already exists: {raw_path}. Pass overwrite=true to replace it.",
                    status_code=409,
                    code="file_exists",
                )
        return resolved

    def verify_token(self, authorization_header: str | None, query_token: str | None = None) -> None:
        expected = self.config.token
        if not expected:
            return
        supplied: str | None = None
        if authorization_header and authorization_header.lower().startswith("bearer "):
            supplied = authorization_header[7:].strip()
        elif query_token:
            supplied = query_token.strip()

        if not supplied or not hmac.compare_digest(supplied, expected):
            raise SecurityError(
                "Unauthorized: valid bearer token required.",
                status_code=401,
                code="unauthorized",
            )

    def verify_ws_origin(self, origin: str | None, *, request_host: str | None = None) -> None:
        """Prevent Cross-Site WebSocket Hijacking by verifying Origin header.

        Allows:
        - Non-browser clients omitting Origin
        - Loopback origins (127.0.0.1, localhost, ::1)
        - Origins explicitly matching the configured bind host
        - Same-origin LAN/hostname access when bound to a non-loopback address
          (Origin netloc/hostname matches the HTTP Host header of the WebSocket request)
        - Explicitly configured `allow_external_origins`
        """
        if not origin:
            # Non-browser clients (Python/CLI) typically omit Origin
            return
        parsed = urlparse(origin)
        hostname = (parsed.hostname or "").lower()
        allowed_hosts = {"127.0.0.1", "localhost", "::1", self.config.host.lower()}
        if hostname in allowed_hosts:
            return
        if not self.config.is_loopback and request_host:
            # Same-origin check: compare Origin host[:port] with request Host header
            req_parsed = urlparse(f"http://{request_host}")
            req_hostname = (req_parsed.hostname or "").lower()
            if hostname and req_hostname and hostname == req_hostname:
                origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
                req_port = req_parsed.port or (443 if parsed.scheme == "https" else 80)
                if origin_port == req_port:
                    return
        if origin in self.config.allow_external_origins:
            return
        raise SecurityError(
            f"WebSocket origin rejected: {origin}",
            status_code=403,
            code="origin_rejected",
        )

    @staticmethod
    def validate_safe_backend_options(options: Any, *, max_depth: int = 6, max_keys: int = 100) -> None:
        """Ensure backend_options is pure safe JSON without executable or prototype-polluting keys."""
        if options is None:
            return
        key_counter = [0]

        def _walk(node: Any, depth: int) -> None:
            if depth > max_depth:
                raise SecurityError(
                    f"backend_options exceeds maximum nesting depth ({max_depth}).",
                    status_code=422,
                    code="unsafe_backend_options",
                )
            if isinstance(node, dict):
                for k, v in node.items():
                    if not isinstance(k, str):
                        raise SecurityError(
                            "backend_options keys must be strings.",
                            status_code=422,
                            code="unsafe_backend_options",
                        )
                    key_counter[0] += 1
                    if key_counter[0] > max_keys:
                        raise SecurityError(
                            f"backend_options exceeds maximum key count ({max_keys}).",
                            status_code=422,
                            code="unsafe_backend_options",
                        )
                    if _FORBIDDEN_KEY_PATTERNS.search(k):
                        raise SecurityError(
                            f"Disallowed key in backend_options: '{k}'",
                            status_code=422,
                            code="unsafe_backend_options",
                        )
                    _walk(v, depth + 1)
            elif isinstance(node, list):
                for item in node:
                    _walk(item, depth + 1)
            elif isinstance(node, str):
                if _FORBIDDEN_VALUE_PATTERNS.search(node):
                    raise SecurityError(
                        "Disallowed executable/HTML pattern in backend_options string.",
                        status_code=422,
                        code="unsafe_backend_options",
                    )
            elif isinstance(node, (int, float, bool)) or node is None:
                return
            else:
                raise SecurityError(
                    f"Unsupported value type in backend_options: {type(node).__name__}",
                    status_code=422,
                    code="unsafe_backend_options",
                )

        _walk(options, 0)
