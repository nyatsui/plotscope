"""Server configuration and runtime settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def default_frontend_dir() -> Path:
    here = Path(__file__).resolve()
    # server/plotscope/config.py -> repo root -> frontend
    candidate = here.parents[2] / "frontend"
    if candidate.exists():
        return candidate
    return Path.cwd() / "frontend"


@dataclass
class ServerConfig:
    workspace_roots: list[Path] = field(default_factory=lambda: [Path.cwd().resolve()])
    host: str = "127.0.0.1"
    port: int = 8765
    token: str | None = None
    max_request_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_concurrent_transforms: int = 2
    default_max_points: int = 4000
    frontend_dir: Path = field(default_factory=default_frontend_dir)
    state_dir: Path | None = None
    allow_external_origins: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.workspace_roots = [Path(r).resolve() for r in self.workspace_roots]
        self.frontend_dir = Path(self.frontend_dir).resolve()
        if self.state_dir is None:
            self.state_dir = self.workspace_roots[0] / ".plotscope"
        else:
            self.state_dir = Path(self.state_dir).resolve()
        if self.token is None:
            env_token = os.environ.get("PLOTSCOPE_TOKEN")
            if env_token:
                self.token = env_token

    @property
    def is_loopback(self) -> bool:
        return self.host in ("127.0.0.1", "localhost", "::1")

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{host}:{self.port}"
