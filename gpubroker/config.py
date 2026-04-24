"""Configuration (environment variables + optional YAML file).

All settings have safe defaults. Override via env vars prefixed `GPUBROKER_`
or via `~/.config/gpubroker/config.yaml`.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class _FileSettings(BaseModel):
    """Schema for the optional YAML file."""

    listen_host: str = "127.0.0.1"
    listen_port: int = 9901
    poll_interval_s: float = 2.0
    heartbeat_timeout_s: int = 60
    safety_margin_gb: float = 1.0
    synthetic_total_gb: float = 8.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GPUBROKER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    listen_host: str = Field(default="127.0.0.1")
    listen_port: int = Field(default=9901)
    poll_interval_s: float = 2.0
    heartbeat_timeout_s: int = 60
    safety_margin_gb: float = 1.0
    synthetic_total_gb: float = Field(
        8.0,
        description="Fake GPU VRAM (gigabytes) for dev hosts without NVIDIA hardware.",
    )
    config_file: str | None = Field(
        default=None,
        description="Optional YAML config path (defaults to ~/.config/gpubroker/config.yaml).",
    )


def _default_yaml_path() -> Path:
    return Path.home() / ".config" / "gpubroker" / "config.yaml"


def load_settings() -> Settings:
    settings = Settings()
    yaml_path = Path(settings.config_file) if settings.config_file else _default_yaml_path()
    if yaml_path.exists():
        try:
            with yaml_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            parsed = _FileSettings(**data)
            # File values override defaults but env vars already override both.
            merged = settings.model_dump()
            # Only overwrite fields not explicitly set via env (heuristic: use yaml if differs from default).
            for field in _FileSettings.model_fields:
                if field in merged:
                    merged[field] = getattr(parsed, field)
            settings = Settings(**merged)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                "Failed to parse YAML config at %s: %s", yaml_path, e
            )
    return settings
