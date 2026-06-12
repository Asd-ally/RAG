"""Prompt 模板加载器 — 支持多场景模板配置"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
_SAFE_PROMPT_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

_cache: dict[str, dict] = {}


def load_prompt(name: str = "default") -> dict:
    """加载指定名称的 Prompt 模板"""
    if not _SAFE_PROMPT_NAME.fullmatch(str(name)):
        logger.warning("invalid prompt name '%s', using default", name)
        name = "default"

    if name in _cache:
        return _cache[name]

    path = _PROMPT_DIR / f"{name}.yaml"
    if not path.exists():
        logger.warning("prompt '%s' not found at %s, using default", name, path)
        return load_prompt("default")

    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        _cache[name] = data
        logger.debug("loaded prompt: %s", name)
        return data
    except Exception as exc:
        logger.error("failed to load prompt '%s': %s", name, exc)
        if name != "default":
            return load_prompt("default")
        raise


def list_prompts() -> list[dict]:
    """列出所有可用 Prompt 模板"""
    prompts = []
    for path in sorted(_PROMPT_DIR.glob("*.yaml")):
        try:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            prompts.append({
                "name": data.get("name", path.stem),
                "description": data.get("description", ""),
            })
        except Exception:
            pass
    return prompts


def get_prompt_text(name: str = "default") -> str:
    """获取 Prompt 模板文本"""
    data = load_prompt(name)
    template = data.get("template", "")
    if not template:
        logger.warning("prompt '%s' has no template field", name)
        return ""
    return template.strip()
