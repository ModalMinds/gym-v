from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import random


def generate_mturk_code(session_id: str) -> str:
    sha = hashlib.sha1(session_id.encode())
    return sha.hexdigest()[:10].upper()


def random_session_id(k: int = 10) -> str:
    import string

    return "".join(random.choices(string.ascii_lowercase, k=k))


@dataclass(frozen=True)
class WebShopPaths:
    items_file: Path
    attrs_file: Path
    human_attrs_file: Path | None = None


def _env_path(name: str) -> Path | None:
    v = os.getenv(name)
    if not v:
        return None
    return Path(v).expanduser().resolve()


def resolve_webshop_paths(
    *,
    items_file: str | os.PathLike | None = None,
    attrs_file: str | os.PathLike | None = None,
    human_attrs_file: str | os.PathLike | None = None,
) -> WebShopPaths:
    """Resolve required WebShop dataset paths.

    We **do not** vendor the large WebShop dataset into gym-v. Users must provide paths.
    Defaults can be provided via env vars:
    - WEBSHOP_ITEMS_FILE
    - WEBSHOP_ATTRS_FILE
    - WEBSHOP_HUMAN_ATTRS_FILE (optional)
    """

    items = (
        Path(items_file).expanduser().resolve()
        if items_file
        else _env_path("WEBSHOP_ITEMS_FILE")
    )
    attrs = (
        Path(attrs_file).expanduser().resolve()
        if attrs_file
        else _env_path("WEBSHOP_ATTRS_FILE")
    )
    human = (
        Path(human_attrs_file).expanduser().resolve()
        if human_attrs_file
        else _env_path("WEBSHOP_HUMAN_ATTRS_FILE")
    )

    if items is None or not items.exists():
        raise FileNotFoundError(
            "WebShop items file not found. Provide `items_file=...` or set WEBSHOP_ITEMS_FILE. "
            "Example (small): items_shuffle_1000.json"
        )
    if attrs is None or not attrs.exists():
        raise FileNotFoundError(
            "WebShop attrs file not found. Provide `attrs_file=...` or set WEBSHOP_ATTRS_FILE. "
            "Example (small): items_ins_v2_1000.json"
        )
    if human is not None and not human.exists():
        human = None

    return WebShopPaths(items_file=items, attrs_file=attrs, human_attrs_file=human)
