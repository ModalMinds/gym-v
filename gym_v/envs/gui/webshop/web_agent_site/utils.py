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


def resolve_webshop_paths(
    *,
    items_file: str | os.PathLike | None = None,
    attrs_file: str | os.PathLike | None = None,
    human_attrs_file: str | os.PathLike | None = None,
) -> WebShopPaths:
    """Resolve required WebShop dataset paths.

    We **do not** vendor the large WebShop dataset into gym-v. Users must provide paths.
    """
    # Default paths (bundled in gym-v if available)
    from importlib import resources

    data_dir = resources.files("gym_v.envs.gui.webshop.web_agent_site") / "data"
    default_items = data_dir / "items_shuffle_1000.json"
    default_attrs = data_dir / "items_ins_v2_1000.json"
    default_human = data_dir / "items_human_ins.json"

    items = Path(items_file or default_items).expanduser().resolve()
    attrs = Path(attrs_file or default_attrs).expanduser().resolve()

    human = None
    if human_attrs_file:
        human = Path(human_attrs_file).expanduser().resolve()
    elif default_human.exists():  # Fallback for human if not provided but available
        human = default_human

    if not items.exists():
        raise FileNotFoundError(
            f"WebShop items file not found: {items}. Provide `items_file=...` or set WEBSHOP_ITEMS_FILE."
        )
    if not attrs.exists():
        raise FileNotFoundError(
            f"WebShop attrs file not found: {attrs}. Provide `attrs_file=...` or set WEBSHOP_ATTRS_FILE."
        )

    return WebShopPaths(items_file=items, attrs_file=attrs, human_attrs_file=human)
