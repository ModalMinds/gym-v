import os
import sys
from pathlib import Path
from typing import Iterable, List


def _resolve_gedit_root(root: str | None) -> Path:
    if root:
        return Path(root)
    env_root = os.getenv("FLOW_GRPO_GEDIT_ROOT")
    if env_root:
        return Path(env_root)
    return Path("/Users/ljq/Desktop/GR_Bench/Bagel/eval/gen/gedit")


def _ensure_viescore_on_path(gedit_root: Path) -> None:
    viescore_root = gedit_root / "viescore"
    if not viescore_root.exists():
        raise FileNotFoundError(f"viescore not found under {gedit_root}")
    for path in (gedit_root, viescore_root):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


class GEditScorer:
    def __init__(
        self,
        gedit_root: str | None = None,
        backbone: str = "gpt4o",
        task: str = "tie",
        key_path: str | None = None,
        azure_endpoint: str = "",
    ) -> None:
        gedit_root_path = _resolve_gedit_root(gedit_root)
        _ensure_viescore_on_path(gedit_root_path)
        from viescore import VIEScore

        self.scorer = VIEScore(backbone=backbone, task=task, key_path=key_path, azure_endpoint=azure_endpoint)

    def __call__(
        self,
        source_images: Iterable,
        edited_images: Iterable,
        instructions: Iterable[str],
    ) -> List[List[float]]:
        results: List[List[float]] = []
        for source_image, edited_image, instruction in zip(source_images, edited_images, instructions):
            score_list = self.scorer.evaluate([source_image, edited_image], instruction, extract_all_score=True)
            results.append(score_list)
        return results
