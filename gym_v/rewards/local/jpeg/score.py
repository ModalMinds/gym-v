from __future__ import annotations

import io

from flow_grpo.rewards.utils import to_pil_list


class JPEGSizeScorer:
    def __init__(self, quality: int = 95) -> None:
        self.quality = quality

    def __call__(self, images) -> list[float]:
        pil_images = to_pil_list(images)
        buffers = []
        for image in pil_images:
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=self.quality)
            buffers.append(buf.tell() / 1000.0)
        return buffers
