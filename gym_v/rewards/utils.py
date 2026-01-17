"""
Utilities shared across reward implementations.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
import torch


def _parse_device(value: Any) -> torch.device | None:
    if value is None:
        return None
    if isinstance(value, torch.device):
        return value
    if isinstance(value, str):
        if value.lower() == "auto":
            return None
        return torch.device(value)
    raise TypeError(f"Unsupported device type: {type(value)}")


_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _parse_dtype(value: Any) -> torch.dtype | None:
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        key = value.lower()
        if key not in _DTYPE_ALIASES:
            raise ValueError(
                f"Unknown dtype '{value}'. Supported: {sorted(_DTYPE_ALIASES.keys())}"
            )
        return _DTYPE_ALIASES[key]
    raise TypeError(f"Unsupported dtype type: {type(value)}")


def _is_video_batch(batch) -> bool:
    if isinstance(batch, torch.Tensor):
        return batch.dim() == 5
    if getattr(batch, "ndim", None) == 5:
        return True
    if isinstance(batch, list | tuple):
        for item in batch:
            if isinstance(item, list | tuple):
                return True
            if torch.is_tensor(item) and item.dim() == 4:
                return True
            if getattr(item, "ndim", None) == 4:
                return True
    return False


def to_nhwc_uint8(images) -> np.ndarray:
    """Convert common image inputs to NHWC uint8 numpy array."""
    if isinstance(images, Image.Image):
        return np.asarray(images.convert("RGB"), dtype=np.uint8)[None, ...]
    if isinstance(images, str | Path | bytes | bytearray | memoryview):
        pil_list = to_pil_list(images)
        return np.stack([np.asarray(img.convert("RGB")) for img in pil_list], axis=0)
    if isinstance(images, torch.Tensor):
        tensor = images
        if tensor.dtype != torch.uint8:
            tensor = (tensor * 255).round().clamp(0, 255).to(torch.uint8)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.shape[1] in (1, 3):
            tensor = tensor.permute(0, 2, 3, 1)
        return tensor.cpu().numpy()

    if isinstance(images, np.ndarray):
        arr = images
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.shape[-1] not in (1, 3) and arr.shape[1] in (1, 3):
            arr = np.transpose(arr, (0, 2, 3, 1))
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(arr, 0.0, 1.0) * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    if isinstance(images, list | tuple):
        pil_list = to_pil_list(images)
        return np.stack([np.asarray(img.convert("RGB")) for img in pil_list], axis=0)

    raise TypeError(f"Unsupported image type: {type(images)}")


def to_pil_list(images) -> list[Image.Image]:
    """Convert inputs to a list of PIL Images."""
    if isinstance(images, Image.Image):
        return [images if images.mode == "RGB" else images.convert("RGB")]
    if isinstance(images, str | Path):
        with Image.open(images) as img:
            return [img.convert("RGB")]
    if isinstance(images, bytes | bytearray | memoryview):
        with Image.open(io.BytesIO(images)) as img:
            return [img.convert("RGB")]
    if isinstance(images, list | tuple):
        out = []
        for img in images:
            if isinstance(img, Image.Image):
                out.append(img if img.mode == "RGB" else img.convert("RGB"))
            elif isinstance(img, str | Path):
                with Image.open(img) as pil:
                    out.append(pil.convert("RGB"))
            elif isinstance(img, bytes | bytearray | memoryview):
                with Image.open(io.BytesIO(img)) as pil:
                    out.append(pil.convert("RGB"))
            elif isinstance(img, np.ndarray):
                out.append(Image.fromarray(_to_uint8(img)).convert("RGB"))
            elif torch.is_tensor(img):
                out.append(Image.fromarray(_to_uint8(img.cpu().numpy())).convert("RGB"))
            else:
                raise TypeError(f"Unsupported element type in list: {type(img)}")
        return out
    if isinstance(images, np.ndarray):
        arr = images
        if arr.ndim == 3:
            arr = arr[None, ...]
        return [Image.fromarray(_to_uint8(frame)).convert("RGB") for frame in arr]
    if torch.is_tensor(images):
        return to_pil_list(images.cpu().numpy())
    raise TypeError(f"Unsupported image type: {type(images)}")


def to_uint8(array):
    """Convert array-like image data to a uint8 HWC numpy array."""
    return _to_uint8(array)


def to_nchw_uint8_tensor(
    images,
    device: torch.device | str | None = None,
    *,
    flatten_video: bool = False,
) -> torch.Tensor:
    """Convert common image inputs to a NCHW uint8 torch tensor."""
    if torch.is_tensor(images):
        tensor = images
        if flatten_video and tensor.dim() == 5:
            if tensor.shape[2] in (1, 3, 4):
                tensor = tensor.reshape(
                    -1, *tensor.shape[2:]
                )  # N,F,C,H,W -> (N*F),C,H,W
            elif tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.reshape(
                    -1, *tensor.shape[2:]
                )  # N,F,H,W,C -> (N*F),H,W,C

        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 4:
            raise ValueError(
                f"Expected 3D/4D image tensor, got shape {tuple(tensor.shape)}."
            )

        if tensor.shape[1] in (1, 3, 4):
            nchw = tensor
        elif tensor.shape[-1] in (1, 3, 4):
            nchw = tensor.permute(0, 3, 1, 2)
        else:
            raise ValueError(
                f"Unsupported image tensor shape {tuple(tensor.shape)} (can't infer channels)."
            )

        if nchw.shape[1] == 1:
            nchw = nchw.repeat(1, 3, 1, 1)
        elif nchw.shape[1] == 4:
            nchw = nchw[:, :3, :, :]
        elif nchw.shape[1] != 3:
            raise ValueError(f"Unsupported channel count: {nchw.shape[1]}")

        if nchw.dtype != torch.uint8:
            if nchw.is_floating_point():
                if nchw.numel() and nchw.max() <= 1.0:
                    nchw = nchw * 255.0
                nchw = nchw.round().clamp(0, 255).to(torch.uint8)
            else:
                nchw = nchw.clamp(0, 255).to(torch.uint8)

        if device is not None:
            nchw = nchw.to(device)
        return nchw

    nhwc = to_nhwc_uint8(images)
    tensor = torch.from_numpy(nhwc)
    if device is not None:
        tensor = tensor.to(device)
    tensor = tensor.permute(0, 3, 1, 2)
    if tensor.shape[1] == 1:
        tensor = tensor.repeat(1, 3, 1, 1)
    elif tensor.shape[1] == 4:
        tensor = tensor[:, :3, :, :]
    return tensor.to(torch.uint8)


def to_nchw_float_tensor(
    images,
    device: torch.device | str | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    normalize: bool | Literal["auto"] = "auto",
    flatten_video: bool = False,
) -> torch.Tensor:
    """Convert common image inputs to a NCHW float torch tensor (typically in [0, 1])."""
    if torch.is_tensor(images):
        tensor = images
        if flatten_video and tensor.dim() == 5:
            if tensor.shape[2] in (1, 3, 4):
                tensor = tensor.reshape(
                    -1, *tensor.shape[2:]
                )  # N,F,C,H,W -> (N*F),C,H,W
            elif tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.reshape(
                    -1, *tensor.shape[2:]
                )  # N,F,H,W,C -> (N*F),H,W,C

        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 4:
            raise ValueError(
                f"Expected 3D/4D image tensor, got shape {tuple(tensor.shape)}."
            )

        if tensor.shape[1] in (1, 3, 4):
            nchw = tensor
        elif tensor.shape[-1] in (1, 3, 4):
            nchw = tensor.permute(0, 3, 1, 2)
        else:
            raise ValueError(
                f"Unsupported image tensor shape {tuple(tensor.shape)} (can't infer channels)."
            )

        if nchw.shape[1] == 1:
            nchw = nchw.repeat(1, 3, 1, 1)
        elif nchw.shape[1] == 4:
            nchw = nchw[:, :3, :, :]
        elif nchw.shape[1] != 3:
            raise ValueError(f"Unsupported channel count: {nchw.shape[1]}")

        if device is not None:
            nchw = nchw.to(device)

        orig_is_float = nchw.is_floating_point()
        nchw = nchw.to(dtype=dtype)

        if normalize is True:
            nchw = nchw / 255.0
        elif normalize == "auto":
            if not orig_is_float:
                nchw = nchw / 255.0
            elif nchw.numel() and nchw.max() > 1.0:
                nchw = nchw / 255.0

        return nchw

    nhwc = to_nhwc_uint8(images)
    tensor = torch.from_numpy(nhwc)
    if device is not None:
        tensor = tensor.to(device)
    tensor = tensor.to(dtype=dtype) / 255.0
    tensor = tensor.permute(0, 3, 1, 2)
    if tensor.shape[1] == 1:
        tensor = tensor.repeat(1, 3, 1, 1)
    elif tensor.shape[1] == 4:
        tensor = tensor[:, :3, :, :]
    return tensor


def to_nfhwc_uint8_numpy(videos) -> np.ndarray:
    """Convert video batch inputs to a N,F,H,W,C uint8 numpy array (C=3).

    Supports torch tensors / numpy arrays in either N,F,C,H,W or N,F,H,W,C layout.
    """
    if torch.is_tensor(videos):
        if videos.dim() != 5:
            raise ValueError(
                f"Expected a 5D video tensor, got shape {tuple(videos.shape)}."
            )
        n, f = int(videos.shape[0]), int(videos.shape[1])
        frames = to_nchw_uint8_tensor(videos, device="cpu", flatten_video=True)
        hwc = frames.permute(0, 2, 3, 1).contiguous().numpy()  # (N*F),H,W,C
        return hwc.reshape(n, f, hwc.shape[1], hwc.shape[2], hwc.shape[3])

    if isinstance(videos, np.ndarray):
        arr = videos
        if arr.ndim != 5:
            raise ValueError(f"Expected a 5D video array, got shape {arr.shape}.")
        if arr.shape[-1] in (1, 3, 4):
            nfhwc = arr
        elif arr.shape[2] in (1, 3, 4):
            nfhwc = np.transpose(arr, (0, 1, 3, 4, 2))
        else:
            raise ValueError(
                f"Unsupported video array shape {arr.shape} (can't infer channels)."
            )

        if nfhwc.dtype != np.uint8:
            if np.issubdtype(nfhwc.dtype, np.floating):
                max_val = float(nfhwc.max()) if nfhwc.size else 1.0
                min_val = float(nfhwc.min()) if nfhwc.size else 0.0
                if max_val <= 1.0 and min_val >= 0.0:
                    nfhwc = (nfhwc * 255.0).round()
                else:
                    nfhwc = np.clip(nfhwc, 0.0, 255.0).round()
            else:
                nfhwc = np.clip(nfhwc, 0, 255)
            nfhwc = nfhwc.astype(np.uint8)

        if nfhwc.shape[-1] == 1:
            nfhwc = np.repeat(nfhwc, 3, axis=-1)
        elif nfhwc.shape[-1] == 4:
            nfhwc = nfhwc[..., :3]
        elif nfhwc.shape[-1] != 3:
            raise ValueError(f"Unsupported channel count: {nfhwc.shape[-1]}")

        return nfhwc

    raise TypeError(f"Unsupported video type: {type(videos)}")


def _to_uint8(array):
    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim != 3:
        raise ValueError("Images must be 2D or 3D arrays.")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(arr.max()) if arr.size else 1.0
            min_val = float(arr.min()) if arr.size else 0.0
            if max_val <= 1.0 and min_val >= 0.0:
                arr = (arr * 255.0).round()
            else:
                arr = np.clip(arr, 0.0, 255.0).round()
        else:
            arr = np.clip(arr, 0, 255)
        arr = arr.astype(np.uint8)
    return arr
