"""Utility functions for agents."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import time
from typing import Any

from PIL import Image

from gym_v.core import Observation
from gym_v.tools.core import ToolResult


def save_observation_image(image: Image.Image | list[Image.Image]) -> str | list[str]:
    """Save a PIL image (or list of images) to a temporary file and return the absolute path(s).

    Args:
        image: The PIL Image (or list of images) to save.

    Returns:
        The absolute path to the saved image file, or a list of paths if input is a list.
    """
    if isinstance(image, list):
        # Recursive call for each image, type ignore because the recursive return is handled
        return [save_observation_image(img) for img in image]  # type: ignore

    # Create a unique filename based on timestamp and random suffix to avoid collisions in loops
    timestamp = int(time.time() * 1000)
    # Use id(image) to further ensure uniqueness if called rapidly
    filename = f"gym_v_obs_{timestamp}_{id(image)}.png"
    temp_dir = tempfile.gettempdir()
    path = os.path.join(temp_dir, filename)

    image.save(path, format="PNG")
    return path


def cleanup_temp_files(paths: list[str]) -> None:
    """Delete temporary files.

    Args:
        paths: List of file paths to delete.
    """
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass  # Ignore errors during cleanup


def encode_image_to_base64(image: Image.Image | list[Image.Image]) -> str | list[str]:
    """Convert PIL image (or list of images) to base64 string(s).

    Args:
        image: The PIL Image (or list) to encode.

    Returns:
        The base64 encoded string(s).
    """
    if isinstance(image, list):
        return [encode_image_to_base64(img) for img in image]  # type: ignore

    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def construct_user_message(
    observation: Observation, image_path: str | list[str] | None = None
) -> dict[str, Any]:
    """Convert Observation into an OpenAI-compatible user message.

    Args:
        observation: The environment observation.
        image_path: Optional path (or list of paths) to the saved image file on disk.

    Returns:
        A dictionary representing the user message.
    """
    content: list[dict[str, Any]] = []

    # Add text content if present
    text_parts = []
    if observation.text:
        text_parts.append(observation.text)

    if image_path:
        if isinstance(image_path, list):
            paths_str = ", ".join(image_path)
            text_parts.append(
                f"\n[System Note] The current observation images have been saved to: {paths_str}. If you need to use a tool that requires an image path, please use one of these paths."
            )
        else:
            text_parts.append(
                f"\n[System Note] The current observation image has been saved to: {image_path}. If you need to use a tool that requires an image path, please use this path."
            )

    if text_parts:
        content.append({"type": "text", "text": "\n".join(text_parts)})

    # Add image content if present
    if observation.image:
        base64_result = encode_image_to_base64(observation.image)

        # Normalize to list for consistent processing
        if isinstance(base64_result, list):
            base64_list = base64_result
        else:
            base64_list = [base64_result]

        for b64 in base64_list:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )

    return {"role": "user", "content": content}


def format_tool_output(tool_result: ToolResult) -> dict[str, Any]:
    """Format ToolResult into a tool message for conversation history.

    Args:
        tool_result: The result from tool execution.

    Returns:
        A dictionary representing the tool message.
    """
    # Use structured multimodal content if available
    if tool_result.content:
        content = tool_result.content
    else:
        # Fallback to output_text but wrap it in the standard list format
        text = (
            tool_result.output_text if tool_result.ok else f"Error: {tool_result.error}"
        )
        content = [{"type": "text", "text": text}]

    return {
        "role": "tool",
        "tool_call_id": tool_result.call_id,
        "name": tool_result.name,
        "content": content,
    }
