"""External model tools implementation."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import mimetypes
from typing import Any, Protocol

from gym_v.tools.core import ToolResult


class OpenAIClient(Protocol):
    """Protocol for OpenAI-compatible client."""

    class Chat:
        class Completions:
            def create(self, **kwargs) -> Any: ...

        completions: Completions

    chat: Chat


@dataclass
class OpenAIModelTool:
    """Generic tool for calling OpenAI-compatible models."""

    name: str
    description: str
    client: OpenAIClient
    model: str

    @property
    def parameters(self) -> dict[str, Any]:
        """JSON schema for the tool."""
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The text prompt to send to the model.",
                },
                "image_path": {
                    "type": "string",
                    "description": "Optional absolute path to an image file to include in the prompt.",
                },
            },
            "required": ["prompt"],
        }

    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def run(self, args: dict[str, Any]) -> ToolResult:
        prompt = args.get("prompt")
        image_path = args.get("image_path")

        if not prompt:
            return ToolResult(
                name=self.name,
                call_id="",
                ok=False,
                output_text="",
                error="Missing required argument 'prompt'",
            )

        messages: list[dict[str, Any]] = []
        user_content: list[dict[str, Any]] = []

        # Add text prompt
        user_content.append({"type": "text", "text": prompt})

        # Add image if provided
        if image_path:
            try:
                base64_image = self._encode_image(image_path)
                mime_type, _ = mimetypes.guess_type(image_path)
                if not mime_type:
                    mime_type = "image/jpeg"  # Default fallback

                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{base64_image}"},
                    }
                )
            except Exception as e:
                return ToolResult(
                    name=self.name,
                    call_id="",
                    ok=False,
                    output_text="",
                    error=f"Failed to process image: {str(e)}",
                )

        messages.append({"role": "user", "content": user_content})

        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages
            )
            message = response.choices[0].message
            output = message.content or ""

            content: list[dict[str, Any]] = []
            if output:
                content.append({"type": "text", "text": output})

            return ToolResult(
                name=self.name,
                call_id="",
                ok=True,
                output_text=output,
                content=content,
            )
        except Exception as e:
            return ToolResult(
                name=self.name, call_id="", ok=False, output_text="", error=str(e)
            )
