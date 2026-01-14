from typing import Any

import requests

from gym_v.core import Observation
from gym_v.tools.base import BaseTool


class ExternalModelTool(BaseTool):
    """
    A tool that acts as a client for an OpenAI-compatible external model API.
    It takes a text prompt and optionally uses the current agent's observation images.
    """

    def __init__(
        self,
        name: str,
        description: str,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
    ):
        super().__init__(name, description)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def execute(
        self, prompt: str, images: list[str] | None = None, **kwargs
    ) -> Observation:
        """
        Call the external model.
        Returns the result wrapped in an Observation.
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        messages = []
        if images:
            content_list: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in images:
                img_url = (
                    img
                    if img.startswith(("http", "data:"))
                    else f"data:image/jpeg;base64,{img}"
                )
                content_list.append(
                    {"type": "image_url", "image_url": {"url": img_url}}
                )
            messages.append({"role": "user", "content": content_list})
        else:
            messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.0),
            "max_tokens": kwargs.get("max_tokens", 1024),
        }

        try:
            url = f"{self.base_url}/chat/completions"
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()

            data = response.json()
            content = data["choices"][0]["message"]["content"]

            # Wrap result in Observation
            # Since external models usually return text, we put it in the 'text' field.
            # 'image' is required by Observation, we can set it to None if allowed by the validator,
            # OR typically we assume tool outputs might not have images unless they are generative image models.
            # Looking at core.py, Observation requires 'image' field unless validator handles None.
            # The field definition is `image: Image.Image | list[Image.Image] | None`. So None is allowed type-wise,
            # but the validator `_require_content` checks `if self.image is None and self.text is None`.
            # So as long as text is present, image can be None.
            return Observation(image=None, text=content, metadata={"source": self.name})

        except Exception as e:
            return Observation(
                image=None,
                text=f"Error calling external model '{self.name}': {str(e)}",
                metadata={"error": True},
            )

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "The specific question, instruction, or prompt you want this model to process.",
                        }
                    },
                    "required": ["prompt"],
                },
            },
        }
