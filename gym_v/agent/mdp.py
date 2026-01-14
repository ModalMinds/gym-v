import json
from typing import Any

from gym_v.agent.base import BaseAgent
from gym_v.agent.utils import call_openai_client
from gym_v.core import Observation
from gym_v.tools.base import BaseTool


class MDPAgent(BaseAgent):
    """
    MDPAgent that maps observations to actions, with support for internal tool execution loops.
    """

    def __init__(
        self,
        client: Any,
        model_name: str,
        tools: list[BaseTool] | None = None,
        max_tool_steps: int = 5,
        system_prompt: str = "You are a helpful agent acting in an environment.",
    ):
        self.client = client
        self.model_name = model_name
        self.tools = {tool.name: tool for tool in tools} if tools else {}
        self.max_tool_steps = max_tool_steps
        self.system_prompt = system_prompt

        # Prepare tools schema for the API
        self.tools_schema = (
            [tool.schema for tool in self.tools.values()] if self.tools else None
        )

    def rollout(self, observation: Observation) -> Any:
        """
        Rollout logic with internal tool execution loop.

        Args:
            observation: The initial environment observation.

        Returns:
            The final action to be taken in the environment.
        """

        # 1. Initialize conversation with system prompt and observation
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Observation: {observation.text}"},
            # Note: For multimodal agents, you'd insert image logic here
            # (e.g., base64 encoding observation.image into the message)
        ]

        steps = 0
        while steps < self.max_tool_steps:
            # 2. Call the model using the helper function
            message = call_openai_client(
                client=self.client,
                model=self.model_name,
                messages=messages,
                tools=self.tools_schema,
                temperature=0.0,
            )

            messages.append(message)  # Append model's response/thought to history

            # 3. Check for tool calls
            if not message.tool_calls:
                # No tool calls -> This is the final answer/action
                return message.content

            # 4. Execute tool calls
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)

                if tool_name in self.tools:
                    # Execute the tool
                    # Pass images to all tools; tools that don't need them (like PythonInterpreter)
                    # will ignore them via **kwargs.
                    tool_result_obs = self.tools[tool_name].execute(
                        **tool_args, images=self._get_image_list(observation)
                    )

                    # 5. Feed tool result back to model
                    # The result is an Observation object. We extract text for the conversation history.
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_result_obs.text,
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": f"Error: Tool '{tool_name}' not found.",
                        }
                    )

            steps += 1

        # If we exceed max steps, return the last content or specific failure message
        return (
            messages[-1].content
            if messages[-1].content
            else "Error: Max tool steps exceeded."
        )

    def _get_image_list(self, observation: Observation) -> list[str]:
        """Helper to extract images from observation as list of base64/urls if needed."""
        # This is a placeholder. Real implementation needs to convert PIL images in observation.image
        # to base64 strings or URLs that ExternalModelTool expects.
        # For now returning empty list or implementing simple conversion if observation has images.
        import base64
        from io import BytesIO

        images = []
        if observation.image:
            obs_images = (
                observation.image
                if isinstance(observation.image, list)
                else [observation.image]
            )
            for img in obs_images:
                if img:
                    buffered = BytesIO()
                    img.save(buffered, format="JPEG")
                    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                    images.append(img_str)
        return images
