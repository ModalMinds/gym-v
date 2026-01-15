"""Simple agent implementation."""

from __future__ import annotations

import logging
from typing import Any

from gym_v.agents.core import Agent
from gym_v.agents.utils import (
    cleanup_temp_files,
    construct_user_message,
    format_tool_output,
    save_observation_image,
)
from gym_v.core import Observation
from gym_v.tools.core import Tool, ToolAPI, ToolRegistry

logger = logging.getLogger(__name__)


class SimpleAgent(Agent):
    """A simple agent that interacts with the environment using LLM and tools.

    It maintains a conversation history within an episode and handles the tool-use loop.
    """

    def __init__(
        self,
        client: Any,
        tools: list[Tool],
        model: str = "gpt-4o",
        system_prompt: str = "You are a helpful agent playing a game. You can use tools to help you. Output the final action as text.",
        max_tool_iterations: int = 5,
    ):
        """Initialize the SimpleAgent.

        Args:
            client: The OpenAI-compatible client.
            tools: List of available tools.
            model: The model name to use.
            system_prompt: The system prompt.
            max_tool_iterations: Maximum number of tool execution turns per step.
        """
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.max_tool_iterations = max_tool_iterations

        # Initialize tool handling
        registry = ToolRegistry(tools)
        self.tool_api = ToolAPI(registry)
        self.tool_definitions = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

        # Internal state
        self.messages: list[dict[str, Any]] = []
        self.temp_files: list[str] = []

    def reset(self) -> None:
        """Reset the agent state."""
        self.messages = []
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})

        cleanup_temp_files(self.temp_files)
        self.temp_files = []

    def act(self, observation: Observation) -> dict[str, Any]:
        """Process observation and return action."""
        # 1. Handle image and save to temp file
        image_path = None
        if observation.image:
            image_path = save_observation_image(observation.image)
            if isinstance(image_path, list):
                self.temp_files.extend(image_path)
            else:
                self.temp_files.append(image_path)

        # 2. Construct user message and add to history
        user_msg = construct_user_message(observation, image_path)
        self.messages.append(user_msg)

        # 3. Tool interaction loop
        for _ in range(self.max_tool_iterations):
            try:
                # Call model
                kwargs = {
                    "model": self.model,
                    "messages": self.messages,
                }
                if self.tool_definitions:
                    kwargs["tools"] = self.tool_definitions

                response = self.client.chat.completions.create(**kwargs)
                message = response.choices[0].message

                # Append assistant message to history
                # Note: We need to convert the message object to a dict properly for the history
                msg_dict = {
                    "role": "assistant",
                    "content": message.content,
                }
                if message.tool_calls:
                    msg_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ]
                self.messages.append(msg_dict)

                # Check if we have tool calls
                if message.tool_calls:
                    for tool_call in message.tool_calls:
                        function_name = tool_call.function.name
                        import json

                        try:
                            function_args = json.loads(tool_call.function.arguments)
                        except json.JSONDecodeError:
                            function_args = {}

                        # Execute tool
                        logger.info(
                            f"Executing tool: {function_name} with args: {function_args}"
                        )
                        result = self.tool_api.call(
                            function_name, function_args, call_id=tool_call.id
                        )

                        # Add tool result to history
                        self.messages.append(format_tool_output(result))
                else:
                    # No tool calls, this is the final answer
                    # We expect the content to be the action
                    return {"action": message.content or ""}

            except Exception as e:
                logger.error(f"Error during agent execution: {e}")
                return {"action": "", "error": str(e)}

        # If we reached max iterations
        return {"action": "", "error": "Max tool iterations reached"}
