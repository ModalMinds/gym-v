from typing import Any


def call_openai_client(
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    temperature: float = 0.0,
) -> Any:
    """
    Helper function to call OpenAI-compatible client.
    Handles tool_choice logic and common parameters.

    Args:
        client: The OpenAI client instance.
        model: The model name.
        messages: List of message dictionaries.
        tools: Optional list of tool schemas.
        tool_choice: Optional tool choice strategy (e.g., "auto", "none", or specific tool).
                     If None and tools are provided, defaults to "auto".
        temperature: Sampling temperature.

    Returns:
        The response message object from the API.
    """

    # Determine tool_choice if not explicitly provided
    if tool_choice is None:
        tool_choice = "auto" if tools else "none"

    # Prepare arguments
    kwargs = {"model": model, "messages": messages, "temperature": temperature}

    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message
