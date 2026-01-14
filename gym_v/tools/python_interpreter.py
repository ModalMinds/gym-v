import contextlib
import io
import traceback
from typing import Any

from gym_v.core import Observation
from gym_v.tools.base import BaseTool


class PythonInterpreterTool(BaseTool):
    """
    A tool that executes Python code locally.
    """

    def __init__(self):
        super().__init__(
            name="python_interpreter",
            description="Executes Python code and returns the stdout/stderr output. Use this for math, data processing, or intermediate logic steps.",
        )

    def execute(self, code: str, **kwargs) -> Observation:
        """
        Execute python code.
        Accepts **kwargs to allow generic tool calling (e.g. ignoring 'images').
        """
        output_buffer = io.StringIO()
        try:
            with (
                contextlib.redirect_stdout(output_buffer),
                contextlib.redirect_stderr(output_buffer),
            ):
                local_env = {}
                exec(code, {}, local_env)
            output = output_buffer.getvalue()
            result_text = (
                output if output.strip() else "Code executed successfully (no output)."
            )
            return Observation(
                image=None, text=result_text, metadata={"source": self.name}
            )

        except Exception:
            traceback.print_exc(file=output_buffer)
            error_msg = f"Error executing code:\n{output_buffer.getvalue()}"
            return Observation(
                image=None,
                text=error_msg,
                metadata={"source": self.name, "error": True},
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
                        "code": {
                            "type": "string",
                            "description": "The Python code to execute.",
                        }
                    },
                    "required": ["code"],
                },
            },
        }
