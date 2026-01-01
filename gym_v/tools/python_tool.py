import base64
import io
import subprocess
import sys

from PIL import Image


class PythonTool:
    """A stateless Python code executor that supports image output via base64."""

    def __init__(self, timeout: int = 30):
        self.timeout = timeout

    def execute(self, code: str) -> tuple[str, list[Image.Image]]:
        """
        Execute Python code and return stdout/stderr text and any generated images.

        The execution model is stateless: each call runs in a fresh subprocess.
        Images are captured by injecting a helper `show_image` function that
        prints base64-encoded images to stdout wrapped in special markers.
        """
        preamble = """
import sys
import io
import base64
from PIL import Image

def show_image(img):
    # Display an image (send back to the environment).
    if not isinstance(img, Image.Image):
        try:
            # Try to convert numpy arrays or other compatible formats
            img = Image.fromarray(img)
        except Exception:
            print(f"[System] Warning: Could not convert object of type {type(img)} to Image")
            return

    buf = io.BytesIO()
    img.save(buf, format='PNG')
    b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    print(f'__IMAGE_B64_START__{b64}__IMAGE_B64_END__')
"""
        full_code = preamble + "\n" + code

        try:
            # Run the code in a subprocess
            result = subprocess.run(
                [sys.executable, "-c", full_code],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            stdout = result.stdout
            stderr = result.stderr

        except subprocess.TimeoutExpired:
            return f"Error: Execution timed out after {self.timeout} seconds.", []
        except Exception as e:
            return f"Error: System error during execution: {str(e)}", []

        # Parse output for images
        final_output = []
        images = []

        parts = stdout.split("__IMAGE_B64_START__")
        final_output.append(parts[0])

        for part in parts[1:]:
            if "__IMAGE_B64_END__" in part:
                b64_str, rest = part.split("__IMAGE_B64_END__", 1)
                try:
                    img_data = base64.b64decode(b64_str)
                    img = Image.open(io.BytesIO(img_data))
                    # Force load to ensure the file handle doesn't need to stay open
                    img.load()
                    images.append(img)
                    final_output.append(f"[Image captured: {img.size}]")
                except Exception as e:
                    final_output.append(f"[Error decoding image: {e}]")
                final_output.append(rest)
            else:
                # Malformed output, just append it
                final_output.append(part)

        output_text = "".join(final_output)
        if stderr:
            output_text += f"\nSTDERR:\n{stderr}"

        return output_text, images
