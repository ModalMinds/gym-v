import base64
import io
import multiprocessing
import queue
import sys
import traceback
from typing import Any

import numpy as np
from PIL import Image

# 尝试导入 matplotlib，如果不存在则不可用
try:
    import matplotlib

    matplotlib.use("Agg")  # 强制非交互模式
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class ToolWorker:
    """后台工作进程，维护持久化的 Python 环境"""

    def __init__(
        self, input_queue: multiprocessing.Queue, output_queue: multiprocessing.Queue
    ):
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.globals: dict[str, Any] = {}
        self.locals: dict[str, Any] = {}

    def _init_environ(self):
        """初始化执行环境，注入常用库和辅助函数"""
        self.globals = {}
        self.locals = {}

        # 注入常用库
        self.globals["sys"] = sys
        self.globals["io"] = io
        self.globals["base64"] = base64
        self.globals["Image"] = Image
        self.globals["np"] = np
        self.globals["numpy"] = np

        if HAS_MATPLOTLIB:
            self.globals["plt"] = plt
            self.globals["matplotlib"] = matplotlib

        # 定义 show_image 辅助函数
        def show_image(img):
            if not isinstance(img, Image.Image):
                try:
                    # 尝试转换 numpy array 等
                    img = Image.fromarray(img)
                except Exception:
                    print(
                        f"[System] Warning: Could not convert object of type {type(img)} to Image"
                    )
                    return

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            # 使用特殊标记包裹 base64
            print(f"__IMAGE_B64_START__{b64}__IMAGE_B64_END__")

        self.globals["show_image"] = show_image
        self.globals[
            "_captured_figures"
        ] = []  # 用于 plt.show() 的捕获（虽然这里主要用 show_image，但保留扩展性）

    def run(self):
        self._init_environ()

        while True:
            try:
                task = self.input_queue.get()

                if task is None:  # 终止信号
                    break

                cmd, data = task

                if cmd == "reset":
                    self._init_environ()
                    self.output_queue.put(("success", "Reset done"))

                elif cmd == "inject":
                    # 注入变量
                    var_name, var_value = data
                    self.globals[var_name] = var_value
                    # print(f"[System] Injected variable: {var_name}")

                elif cmd == "execute":
                    code = data

                    # 捕获标准输出
                    old_stdout = sys.stdout
                    old_stderr = sys.stderr
                    redirected_output = io.StringIO()
                    sys.stdout = redirected_output
                    sys.stderr = redirected_output

                    try:
                        # 预处理代码：替换 plt.show()
                        if HAS_MATPLOTLIB and "plt.show()" in code:
                            code = code.replace(
                                "plt.show()",
                                """
# Capture current figure (Monkey Patched)
buf = io.BytesIO()
plt.savefig(buf, format='png')
b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
print(f'__IMAGE_B64_START__{b64}__IMAGE_B64_END__')
plt.close()
""",
                            )

                        # 执行代码
                        exec(code, self.globals, self.locals)

                        output = redirected_output.getvalue()
                        self.output_queue.put(("success", output))

                    except Exception:
                        # 发生异常，捕获堆栈
                        error_trace = traceback.format_exc()
                        # 同时返回已有的输出和错误
                        output = redirected_output.getvalue()
                        self.output_queue.put(("error", f"{output}\n{error_trace}"))

                    finally:
                        sys.stdout = old_stdout
                        sys.stderr = old_stderr

            except Exception as e:
                # 进程级致命错误
                self.output_queue.put(("fatal", str(e)))


class PersistentPythonTool:
    """
    一个持久化的 Python 代码执行器。

    特性：
    1. 变量状态跨调用保留（Stateful）。
    2. 支持图片变量注入 (inject_image)。
    3. 支持图片输出 (通过 show_image 或 plt.show)。
    4. 进程隔离，超时保护。
    """

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self.process: multiprocessing.Process | None = None
        self.input_queue: multiprocessing.Queue | None = None
        self.output_queue: multiprocessing.Queue | None = None
        self._start_worker()

    def _start_worker(self):
        """启动或重启后台进程"""
        if self.process and self.process.is_alive():
            self.terminate()

        self.input_queue = multiprocessing.Queue()
        self.output_queue = multiprocessing.Queue()

        self.process = multiprocessing.Process(
            target=self._worker_entry,
            args=(self.input_queue, self.output_queue),
            daemon=True,
        )
        self.process.start()

    @staticmethod
    def _worker_entry(inp, out):
        worker = ToolWorker(inp, out)
        worker.run()

    def reset(self):
        """重置环境状态（清空变量）"""
        if not self.is_alive():
            self._start_worker()
            return

        try:
            self.input_queue.put(("reset", None))
            status, _ = self.output_queue.get(timeout=5)
            if status != "success":
                self._start_worker()
        except (queue.Empty, BrokenPipeError):
            self._start_worker()

    def inject_variable(self, name: str, value: Any):
        """向环境中注入变量"""
        if not self.is_alive():
            self._start_worker()
        self.input_queue.put(("inject", (name, value)))
        # 注入操作不等待返回，假设总是成功且快速

    def execute(self, code: str) -> tuple[str, list[Image.Image]]:
        """执行代码，返回 (stdout文本, 图片列表)"""
        if not self.is_alive():
            return "Error: Worker process is dead. Restarting...", []

        self.input_queue.put(("execute", code))

        try:
            status, result = self.output_queue.get(timeout=self.timeout)

            if status == "fatal":
                self._start_worker()
                return f"System Error: Worker crashed with {result}", []

            # 无论是 success 还是 error (代码报错)，都可能包含已经打印的图片
            # 所以我们统一解析 output

            text_output = result
            if status == "error":
                text_output += "\n(Execution Failed)"

            # 解析混合了 Base64 的输出
            clean_text, images = self._parse_output(result)

            return clean_text, images

        except queue.Empty:
            # 超时，强制重启
            self._start_worker()
            return (
                f"Error: Execution timed out after {self.timeout}s. Environment has been reset.",
                [],
            )

    def _parse_output(self, raw_output: str) -> tuple[str, list[Image.Image]]:
        """从 stdout 中分离文本和 base64 图片"""
        final_parts = []
        images = []

        # 按标记分割
        parts = raw_output.split("__IMAGE_B64_START__")
        final_parts.append(parts[0])  # 第一部分肯定是文本

        for part in parts[1:]:
            if "__IMAGE_B64_END__" in part:
                b64_str, rest = part.split("__IMAGE_B64_END__", 1)

                # 尝试解码图片
                try:
                    img_data = base64.b64decode(b64_str)
                    img = Image.open(io.BytesIO(img_data))
                    # 强制加载数据到内存
                    img.load()
                    images.append(img)
                    final_parts.append(f"[Image captured: {img.size}]")
                except Exception as e:
                    final_parts.append(f"[Error decoding image: {e}]")

                final_parts.append(rest)
            else:
                # 格式不对，当做普通文本
                final_parts.append(part)

        return "".join(final_parts), images

    def is_alive(self):
        return self.process and self.process.is_alive()

    def terminate(self):
        """关闭后台进程"""
        if self.process:
            if self.process.is_alive():
                try:
                    self.input_queue.put(None)
                    self.process.join(timeout=1)
                except Exception:
                    pass
                if self.process.is_alive():
                    self.process.terminate()
            self.process = None

    def __del__(self):
        self.terminate()
