from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import re

from PIL import Image

_STATIC_CSS_HREF_RE = re.compile(
    r"""<link[^>]*href=(?P<q>['"])(?P<href>/static/style\.css|static/style\.css)(?P=q)[^>]*>""",
    flags=re.IGNORECASE,
)


@dataclass
class HtmlRenderConfig:
    width: int = 1024
    height: int = 768
    device_scale_factor: float = 1.0
    full_page: bool = True
    wait_until: str = "domcontentloaded"  # domcontentloaded|load|networkidle
    extra_wait_ms: int = 150
    headless: bool = True


class PlaywrightHtmlRenderer:
    """Render HTML string -> PIL.Image via Playwright (Chromium).

    Notes:
    - WebShop templates render `href="/static/style.css"` (via Flask `url_for`).
      When we use `page.set_content()`, there is no server to serve that path.
      We therefore inline the CSS text by replacing that `<link>` with `<style>...</style>`.
    """

    def __init__(self, *, css_text: str, cfg: HtmlRenderConfig | None = None):
        self._cfg = cfg or HtmlRenderConfig()
        self._css_text = css_text

        self._pw = None
        self._browser = None
        self._page = None

    def _ensure_started(self):
        if self._page is not None:
            return

        try:
            from playwright.sync_api import sync_playwright
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "Playwright is required for WebShop HTML->image rendering. "
                "Install with `pip install -e .[webshop]` and then run "
                "`playwright install chromium`."
            ) from e

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self._cfg.headless)
        self._page = self._browser.new_page(
            viewport={"width": self._cfg.width, "height": self._cfg.height},
            device_scale_factor=self._cfg.device_scale_factor,
        )

    def close(self):
        if self._page is not None:
            self._page.close()
            self._page = None
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._pw is not None:
            self._pw.stop()
            self._pw = None

    def _inline_static_css(self, html: str) -> str:
        if not self._css_text:
            return html
        if "/static/style.css" not in html and "static/style.css" not in html:
            return html

        style_tag = f"<style>\n{self._css_text}\n</style>"
        return _STATIC_CSS_HREF_RE.sub(style_tag, html)

    def render(self, html: str) -> Image.Image:
        self._ensure_started()
        assert self._page is not None

        html = self._inline_static_css(html)

        self._page.set_content(html, wait_until=self._cfg.wait_until)
        if self._cfg.extra_wait_ms > 0:
            self._page.wait_for_timeout(self._cfg.extra_wait_ms)

        png_bytes: bytes = self._page.screenshot(
            full_page=self._cfg.full_page, type="png"
        )
        return Image.open(BytesIO(png_bytes)).convert("RGB")


def load_webshop_css_text() -> str:
    """Load the vendored WebShop `style.css` from package resources."""
    try:
        from importlib import resources
    except Exception as e:  # pragma: no cover
        raise RuntimeError("Python importlib.resources not available.") from e

    css_path = (
        resources.files("gym_v.envs.gui.webshop.web_agent_site")
        / "static"
        / "style.css"
    )
    return css_path.read_text(encoding="utf-8")
