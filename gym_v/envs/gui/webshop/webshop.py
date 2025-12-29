from __future__ import annotations

from textwrap import dedent
from typing import Any

from PIL import Image

from gym_v import Env, Observation, get_logger
from gym_v.envs.gui.webshop.html_renderer import (
    HtmlRenderConfig,
    PlaywrightHtmlRenderer,
    load_webshop_css_text,
)
from gym_v.envs.gui.webshop.web_agent_site.sim import WebShopSim
from gym_v.envs.gui.webshop.web_agent_site.utils import resolve_webshop_paths

logger = get_logger()


class WebShopEnv(Env):
    """WebShop environment with image observations rendered from HTML via Playwright.

    This environment runs a lightweight simulator that generates WebShop HTML pages.
    We then render those HTML strings into screenshots (PIL images) and return them
    as `gym_v.Observation.image`.

    Actions follow upstream WebShop format:
    - search[keywords]
    - click[value]
    """

    def __init__(
        self,
        *,
        items_file: str | None = None,
        attrs_file: str | None = None,
        human_attrs_file: str | None = None,
        human_goals: bool = False,
        limit_goals: int = -1,
        num_products: int | None = None,
        show_attrs: bool = False,
        session_prefix: str | None = None,
        # Rendering
        viewport_width: int = 1024,
        viewport_height: int = 768,
        device_scale_factor: float = 1.0,
        full_page: bool = True,
        wait_until: str = "domcontentloaded",
        extra_wait_ms: int = 150,
        headless: bool = True,
        # Observation text
        text_mode: str = "instruction",  # instruction|page_text|none
        **kwargs,
    ):
        super().__init__(**kwargs)

        paths = resolve_webshop_paths(
            items_file=items_file,
            attrs_file=attrs_file,
            human_attrs_file=human_attrs_file,
        )

        self._text_mode = text_mode

        self._sim = WebShopSim(
            items_path=str(paths.items_file),
            attrs_path=str(paths.attrs_file),
            human_attrs_path=str(paths.human_attrs_file)
            if paths.human_attrs_file
            else None,
            human_goals=human_goals,
            limit_goals=limit_goals,
            num_products=num_products,
            show_attrs=show_attrs,
            session_prefix=session_prefix,
        )

        css_text = load_webshop_css_text()
        self._renderer = PlaywrightHtmlRenderer(
            css_text=css_text,
            cfg=HtmlRenderConfig(
                width=viewport_width,
                height=viewport_height,
                device_scale_factor=device_scale_factor,
                full_page=full_page,
                wait_until=wait_until,
                extra_wait_ms=extra_wait_ms,
                headless=headless,
            ),
        )

        self._last_html: str = ""

    @property
    def description(self) -> str:
        return dedent(
            """
            You are shopping in a simulated e-commerce website (WebShop).
            Interact with the site by issuing actions in one of the following formats:

            - search[keywords]
            - click[value]

            `click[value]` must match one of the currently visible clickables (buttons/links/options).
            """
        ).strip()

    def _make_obs(self) -> Observation:
        image = (
            self._renderer.render(self._last_html)
            if self._last_html
            else Image.new("RGB", (1, 1), "white")
        )
        info = self._sim.get_available_actions()
        metadata: dict[str, Any] = {
            "url": self._sim.browser.current_url,
            "available_actions": info,
        }

        text: str | None
        if self._text_mode == "none":
            text = None
        elif self._text_mode == "page_text":
            text = self._sim.convert_html_to_text(self._last_html, simple=True)
        else:  # instruction
            text = self._sim.instruction_text

        return Observation(image=image, text=text, metadata=metadata)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        # Allow selecting a deterministic goal via `session_int` (mirrors upstream).
        session = options.get("session")
        instruction_text = options.get("instruction_text")

        self._last_html = self._sim.reset(
            session=session, instruction_text=instruction_text
        )
        obs = self._make_obs()
        return obs, {}

    def inner_step(
        self, action: str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        html, reward, done, step_info = self._sim.step(action)
        self._last_html = html

        obs = self._make_obs()
        terminated = done
        truncated = False

        info: dict[str, Any] = dict(step_info)
        return obs, float(reward), terminated, truncated, info

    def render(self) -> Image.Image:
        return (
            self._renderer.render(self._last_html)
            if self._last_html
            else Image.new("RGB", (1, 1), "white")
        )

    def close(self):
        try:
            self._renderer.close()
        except Exception:
            logger.exception("Failed to close Playwright renderer.")
