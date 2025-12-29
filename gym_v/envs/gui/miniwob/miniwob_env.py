from __future__ import annotations

import re
from textwrap import dedent
from typing import Any

import numpy as np
from PIL import Image

from gym_v import Env, Observation, get_logger

logger = get_logger()


_ACTION_RE = re.compile(r"^(?P<name>[a-zA-Z0-9_]+)(?:\[(?P<arg>.*)\])?$")


def _parse_action_str(action: str) -> tuple[str, str | None]:
    m = _ACTION_RE.match(action.strip())
    if not m:
        return action.strip(), None
    return m.group("name"), m.group("arg")


def _parse_csv_floats(s: str) -> list[float]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return [float(p) for p in parts]


class MiniWoBEnv(Env):
    """A gym-v wrapper around MiniWoB++ (miniwob-plusplus).

    This is **scheme A**: gym-v provides only a wrapper; MiniWoB++ is installed
    as an external dependency via `pip install -e .[miniwob]`.

    Observation mapping:
    - image: converted from `obs["screenshot"]` (np.uint8 RGB) to PIL.Image
    - text: `obs["utterance"]`
    - metadata: includes `dom_elements`, `fields`, and the raw miniwob info dict

    Action mapping (string DSL -> miniwob Action):
    - none
    - click_ref[<ref>]
    - click_xy[<x>,<y>]    (x,y in [0,1] treated as normalized; otherwise pixels)
    - type[<text>]
    - press[<key>]         (key is a string from miniwob allowed_keys)
    """

    def __init__(
        self,
        *,
        subdomain: str | None = None,
        miniwob_env_id: str | None = None,
        render_mode: str | None = None,
        action_space_config: str = "all_supported",
        wait_ms: float = 0.0,
        block_on_reset: bool = True,
        refresh_freq: int = 0,
        data_mode: str = "train",
        text_mode: str = "utterance",  # utterance|utterance+fields|none
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not miniwob_env_id and not subdomain:
            raise ValueError(
                "Provide `subdomain` (e.g. 'click-test-2') or `miniwob_env_id`."
            )

        self._text_mode = text_mode

        # Lazy import with helpful message.
        try:
            import gymnasium as gym
            import miniwob  # noqa: F401
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "MiniWoB++ is not installed. Install with `pip install -e .[miniwob]` "
                "and ensure Chrome/Chromium + chromedriver are available."
            ) from e

        env_id = miniwob_env_id or f"miniwob/{subdomain}-v1"
        self._env_id = env_id

        try:
            self._env = gym.make(
                env_id,
                render_mode=render_mode,
                action_space_config=action_space_config,
                wait_ms=wait_ms,
                block_on_reset=block_on_reset,
                refresh_freq=refresh_freq,
                data_mode=data_mode,
            )
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                f"Failed to create MiniWoB environment `{env_id}`. "
                "Common causes: chromedriver not in PATH, browser not installed, "
                "or X server issues when render_mode='human'."
            ) from e

        self._last_obs: dict[str, Any] | None = None
        self._last_nonempty_image: Image.Image | None = None

    @property
    def description(self) -> str:
        return dedent(
            f"""
            You are controlling a web browser in MiniWoB++ (`{self._env_id}`).

            Action DSL:
            - none
            - click_ref[<ref>]
            - click_xy[<x>,<y>]   (normalized if in [0,1])
            - type[<text>]
            - press[<key>]
            """
        ).strip()

    def _obs_to_gymv(
        self,
        obs: dict[str, Any],
        info: dict[str, Any] | None,
        *,
        terminated: bool = False,
    ) -> Observation:
        screenshot = obs.get("screenshot")
        image: Image.Image
        if isinstance(screenshot, np.ndarray) and screenshot.ndim == 3:
            # MiniWoB++ returns an *empty* (all-zero) screenshot when `done=True`.
            # For vision agents, it's usually more useful to keep the last real frame.
            if (
                terminated
                and not screenshot.any()
                and self._last_nonempty_image is not None
            ):
                image = self._last_nonempty_image
            else:
                image = Image.fromarray(screenshot.astype(np.uint8), mode="RGB")
                if screenshot.any():
                    self._last_nonempty_image = image
        else:
            image = self._last_nonempty_image or Image.new("RGB", (1, 1), "white")

        utterance = obs.get("utterance", "")
        fields = obs.get("fields", ())
        dom_elements = obs.get("dom_elements", ())

        if self._text_mode == "none":
            text = None
        elif self._text_mode == "utterance+fields":
            text = f"{utterance}\nfields={fields}"
        else:
            text = utterance

        metadata = {
            "dom_elements": dom_elements,
            "fields": fields,
            "miniwob_info": info or {},
        }
        return Observation(image=image, text=text, metadata=metadata)

    def _action_to_miniwob(self, action: str) -> dict[str, Any]:
        name, arg = _parse_action_str(action)

        # MiniWoB exposes ActionTypes and create_action
        ActionTypes = (
            self._env.unwrapped.ActionTypes
            if hasattr(self._env.unwrapped, "ActionTypes")
            else None
        )
        if ActionTypes is None:
            from miniwob.action import ActionTypes as _ActionTypes

            ActionTypes = _ActionTypes

        if name.lower() in {"none", "noop"}:
            return self._env.unwrapped.create_action(ActionTypes.NONE)

        if name.lower() == "click_ref":
            if arg is None:
                raise ValueError("click_ref requires an argument: click_ref[123]")
            ref = int(arg.strip())
            return self._env.unwrapped.create_action(ActionTypes.CLICK_ELEMENT, ref=ref)

        if name.lower() == "click_xy":
            if arg is None:
                raise ValueError("click_xy requires an argument: click_xy[x,y]")
            x, y = _parse_csv_floats(arg)[:2]
            # If in [0,1], treat as normalized coords and scale to pixels.
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                # action_space_config includes screen_width/height
                w = float(self._env.unwrapped.action_space_config.screen_width)
                h = float(self._env.unwrapped.action_space_config.screen_height)
                x, y = x * w, y * h
            coords = np.array([x, y], dtype=np.float32)
            return self._env.unwrapped.create_action(
                ActionTypes.CLICK_COORDS, coords=coords
            )

        if name.lower() == "type":
            if arg is None:
                raise ValueError("type requires an argument: type[hello]")
            return self._env.unwrapped.create_action(ActionTypes.TYPE_TEXT, text=arg)

        if name.lower() == "press":
            if arg is None:
                raise ValueError("press requires an argument: press[ENTER]")
            key = arg.strip()
            allowed = list(self._env.unwrapped.action_space_config.allowed_keys)
            if key not in allowed:
                raise ValueError(
                    f"Key `{key}` not in allowed_keys (len={len(allowed)})."
                )
            return self._env.unwrapped.create_action(
                ActionTypes.PRESS_KEY, key=allowed.index(key)
            )

        raise ValueError(f"Unknown action `{action}`.")

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        obs, info = self._env.reset(seed=seed, options=options)
        self._last_obs = obs
        gymv_obs = self._obs_to_gymv(obs, info, terminated=False)
        return gymv_obs, {}

    def inner_step(
        self, action: str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        miniwob_action = self._action_to_miniwob(action)
        obs, reward, terminated, truncated, info = self._env.step(miniwob_action)
        self._last_obs = obs
        gymv_obs = self._obs_to_gymv(obs, info, terminated=bool(terminated))
        return (
            gymv_obs,
            float(reward),
            bool(terminated),
            bool(truncated),
            dict(info or {}),
        )

    def render(self) -> Image.Image:
        if self._last_obs is None:
            return Image.new("RGB", (1, 1), "white")
        screenshot = self._last_obs.get("screenshot")
        if isinstance(screenshot, np.ndarray) and screenshot.ndim == 3:
            return Image.fromarray(screenshot.astype(np.uint8), mode="RGB")
        return Image.new("RGB", (1, 1), "white")

    def close(self):
        try:
            self._env.close()
        except Exception:
            logger.exception("Failed to close MiniWoB env.")
