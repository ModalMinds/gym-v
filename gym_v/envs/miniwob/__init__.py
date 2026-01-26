"""MiniWoB environments from BrowserGym."""

from gym_v.envs.miniwob.base import MiniWoBBase
from gym_v.envs.miniwob.choose_list import MiniWoBChooseListEnv
from gym_v.envs.miniwob.click_button import MiniWoBClickButtonEnv
from gym_v.envs.miniwob.click_test import MiniWoBClickTestEnv
from gym_v.envs.miniwob.login_user import MiniWoBLoginUserEnv

__all__ = [
    "MiniWoBBase",
    "MiniWoBClickTestEnv",
    "MiniWoBLoginUserEnv",
    "MiniWoBClickButtonEnv",
    "MiniWoBChooseListEnv",
]
