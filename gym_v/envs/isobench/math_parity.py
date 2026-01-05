"""IsoBench math parity environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchMathParityEnv(IsoBenchBaseEnv):
    """Math parity task from IsoBench."""

    TASK_NAME = "math_parity"
