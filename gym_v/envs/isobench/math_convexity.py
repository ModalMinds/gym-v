"""IsoBench math convexity environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchMathConvexityEnv(IsoBenchBaseEnv):
    """Math convexity task from IsoBench."""

    TASK_NAME = "math_convexity"
