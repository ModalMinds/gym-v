"""IsoBench math breakpoint environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchMathBreakpointEnv(IsoBenchBaseEnv):
    """Math breakpoint task from IsoBench."""

    TASK_NAME = "math_breakpoint"
