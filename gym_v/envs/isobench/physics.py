"""IsoBench physics environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchPhysicsEnv(IsoBenchBaseEnv):
    """Physics task from IsoBench."""

    TASK_NAME = "physics"
