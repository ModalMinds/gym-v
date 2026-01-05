"""IsoBench graph isomorphism environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchGraphIsomorphismEnv(IsoBenchBaseEnv):
    """Graph isomorphism task from IsoBench."""

    TASK_NAME = "graph_isomorphism"
