"""IsoBench graph maxflow environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchGraphMaxflowEnv(IsoBenchBaseEnv):
    """Graph maxflow task from IsoBench."""

    TASK_NAME = "graph_maxflow"
