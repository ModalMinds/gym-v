"""IsoBench graph connectivity environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchGraphConnectivityEnv(IsoBenchBaseEnv):
    """Graph connectivity task from IsoBench."""

    TASK_NAME = "graph_connectivity"
