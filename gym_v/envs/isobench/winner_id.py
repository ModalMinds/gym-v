"""IsoBench winner identification environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchWinnerIdEnv(IsoBenchBaseEnv):
    """Winner identification task from IsoBench."""

    TASK_NAME = "winner_id"
