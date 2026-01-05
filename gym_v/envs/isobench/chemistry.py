"""IsoBench chemistry environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchChemistryEnv(IsoBenchBaseEnv):
    """Chemistry task from IsoBench."""

    TASK_NAME = "chemistry"
