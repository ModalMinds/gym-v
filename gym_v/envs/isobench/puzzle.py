"""IsoBench puzzle environment."""

from gym_v.envs.isobench.base import IsoBenchBaseEnv


class IsoBenchPuzzleEnv(IsoBenchBaseEnv):
    """Puzzle task from IsoBench."""

    TASK_NAME = "puzzle"
