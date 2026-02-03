    def __init__(
        self,
        n: int | None = None,
        cell_px: int = 70,
        padding: int = 24,
        num_players: int = 1,
        difficulty: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(difficulty=difficulty, **kwargs)
        self._cell_px = cell_px
        self._padding = padding
        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        # Parameter resolution: difficulty -> controller -> explicit parameter
        defaults = {"n": 5}
        if difficulty is not None:
            from gym_v.envs.rlve.parameter_controllers import get_controller_for_env
            controller = get_controller_for_env(self.__class__.__name__)
            defaults = controller.get_parameters(difficulty)

        self._n_param = n if n is not None else defaults.get("n", 5)

        if self._n_param < 3:
            raise ValueError("n should be >= 3")

        self._n: int | None = None
        self._k: int | None = None
        self._grid: list[list[int]] | None = None
        self._prompt: str | None = None
        self._oracle_answer: int | None = None
        self._last_image: Image.Image | None = None
