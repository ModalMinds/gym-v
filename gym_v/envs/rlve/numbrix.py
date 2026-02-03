    def __init__(
        self,
        max_n_m: int | None = None,
        sparsity: float | None = None,
        cell_px: int = 56,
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
        defaults = {"max_n_m": 4, "sparsity": 0.5}
        if difficulty is not None:
            # Import locally to avoid circular imports if any
            from gym_v.envs.rlve.parameter_controllers import RLVENumbrixController
            defaults = RLVENumbrixController.get_parameters(difficulty)

        self._max_n_m = max_n_m if max_n_m is not None else defaults.get("max_n_m", 4)
        self._sparsity = sparsity if sparsity is not None else defaults.get("sparsity", 0.5)

        self._matrix: list[list[int]] | None = None
        self._prompt: str | None = None
        self._oracle_answer: str | None = None
        self._last_image: Image.Image | None = None
