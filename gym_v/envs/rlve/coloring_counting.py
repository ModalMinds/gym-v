    def __init__(
        self,
        max_n: int | None = None,
        edge_density: float | None = None,
        node_radius: int = 20,
        image_size: int = 800,
        padding: int = 60,
        num_players: int = 1,
        rewarding_strategy: str = "(min/max)^beta",
        rewarding_weight: float = 1.0,
        rewarding_beta: float = 10.0,
        difficulty: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(difficulty=difficulty, **kwargs)
        self._node_radius = node_radius
        self._image_size = image_size
        self._padding = padding
        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        # Reward parameters
        self._rewarding_strategy = rewarding_strategy
        self._rewarding_weight = rewarding_weight
        self._rewarding_beta = rewarding_beta

        # Parameter resolution: difficulty -> controller -> explicit parameter
        defaults = {"max_n": 8, "edge_density": 0.5}
        if difficulty is not None:
            from gym_v.envs.rlve.parameter_controllers import get_controller_for_env
            controller = get_controller_for_env(self.__class__.__name__)
            defaults = controller.get_parameters(difficulty)

        self._max_n = max_n if max_n is not None else defaults.get("max_n", 8)
        self._edge_density = edge_density if edge_density is not None else defaults.get("edge_density", 0.5)

        # Environment state
        self._N: int | None = None
        self._edges: list[tuple[int, int]] | None = None
        self._R: tuple[int, ...] | None = None
        self._graph: nx.Graph | None = None
        self._prompt: str | None = None
        self._oracle_answer: int | None = None
        self._last_image: Image.Image | None = None
