    def __init__(
        self,
        img_size: tuple[int, int] = (640, 480),
        min_nodes: int | None = None,
        max_nodes: int | None = None,
        num_players: int = 1,
        difficulty: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(difficulty=difficulty, **kwargs)

        # Parameter resolution
        defaults = {"min_nodes": 5, "max_nodes": 12}
        if difficulty is not None:
            from gym_v.envs.perception.parameter_controllers import get_controller_for_env
            controller = get_controller_for_env(self.__class__.__name__)
            defaults = controller.get_parameters(difficulty)

        self.img_size = img_size
        self.min_nodes = min_nodes if min_nodes is not None else defaults.get("min_nodes", 5)
        self.max_nodes = max_nodes if max_nodes is not None else defaults.get("max_nodes", 12)

        self.num_players = num_players
        self._agent_ids = {f"agent_{i}" for i in range(num_players)}

        self._seed: int | None = None
        self._current_root: TreeNode | None = None
        self._current_traversals: dict[str, list[int]] | None = None
        self._current_image: Image.Image | None = None

        self._node_colors = [
            "#FF6B6B",
            "#4ECDC4",
            "#45B7D1",
            "#96CEB4",
            "#FFEAA7",
            "#DDA0DD",
            "#98D8C8",
            "#F7DC6F",
            "#BB8FCE",
            "#85C1E9",
            "#F8B500",
            "#00CED1",
        ]
