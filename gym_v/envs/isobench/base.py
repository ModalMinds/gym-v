"""IsoBench base environment."""

from __future__ import annotations

import ast
import io
import re
from typing import Any

from datasets import load_dataset
from PIL import Image

from gym_v import Env, Observation


def _normalize_text(value: str) -> str:
    text = value.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        try:
            float(value)
            return True
        except ValueError:
            return False
    return False


def _parse_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if not match:
            return None
        try:
            return float(match.group())
        except ValueError:
            return None
    return None


_CHESS_MOVE_PATTERN = re.compile(r"[a-h][1-8][a-h][1-8]")


def _parse_choice_from_text(
    response: str, choices: list[str], *, allow_default: bool
) -> str | None:
    if not response.strip() or not choices:
        return choices[0] if allow_default and choices else None

    response = response.strip()
    response_lower = response.lower()
    response_upper = response.upper()

    boxed_pattern = r"\\boxed\{([^}]*)\}"
    boxed_matches = re.findall(boxed_pattern, response, re.IGNORECASE)
    if boxed_matches:
        boxed_content = boxed_matches[-1].strip()
        boxed_match = _parse_choice_from_text(
            boxed_content, choices, allow_default=False
        )
        if boxed_match is not None:
            return boxed_match

    text_norm = _normalize_text(response)
    choice_by_norm = {}
    for choice in choices:
        norm = _normalize_text(choice)
        if norm not in choice_by_norm:
            choice_by_norm[norm] = choice

    if text_norm in choice_by_norm:
        return choice_by_norm[text_norm]

    if "yes" in choice_by_norm:
        if re.search(r"(?<!\w)true(?!\w)", response_lower):
            return choice_by_norm["yes"]
    if "no" in choice_by_norm:
        if re.search(r"(?<!\w)false(?!\w)", response_lower):
            return choice_by_norm["no"]

    move_choices = [
        choice
        for choice in choices
        if _CHESS_MOVE_PATTERN.fullmatch(choice.lower())
    ]
    if move_choices:
        move_matches = _CHESS_MOVE_PATTERN.findall(response_lower)
        for match in reversed(move_matches):
            for choice in move_choices:
                if match == choice.lower():
                    return choice

    numeric_choice_values: dict[float, str] = {}
    numeric_choice_tokens: dict[str, str] = {}
    for choice in choices:
        norm = _normalize_text(choice)
        if re.fullmatch(r"-?\d+(?:\.\d+)?", norm):
            numeric_choice_tokens[norm] = choice
            numeric_choice_values[float(norm)] = choice

    number_tokens = re.findall(r"-?\d+(?:\.\d+)?", response_lower)
    if number_tokens:
        for token in reversed(number_tokens):
            if token in numeric_choice_tokens:
                return numeric_choice_tokens[token]
        for token in reversed(number_tokens):
            try:
                value = float(token)
            except ValueError:
                continue
            for numeric_value, choice in numeric_choice_values.items():
                if abs(numeric_value - value) <= 1e-9:
                    return choice

    for choice in choices:
        choice_lower = choice.lower()
        if not choice_lower:
            continue
        pattern = rf"(?<!\w){re.escape(choice_lower)}(?!\w)"
        if re.search(pattern, response_lower):
            return choice

    letter_matches = re.findall(r"(?<!\w)([A-Z])(?!\w)", response_upper)
    if letter_matches:
        for letter in reversed(letter_matches):
            idx = ord(letter) - ord("A")
            if 0 <= idx < len(choices):
                return choices[idx]

    index_tokens = re.findall(r"(?<!\w)\d+(?!\w)", response)
    for token in reversed(index_tokens):
        idx = int(token)
        if 0 <= idx < len(choices):
            return choices[idx]

    return choices[0] if allow_default else None


class IsoBenchBaseEnv(Env):
    """Base class for IsoBench environments."""

    TASK_NAME: str | None = None
    DEFAULT_PROMPT_STYLE = "image"
    DATASET_NAME = "isobench/IsoBench"
    DEFAULT_SPLIT = "validation"

    MATH_TASKS = {"math_parity", "math_convexity", "math_breakpoint"}
    SCIENCE_TASKS = {"chemistry", "physics"}
    ALGO_TASKS = {"graph_connectivity", "graph_maxflow", "graph_isomorphism"}
    GAME_TASKS = {"winner_id", "puzzle"}

    def __init__(
        self,
        task_name: str | None = None,
        dataset_name: str | None = None,
        split: str | None = None,
        prompt_style: str | None = None,
        use_long_prompts: bool = False,
        include_options_in_text: bool = False,
        max_samples: int | None = None,
        cache_images: bool = False,
        choice_parse_mode: str | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        resolved_task = task_name or self.TASK_NAME
        if not resolved_task:
            raise ValueError("task_name is required for IsoBench environments")

        resolved_prompt = prompt_style or self.DEFAULT_PROMPT_STYLE
        if resolved_prompt not in {"image", "text", "auto"}:
            raise ValueError("prompt_style must be one of: image, text, auto")

        self._task_name = resolved_task
        self._dataset_name = dataset_name or self.DATASET_NAME
        self._split = split or self.DEFAULT_SPLIT
        self._prompt_style = resolved_prompt
        self._use_long_prompts = use_long_prompts
        self._include_options_in_text = include_options_in_text
        self._max_samples = max_samples
        self._cache_images = cache_images
        self._choice_parse_mode = choice_parse_mode or "strict"
        if self._choice_parse_mode not in {"strict", "loose"}:
            raise ValueError("choice_parse_mode must be 'strict' or 'loose'")

        self._dataset = self._load_dataset()
        self._dataset_choices: list[str] | None = None
        self._extract_choices_from_dataset()
        self._num_samples = len(self._dataset)
        if self._max_samples is not None:
            self._num_samples = max(0, min(self._num_samples, self._max_samples))

        self._seed: int | None = None
        self._entry: dict[str, Any] | None = None
        self._entry_idx: int | None = None
        self._metadata: dict[str, Any] | None = None
        self._question: str = ""
        self._choices: list[str] | None = None
        self._options: list[str] | None = None
        self._choice_map: dict[str, str] = {}
        self._answer_format: str = "text"
        self._oracle_answer: str = ""

        self._image_cache: dict[int, Image.Image] = {}

    def _load_dataset(self):
        try:
            return load_dataset(self._dataset_name, self._task_name, split=self._split)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load IsoBench dataset {self._dataset_name}/{self._task_name} ({self._split})"
            ) from exc

    @property
    def description(self) -> str:
        return self._question.strip()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self._seed = seed

        if self._num_samples == 0:
            raise RuntimeError("IsoBench dataset is empty")

        idx = int(self.np_random.integers(0, self._num_samples))

        entry = self._dataset[idx]
        self._entry = entry
        self._entry_idx = idx
        self._metadata = entry.get("metadata", {})

        self._question = self._build_prompt(entry)
        self._choices = self._get_choices(entry)
        ground_truth = self._process_ground_truth(entry, self._choices)
        self._build_options_and_answer(self._choices, ground_truth)

        obs_text = self._question
        if self._include_options_in_text and self._options:
            obs_text += "\n\nOptions:\n" + "\n".join(self._options)

        metadata = dict(self._metadata or {})
        metadata.update(
            {
                "task_name": self._task_name,
                "sample_index": idx,
                "answer_format": self._answer_format,
                "choices": self._choices,
            }
        )

        obs = Observation(
            image=self._load_image(entry, idx),
            text=obs_text,
            metadata=metadata,
        )
        info = {
            "isobench_seed": self._seed,
            "isobench_index": idx,
            "oracle_answer": self._oracle_answer,
        }
        return obs, info

    def inner_step(
        self, action: str
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self._entry is None or self._entry_idx is None:
            raise RuntimeError("Call reset() before step().")

        reward, details = self._score_action(action)
        metadata = dict(self._metadata or {})
        metadata.update(
            {
                "task_name": self._task_name,
                "sample_index": self._entry_idx,
                "answer_format": self._answer_format,
                "choices": self._choices,
            }
        )
        obs = Observation(
            image=self._load_image(self._entry, self._entry_idx),
            text=None,
            metadata=metadata,
        )
        info = {
            "isobench_seed": self._seed,
            "isobench_index": self._entry_idx,
            "oracle_answer": self._oracle_answer,
            "user_answer": action,
            **details,
        }
        return obs, reward, True, False, info

    def render(self) -> Image.Image:
        if self._entry is None or self._entry_idx is None:
            return Image.new("RGB", (256, 256), (245, 248, 250))
        return self._load_image(self._entry, self._entry_idx)

    def _load_image(self, sample: dict[str, Any], idx: int) -> Image.Image:
        if self._cache_images and idx in self._image_cache:
            return self._image_cache[idx]

        image = sample.get("image")
        if image is None:
            img = Image.new("RGB", (256, 256), (245, 248, 250))
        elif isinstance(image, Image.Image):
            img = image.convert("RGB")
        elif isinstance(image, dict):
            if image.get("bytes"):
                img = Image.open(io.BytesIO(image["bytes"])).convert("RGB")
            elif image.get("path"):
                img = Image.open(image["path"]).convert("RGB")
            else:
                img = Image.new("RGB", (256, 256), (245, 248, 250))
        elif hasattr(image, "convert"):
            img = image.convert("RGB")
        else:
            img = Image.new("RGB", (256, 256), (245, 248, 250))

        if self._cache_images:
            self._image_cache[idx] = img
        return img

    def _build_prompt(self, sample: dict[str, Any]) -> str:
        if self._prompt_style == "text":
            return self._create_text_prompt(sample)
        if self._prompt_style == "image":
            return self._create_image_prompt(sample)
        if "question" in sample:
            return sample["question"]
        return self._create_text_prompt(sample)

    def _create_text_prompt(self, sample: dict[str, Any]) -> str:
        if self._use_long_prompts:
            return self._create_long_text_prompt(sample)
        return self._create_short_text_prompt(sample)

    def _create_image_prompt(self, sample: dict[str, Any]) -> str:
        if self._use_long_prompts:
            return self._create_long_image_prompt(sample)
        return self._create_short_image_prompt(sample)

    def _create_short_text_prompt(self, sample: dict[str, Any]) -> str:
        if self._task_name in self.MATH_TASKS:
            return self._create_math_text_prompt(sample)
        if self._task_name in self.SCIENCE_TASKS:
            return self._create_science_text_prompt(sample)
        if self._task_name in self.ALGO_TASKS:
            return self._create_algo_text_prompt(sample)
        if self._task_name in self.GAME_TASKS:
            return (
                sample.get("question")
                or "Please analyze the game situation and provide your answer."
            )
        if "question" in sample:
            return sample["question"]
        if "latex" in sample:
            return (
                f"Given the function: {sample['latex']}, answer the following question."
            )
        if "code" in sample:
            return (
                f"Given the function: {sample['code']}, answer the following question."
            )
        return "Please analyze the given input and provide your answer."

    def _create_short_image_prompt(self, sample: dict[str, Any]) -> str:
        if self._task_name in self.MATH_TASKS:
            return self._create_math_image_prompt(sample)
        if self._task_name in self.SCIENCE_TASKS:
            return (
                sample.get("question")
                or "Please analyze the scientific diagram/image and answer the question."
            )
        if self._task_name in self.ALGO_TASKS:
            return self._create_algo_image_prompt(sample)
        if self._task_name in self.GAME_TASKS:
            return (
                sample.get("question")
                or "Please analyze the game board/situation shown in the image."
            )
        return sample.get("question") or "Please analyze the image and provide your answer."

    def _create_long_text_prompt(self, sample: dict[str, Any]) -> str:
        if self._task_name == "math_parity":
            if "latex" in sample:
                return f"""You are given a mathematical function f(x) = {sample['latex']}.

Your task is to determine whether this function has even symmetry, odd symmetry, or neither.

Recall the definitions:
- A function f(x) is EVEN if f(-x) = f(x) for all x in the domain. Even functions are symmetric about the y-axis.
- A function f(x) is ODD if f(-x) = -f(x) for all x in the domain. Odd functions have rotational symmetry about the origin.
- A function is NEITHER if it satisfies neither of these conditions.

Analyze the given function mathematically by substituting -x for x and comparing the result to the original function and its negative.

Please read the problem carefully and provide your answer. Think step by step about the mathematical properties involved."""
            if "code" in sample:
                return f"""You are given a mathematical function defined programmatically as: {sample['code']}.

Your task is to determine whether this function has even symmetry, odd symmetry, or neither.

Recall the definitions:
- A function f(x) is EVEN if f(-x) = f(x) for all x in the domain. Even functions are symmetric about the y-axis.
- A function f(x) is ODD if f(-x) = -f(x) for all x in the domain. Odd functions have rotational symmetry about the origin.
- A function is NEITHER if it satisfies neither of these conditions.

Analyze the given function by considering how it behaves when the input is negated.

Please read the problem carefully and provide your answer. Think step by step about the mathematical properties involved."""

        if self._task_name == "math_convexity":
            domain_info = ""
            if sample.get("domain"):
                domain_info = f" within the domain {sample['domain']}"

            if "latex" in sample:
                return f"""You are given a mathematical function f(x) = {sample['latex']}.

Your task is to determine whether this function is convex or concave{domain_info}.

Recall the definitions:
- A function is CONVEX if its second derivative f''(x) >= 0 throughout the domain, or equivalently, if the line segment between any two points on the graph lies above the graph.
- A function is CONCAVE if its second derivative f''(x) <= 0 throughout the domain, or equivalently, if the line segment between any two points on the graph lies below the graph.

Please read the problem carefully and provide your answer. Think step by step about the mathematical properties involved."""
            if "code" in sample:
                return f"""You are given a mathematical function defined as: {sample['code']}.

Your task is to determine whether this function is convex or concave{domain_info}.

Recall the definitions:
- A function is CONVEX if its second derivative f''(x) >= 0 throughout the domain, or equivalently, if the line segment between any two points on the graph lies above the graph.
- A function is CONCAVE if its second derivative f''(x) <= 0 throughout the domain, or equivalently, if the line segment between any two points on the graph lies below the graph.

Analyze the given function by considering its curvature properties{domain_info}.

Please read the problem carefully and provide your answer. Think step by step about the mathematical properties involved."""

        if self._task_name == "math_breakpoint":
            if "latex" in sample:
                return f"""You are given a piecewise linear function: {sample['latex']}.

Your task is to count the number of breakpoints (also called corner points or vertices) in this function.

A breakpoint occurs where:
1. The function changes its slope (the derivative is not continuous)
2. Two linear pieces meet at a point
3. The function has a "corner" or "vertex"

Carefully examine the piecewise definition and identify all points where the slope changes. Count each such point as one breakpoint.

Please read the problem carefully and provide your answer. Think step by step about the mathematical properties involved."""
            if "code" in sample:
                return f"""You are given a piecewise linear function defined as: {sample['code']}.

Your task is to count the number of breakpoints (also called corner points or vertices) in this function.

A breakpoint occurs where:
1. The function changes its slope (the derivative is not continuous)
2. Two linear pieces meet at a point
3. The function has a "corner" or "vertex"

Analyze the code definition and identify all points where linear pieces meet and the slope changes. Count each such point as one breakpoint.

Please read the problem carefully and provide your answer. Think step by step about the mathematical properties involved."""

        if self._task_name == "chemistry":
            base_prompt = """You are presented with a chemistry problem that requires careful analysis.

Please read the problem statement and any provided context carefully. Use your knowledge of chemical principles, molecular structure, chemical reactions, and laboratory procedures to solve the problem.

Problem: """
            if "question" in sample:
                base_prompt += sample["question"]
                if "description" in sample:
                    base_prompt += f"\n\nAdditional Context: {sample['description']}"
            base_prompt += (
                "\n\nPlease think through the problem step by step and provide your answer with clear reasoning."
            )
            return base_prompt

        if self._task_name == "physics":
            base_prompt = """You are presented with a physics problem that requires systematic analysis.

Please read the problem statement and any provided context carefully. Use your knowledge of physical principles, mathematical relationships, and scientific reasoning to solve the problem.

Problem: """
            if "question" in sample:
                base_prompt += sample["question"]
                if "description" in sample:
                    base_prompt += f"\n\nAdditional Context: {sample['description']}"
            base_prompt += (
                "\n\nPlease think through the problem step by step and provide your answer with clear reasoning."
            )
            return base_prompt

        if self._task_name == "graph_connectivity":
            adj_matrix = sample.get("adjacency_matrix", "")
            node1 = sample.get("query_node_1", "")
            node2 = sample.get("query_node_2", "")
            return f"""You are given a graph connectivity problem.

You need to determine whether two specific nodes in a graph are connected (i.e., there exists a path between them).

Graph representation: The graph is represented as an adjacency matrix:
{adj_matrix}

In this matrix:
- Entry (i,j) = 1 means there is an edge from node i to node j
- Entry (i,j) = 0 means there is no direct edge from node i to node j
- The graph may be directed or undirected
- Node indexing starts from 0

Query: Determine if node {node1} and node {node2} are connected.

Two nodes are connected if there exists a path (sequence of edges) that connects them, either directly or through intermediate nodes.

Analyze the problem systematically and provide your answer with clear reasoning."""

        if self._task_name == "graph_maxflow":
            adj_matrix = sample.get("adjacency_matrix", "")
            source = sample.get("source_node", "")
            sink = sample.get("sink_node", "")
            return f"""You are given a maximum flow problem in a flow network.

You need to find the maximum amount of flow that can be sent from a source node to a sink node.

Network representation: The flow network is represented as a capacity matrix:
{adj_matrix}

In this matrix:
- Entry (i,j) represents the maximum capacity of the edge from node i to node j
- Entry (i,j) = 0 means there is no edge from node i to node j
- Node indexing starts from 0

Source node: {source}
Sink node: {sink}

Your task is to find the maximum flow from the source to the sink.

Analyze the problem systematically and provide your answer with clear reasoning."""

        if self._task_name == "graph_isomorphism":
            adj_g = sample.get("adjacency_matrix_G", "")
            adj_h = sample.get("adjacency_matrix_H", "")
            return f"""You are given a graph isomorphism problem.

You need to determine whether two graphs are isomorphic (structurally identical).

Graph G adjacency matrix:
{adj_g}

Graph H adjacency matrix:
{adj_h}

In both matrices:
- Node indexing starts from 0

Two graphs are isomorphic if:
- They have the same number of vertices and edges
- There exists a bijection (one-to-one mapping) between their vertices that preserves adjacency relationships
- In other words, you can relabel the vertices of one graph to make it identical to the other

Analyze the problem systematically and provide your answer with clear reasoning."""

        if self._task_name == "winner_id":
            board = sample.get("pgn", "")
            return f"""You are presented with a game scenario that requires strategic analysis.

Your task is to analyze the game state and determine the winner.

Board in PGN format: {board}

Analyze the problem carefully and provide your answer with clear reasoning."""

        if self._task_name == "puzzle":
            board = sample.get("pgn", "")
            return f"""You are given a board of a chess puzzle for which a sequence of unique best moves is determinable (e.g.
sequences of moves leading to a forced checkmate).
- Definition of the Chess Puzzle: In a chess puzzle, you are required to make a series of optimal moves leading to
checkmate, starting from the given position.
- YOUR TASK is to predict THE FIRST MOVE that should be played given this board setup.
- Your answer should first specify the move (e.g., "d2d1", "e5a1", "c4f4"). Afterward,
provide your reasoning for why you chose that as your first move.

Board in PGN format: {board}

Analyze the problem carefully and provide your answer with clear reasoning."""

        if "question" in sample:
            return sample["question"]
        return "Please carefully analyze the given input and provide your answer."

    def _create_long_image_prompt(self, sample: dict[str, Any]) -> str:
        if self._task_name == "math_parity":
            return """Looking at the function plot, determine if the function is even, odd, or neither.

Recall the definitions:
- A function f(x) is EVEN if f(-x) = f(x) for all x in the domain. Even functions are symmetric about the y-axis.
- A function f(x) is ODD if f(-x) = -f(x) for all x in the domain. Odd functions have rotational symmetry about the origin.
- A function is NEITHER if it satisfies neither of these conditions.

Carefully examine the visual symmetries in the plot to make your determination."""
        if self._task_name == "math_convexity":
            return """Looking at the function plot, determine if the function is convex or concave.

Recall the definitions:
- A function is CONVEX if the line segment between any two points on the graph lies above the graph. The function curves upward.
- A function is CONCAVE if the line segment between any two points on the graph lies below the graph. The function curves downward.

Examine the curvature of the function in the plot to make your determination."""
        if self._task_name == "math_breakpoint":
            return """Looking at the piecewise linear function plot, count the number of breakpoints (corners/vertices).

A breakpoint occurs where:
1. The function changes its slope (the derivative is not continuous)
2. Two linear pieces meet at a point
3. The function has a "corner" or "vertex"

Carefully examine the plot and count each point where the function changes direction or slope."""

        if self._task_name == "chemistry":
            base_prompt = """You are shown a chemistry diagram, molecular structure, experimental setup, or chemical representation.

Your task is to carefully analyze the visual information and answer the associated question."""
            if "question" in sample:
                base_prompt += f"Question: {sample['question']}"
            base_prompt += "\n\nAnalyze the image systematically and provide your answer with clear reasoning based on what you observe."
            return base_prompt

        if self._task_name == "physics":
            base_prompt = """You are shown a physics diagram, experimental setup, graph, or physical representation.

Your task is to carefully analyze the visual information and answer the associated question."""
            if "question" in sample:
                base_prompt += f"Question: {sample['question']}"
            base_prompt += "\n\nAnalyze the image systematically and provide your answer with clear reasoning based on what you observe."
            return base_prompt

        if self._task_name == "graph_connectivity":
            node_color = sample.get("query_nodes_color", "black")
            return f"""You are shown a graph visualization.

Your task is to determine whether two specific nodes are connected by analyzing the visual representation.

Query nodes are colored {node_color}.
Note: Node indexing starts from 0.

Two nodes are connected if there exists any path (sequence of edges) between them, either directly or through intermediate vertices.

Carefully trace the graph structure to determine connectivity.

Look carefully at the visual representation and provide your answer based on systematic analysis."""

        if self._task_name == "graph_maxflow":
            source_node_color = sample.get("source_node_color", "red")
            sink_node_color = sample.get("sink_node_color", "blue")
            return f"""You are shown a flow network diagram.

Your task is to determine the maximum flow from the source (color: {source_node_color}) to the sink (color: {sink_node_color}) by analyzing the visual representation.

Note: Node indexing starts from 0.

Find all possible paths from source to sink and determine the maximum total flow that can be achieved. Remember that the flow through any edge cannot exceed its capacity.

Analyze the network systematically to find the maximum flow value.

Look carefully at the visual representation and provide your answer based on systematic analysis."""

        if self._task_name == "graph_isomorphism":
            return """You are shown two graph visualizations.

Your task is to determine whether these two graphs are isomorphic (structurally identical) by analyzing their visual representations.

Note: Node indexing starts from 0.

Two graphs are isomorphic if:
- They have the same number of vertices and edges
- You can relabel the vertices of one graph to make it look identical to the other
- They have the same structural properties

Examine both graphs carefully and determine if they represent the same underlying structure.

Look carefully at the visual representation and provide your answer based on systematic analysis."""

        if self._task_name == "winner_id":
            base_prompt = """You are shown a game board or game situation.

Your task is to analyze the visual game state and determine the winner or optimal outcome.
"""
            if "question" in sample:
                base_prompt += f"Question: {sample['question']}"
            base_prompt += "\n\nExamine the image systematically and provide your solution with clear reasoning."
            return base_prompt

        if self._task_name == "puzzle":
            base_prompt = """You are given a board of a chess puzzle for which a sequence of unique best moves is determinable (e.g.
sequences of moves leading to a forced checkmate).
- Definition of the Chess Puzzle: In a chess puzzle, you are required to make a series of optimal moves leading to
checkmate, starting from the given position.
- YOUR TASK is to predict THE FIRST MOVE that should be played given this board setup.
- Your answer should first specify the move (e.g., "d2d1", "e5a1", "c4f4"). Afterward,
provide your reasoning for why you chose that as your first move.

Board:
"""
            if "question" in sample:
                base_prompt += f"Question: {sample['question']}"
            base_prompt += "\n\nExamine the image systematically and provide your solution with clear reasoning."
            return base_prompt

        if "question" in sample:
            return sample["question"]
        return "Please carefully analyze the image and provide your answer."

    def _create_math_text_prompt(self, sample: dict[str, Any]) -> str:
        if self._task_name == "math_parity":
            if "latex" in sample:
                return (
                    f"Determine if the function f(x) = {sample['latex']} is even, odd, or neither."
                )
            if "code" in sample:
                return (
                    f"Given the function defined as: {sample['code']}, determine if it is even, odd, or neither."
                )
        if self._task_name == "math_convexity":
            domain_info = ""
            if sample.get("domain"):
                domain_info = f" for {sample['domain']}"
            if "latex" in sample:
                return (
                    f"Determine if the function f(x) = {sample['latex']} is convex or concave{domain_info}."
                )
            if "code" in sample:
                return (
                    f"Given the function defined as: {sample['code']}, determine if it is convex or concave{domain_info}."
                )
        if self._task_name == "math_breakpoint":
            if "latex" in sample:
                return (
                    f"Count the number of breakpoints in the piecewise linear function: {sample['latex']}."
                )
            if "code" in sample:
                return (
                    f"Given the piecewise function: {sample['code']}, count the number of breakpoints."
                )
        return sample.get("question") or "Please analyze the function and answer."

    def _create_math_image_prompt(self, sample: dict[str, Any]) -> str:
        if self._task_name == "math_parity":
            return "Looking at the function plot, determine if the function is even, odd, or neither."
        if self._task_name == "math_convexity":
            return "Looking at the function plot, determine if the function is convex or concave."
        if self._task_name == "math_breakpoint":
            return (
                "Looking at the piecewise linear function plot, count the number of breakpoints (corners/vertices)."
            )
        return sample.get("question") or "Please analyze the function plot and answer."

    def _create_science_text_prompt(self, sample: dict[str, Any]) -> str:
        if "question" in sample:
            prompt = sample["question"]
            if sample.get("description"):
                prompt += f"\n\nContext: {sample['description']}"
            return prompt
        return "Please analyze the given scientific problem and provide your answer."

    def _create_algo_text_prompt(self, sample: dict[str, Any]) -> str:
        if self._task_name == "graph_connectivity":
            adj = sample.get("adjacency_matrix", "")
            node1 = sample.get("query_node_1", "")
            node2 = sample.get("query_node_2", "")
            return (
                f"Given the adjacency matrix: {adj}, determine if nodes {node1} and {node2} are connected. "
                "Note: Node indexing starts from 0."
            )
        if self._task_name == "graph_maxflow":
            adj = sample.get("adjacency_matrix", "")
            source = sample.get("source_node", "")
            sink = sample.get("sink_node", "")
            return (
                f"Given the capacity matrix: {adj}, find the maximum flow from source node {source} to sink node {sink}. "
                "Note: Node indexing starts from 0."
            )
        if self._task_name == "graph_isomorphism":
            adj_g = sample.get("adjacency_matrix_G", "")
            adj_h = sample.get("adjacency_matrix_H", "")
            return (
                f"Given two adjacency matrices G: {adj_g} and H: {adj_h}, determine if the graphs are isomorphic. "
                "Note: Node indexing starts from 0."
            )
        return sample.get("question") or "Please analyze the graph and answer."

    def _create_algo_image_prompt(self, sample: dict[str, Any]) -> str:
        if self._task_name == "graph_connectivity":
            node1 = sample.get("query_node_1", "")
            node2 = sample.get("query_node_2", "")
            return (
                f"Looking at the graph, determine if nodes {node1} and {node2} are connected. "
                "Note: Node indexing starts from 0."
            )
        if self._task_name == "graph_maxflow":
            return (
                "Looking at the flow network, determine the maximum flow from source to sink. "
                "Note: Node indexing starts from 0."
            )
        if self._task_name == "graph_isomorphism":
            return (
                "Looking at the two graphs, determine if they are isomorphic. "
                "Note: Node indexing starts from 0."
            )
        return sample.get("question") or "Please analyze the graph image and answer."

    def _extract_choices_from_dataset(self) -> list[str] | None:
        if not self._dataset:
            return None

        unique_labels = set()
        for sample in self._dataset:
            label = sample.get("label", sample.get("answer"))
            if label is None:
                continue
            if isinstance(label, bool):
                unique_labels.add("yes" if label else "no")
            elif isinstance(label, str):
                clean_label = label.lower().strip()
                if clean_label in ["true", "false"]:
                    unique_labels.add("yes" if clean_label == "true" else "no")
                else:
                    unique_labels.add(clean_label)
            else:
                unique_labels.add(str(label))

        if not unique_labels:
            return None

        labels_list = list(unique_labels)
        try:
            numeric_labels = []
            for label in labels_list:
                try:
                    numeric_labels.append(int(label))
                except ValueError:
                    numeric_labels.append(float(label))
            numeric_labels.sort()
            self._dataset_choices = [str(label) for label in numeric_labels]
        except (ValueError, TypeError):
            self._dataset_choices = sorted(labels_list)

        return self._dataset_choices

    def _get_choices(self, sample: dict[str, Any]) -> list[str] | None:
        if self._task_name == "puzzle":
            label = sample.get("label")
            if isinstance(label, str) and label.strip():
                return [label.strip(), "no-move"]
            if label is not None:
                return [str(label), "no-move"]
            return ["no-move"]

        if "choices" in sample:
            raw_choices = sample["choices"]
            if isinstance(raw_choices, str):
                try:
                    raw_choices = ast.literal_eval(raw_choices)
                except (ValueError, SyntaxError):
                    raw_choices = None
            if isinstance(raw_choices, list):
                return raw_choices

        if self._dataset_choices:
            return self._dataset_choices

        return None

    def _process_ground_truth(
        self, sample: dict[str, Any], choices: list[str] | None
    ) -> Any:
        gt = sample.get("label", sample.get("answer"))

        if self._task_name in self.SCIENCE_TASKS and choices and isinstance(gt, int):
            if 0 <= gt < len(choices):
                return choices[gt]
            return str(gt)

        if self._task_name == "puzzle":
            return sample.get("label", "no-move")

        if choices and gt is not None:
            if isinstance(gt, bool):
                return "yes" if gt else "no"
            if isinstance(gt, str):
                gt_lower = gt.lower().strip()
                if gt_lower in ["true", "false"]:
                    return "yes" if gt_lower == "true" else "no"
                return gt_lower

        if isinstance(gt, str):
            try:
                return int(gt)
            except ValueError:
                return gt

        return gt

    def _build_options_and_answer(
        self, choices: list[str] | None, ground_truth: Any
    ) -> None:
        self._options = None
        self._choice_map = {}
        self._oracle_answer = "" if ground_truth is None else ground_truth

        if choices:
            letters = [chr(ord("A") + i) for i in range(len(choices))]
            self._options = [
                f"{letter}. {choice}" for letter, choice in zip(letters, choices)
            ]
            self._choice_map = {
                letter: choice for letter, choice in zip(letters, choices)
            }
            if self._task_name != "puzzle":
                self._answer_format = "multiple_choice"
                return

        self._answer_format = (
            "number" if _is_number(ground_truth) else "text"
        )

    def _parse_choice_action(
        self, action: str, choices: list[str]
    ) -> str | None:
        allow_default = self._choice_parse_mode == "loose"
        return _parse_choice_from_text(action, choices, allow_default=allow_default)

    def _score_action(self, action: str) -> tuple[float, dict[str, Any]]:
        if self._oracle_answer == "":
            return 0.0, {"correct": False, "reason": "missing_oracle_answer"}

        if self._choices:
            prediction = self._parse_choice_action(action, self._choices)
        else:
            prediction = action

        pred_str = (
            str(prediction).lower().strip() if prediction is not None else ""
        )
        gt_str = (
            str(self._oracle_answer).lower().strip()
            if self._oracle_answer is not None
            else ""
        )

        if isinstance(self._oracle_answer, bool):
            gt_str = "yes" if self._oracle_answer else "no"
        if isinstance(prediction, bool):
            pred_str = "yes" if prediction else "no"

        correct = pred_str == gt_str
        return 1.0 if correct else 0.0, {
            "parsed_answer": prediction,
            "correct": correct,
        }
