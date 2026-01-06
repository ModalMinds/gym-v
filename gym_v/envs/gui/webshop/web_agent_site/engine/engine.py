from __future__ import annotations

from ast import literal_eval
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
import json
import os
import random
import re
from typing import Any

from flask import render_template_string

from gym_v.envs.gui.webshop.web_agent_site.engine.goal import get_goals, get_reward

try:
    from importlib import resources
except Exception as e:  # pragma: no cover
    raise RuntimeError("importlib.resources is required") from e


END_BUTTON = "Buy Now"
NEXT_PAGE = "Next >"
PREV_PAGE = "< Prev"
BACK_TO_SEARCH = "Back to Search"

ACTION_TO_TEMPLATE = {
    "Description": "description_page.html",
    "Features": "features_page.html",
    "Reviews": "review_page.html",
    "Attributes": "attributes_page.html",
}


def _templates_dir():
    return resources.files("gym_v.envs.gui.webshop.web_agent_site") / "templates"


def read_html_template(path: str) -> str:
    template_path = _templates_dir() / path
    return template_path.read_text(encoding="utf-8")


def parse_action(action: str) -> tuple[str, str | None]:
    pattern = re.compile(r"(.+)\[(.+)\]")
    m = re.match(pattern, action)
    if m is None:
        return action, None
    action_name, action_arg = m.groups()
    return action_name, action_arg


def convert_web_app_string_to_var(name: str, string: str):
    if name == "keywords":
        keywords = string
        if keywords.startswith("["):
            keywords = literal_eval(keywords)
        else:
            keywords = [keywords]
        return keywords
    if name == "page":
        return int(string)
    raise ValueError("Name of variable not recognized.")


def map_action_to_html(action: str, **kwargs) -> str:
    action_name, action_arg = parse_action(action)
    if action_name == "start":
        html = render_template_string(
            read_html_template("search_page.html"),
            session_id=kwargs["session_id"],
            instruction_text=kwargs["instruction_text"],
        )
    elif action_name == "search":
        html = render_template_string(
            read_html_template("results_page.html"),
            session_id=kwargs["session_id"],
            products=kwargs["products"],
            keywords=kwargs["keywords"],
            page=kwargs["page"],
            total=kwargs["total"],
            instruction_text=kwargs["instruction_text"],
        )
    elif action_name == "click" and action_arg == END_BUTTON:
        html = render_template_string(
            read_html_template("done_page.html"),
            session_id=kwargs["session_id"],
            reward=kwargs["reward"],
            asin=kwargs["asin"],
            options=kwargs["options"],
            reward_info=kwargs.get("reward_info"),
            goal_attrs=kwargs.get("goal_attrs"),
            purchased_attrs=kwargs.get("purchased_attrs"),
            goal=kwargs.get("goal"),
            mturk_code=kwargs.get("mturk_code"),
            query=kwargs.get("query"),
            category=kwargs.get("category"),
            product_category=kwargs.get("product_category"),
        )
    elif action_name == "click" and action_arg in ACTION_TO_TEMPLATE:
        html = render_template_string(
            read_html_template(ACTION_TO_TEMPLATE[action_arg]),
            session_id=kwargs["session_id"],
            product_info=kwargs["product_info"],
            keywords=kwargs["keywords"],
            page=kwargs["page"],
            asin=kwargs["asin"],
            options=kwargs["options"],
            instruction_text=kwargs.get("instruction_text"),
        )
    elif action_name == "click":
        html = render_template_string(
            read_html_template("item_page.html"),
            session_id=kwargs["session_id"],
            product_info=kwargs["product_info"],
            keywords=kwargs["keywords"],
            page=kwargs["page"],
            asin=kwargs["asin"],
            options=kwargs["options"],
            instruction_text=kwargs.get("instruction_text"),
            show_attrs=kwargs.get("show_attrs", False),
        )
    else:
        raise ValueError("Action name not recognized.")
    return html


def _clean_price_string(pricing: str | None) -> tuple[list[float], str]:
    if not pricing:
        return [100.0], "$100.0"
    parts = pricing.split("$")[1:]
    parsed = [float(Decimal(re.sub(r"[^\d.]", "", p))) for p in parts if p.strip()]
    if not parsed:
        return [100.0], "$100.0"
    if len(parsed) == 1:
        return parsed[:1], f"${parsed[0]}"
    return parsed[:2], f"${parsed[0]} to ${parsed[1]}"


def generate_product_prices(all_products: list[dict[str, Any]]):
    product_prices = {}
    for product in all_products:
        asin = product["asin"]
        pricing = product.get("pricing", [])
        if not pricing:
            price = 100.0
        elif len(pricing) == 1:
            price = pricing[0]
        else:
            price = random.uniform(*pricing[:2])
        product_prices[asin] = price
    return product_prices


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


@dataclass
class _Hit:
    docid: str


@dataclass
class _Doc:
    _raw: str

    def raw(self) -> str:
        return self._raw


class _BM25Searcher:
    def __init__(self, *, asins: list[str], corpus_tokens: list[list[str]]):
        from rank_bm25 import BM25Okapi

        self._asins = asins
        self._bm25 = BM25Okapi(corpus_tokens)
        self._raw_by_asin = {a: json.dumps({"id": a}) for a in asins}

    def search(self, query: str, k: int = 50) -> list[_Hit]:
        toks = _tokenize(query)
        scores = self._bm25.get_scores(toks)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [_Hit(self._asins[i]) for i in top_idx]

    def doc(self, docid: str) -> _Doc:
        return _Doc(self._raw_by_asin[docid])


def init_search_engine(*, all_products: list[dict[str, Any]]):
    """Initialize a lightweight BM25 searcher.

    Upstream WebShop uses Pyserini+Lucene indices. In gym-v we default to BM25
    to avoid large prebuilt index assets and Java requirements.
    """
    asins = []
    corpus_tokens: list[list[str]] = []
    for p in all_products:
        asin = p["asin"]
        text = " ".join(
            [
                str(p.get("Title", "")),
                str(p.get("Description", "")),
                " ".join(p.get("BulletPoints", []) or []),
                str(p.get("Price", "")),
            ]
        )
        asins.append(asin)
        corpus_tokens.append(_tokenize(text))
    return _BM25Searcher(asins=asins, corpus_tokens=corpus_tokens)


def get_top_n_product_from_keywords(
    keywords: list[str],
    search_engine,
    all_products: list[dict[str, Any]],
    product_item_dict: dict[str, dict[str, Any]],
    attribute_to_asins: dict[str, set[str]] | None = None,
    k: int = 50,
):
    if not keywords:
        return []
    if keywords[0] == "<r>":
        return random.sample(all_products, k=min(k, len(all_products)))
    if keywords[0] == "<a>":
        attribute = " ".join(keywords[1:]).strip()
        if not attribute_to_asins:
            return []
        asins = attribute_to_asins.get(attribute, set())
        return [p for p in all_products if p["asin"] in asins][:k]
    if keywords[0] == "<c>":
        category = keywords[1].strip()
        return [p for p in all_products if p.get("category") == category][:k]
    if keywords[0] == "<q>":
        query = " ".join(keywords[1:]).strip()
        return [p for p in all_products if p.get("query") == query][:k]

    query_str = " ".join(keywords)
    hits = search_engine.search(query_str, k=k)
    docs = [search_engine.doc(hit.docid) for hit in hits]
    top_asins = [json.loads(doc.raw())["id"] for doc in docs]
    return [product_item_dict[asin] for asin in top_asins if asin in product_item_dict]


def get_product_per_page(
    top_n_products: list[dict[str, Any]], page: int, window: int = 10
):
    return top_n_products[(page - 1) * window : page * window]


def load_products(
    *,
    items_path: str,
    attrs_path: str,
    human_attrs_path: str | None = None,
    num_products: int | None = None,
    human_goals: bool = False,
):
    with open(items_path, encoding="utf-8") as f:
        products = json.load(f)

    if num_products is not None:
        if isinstance(products, dict):
            # If products is a dict (like in our test case), convert values to list first
            products_list = list(products.values())
            products = products_list[:num_products]
        elif isinstance(products, list):
            products = products[:num_products]

    with open(attrs_path, encoding="utf-8") as f:
        attributes = json.load(f)

    human_attributes = None
    if (
        human_goals
        and human_attrs_path is not None
        and os.path.exists(human_attrs_path)
    ):
        with open(human_attrs_path, encoding="utf-8") as f:
            human_attributes = json.load(f)

    asins = set()
    all_products: list[dict[str, Any]] = []
    attribute_to_asins: dict[str, set[str]] = defaultdict(set)

    for p in products:
        asin = p.get("asin")
        if not asin or asin == "nan" or len(asin) > 10:
            continue
        if asin in asins:
            continue
        asins.add(asin)

        # Normalize / rename keys for templates + reward logic.
        item = dict(p)
        item["Title"] = p.get("name", "")
        item["Description"] = p.get("full_description", "")
        item["Reviews"] = []  # reviews not shipped in minimal setup
        item["Rating"] = p.get("average_rating", "N.A.")
        if isinstance(p.get("small_description"), list):
            item["BulletPoints"] = p.get("small_description")
        else:
            item["BulletPoints"] = [p.get("small_description", "")]

        pricing_list, price_tag = _clean_price_string(p.get("pricing"))
        item["pricing"] = pricing_list
        item["Price"] = price_tag

        options = {}
        option_to_image = {}
        customization_options = p.get("customization_options") or {}
        for option_name, option_contents in customization_options.items():
            if option_contents is None:
                continue
            option_name = option_name.lower()
            values = []
            for option_content in option_contents:
                option_value = (
                    str(option_content.get("value", ""))
                    .strip()
                    .replace("/", " | ")
                    .lower()
                )
                if not option_value:
                    continue
                values.append(option_value)
                option_to_image[option_value] = option_content.get("image")
            if values:
                options[option_name] = values
        item["options"] = options
        item["option_to_image"] = option_to_image

        # Attributes/instruction from attrs file.
        if asin in attributes and "attributes" in attributes[asin]:
            item["Attributes"] = attributes[asin]["attributes"]
        else:
            item["Attributes"] = ["DUMMY_ATTR"]

        if human_goals and human_attributes is not None and asin in human_attributes:
            item["instructions"] = human_attributes[asin]
        else:
            item["instruction_text"] = attributes.get(asin, {}).get("instruction")
            item["instruction_attributes"] = attributes.get(asin, {}).get(
                "instruction_attributes", []
            )

        images = p.get("images") or []
        item["MainImage"] = images[0] if images else ""

        item["category"] = p.get("category")
        item["query"] = (p.get("query") or "").lower().strip()
        item["product_category"] = p.get("product_category")

        all_products.append(item)

    product_item_dict = {p["asin"]: p for p in all_products}
    product_prices = generate_product_prices(all_products)

    for p in all_products:
        for a in p.get("Attributes", []) or []:
            attribute_to_asins[a].add(p["asin"])

    return all_products, product_item_dict, product_prices, attribute_to_asins


def build_goals(
    *, all_products: list[dict[str, Any]], product_prices: dict, human_goals: bool
):
    goals = get_goals(all_products, product_prices, human_goals)
    # Maintain upstream expectation: each goal has `weight`.
    for g in goals:
        g.setdefault("weight", 1)
    return goals


def compute_reward(
    *,
    purchased_product: dict[str, Any],
    goal: dict[str, Any],
    price: float,
    options: dict,
):
    return get_reward(
        purchased_product, goal, price=price, options=options, verbose=True
    )
