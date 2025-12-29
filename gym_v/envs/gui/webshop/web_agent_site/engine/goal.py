from __future__ import annotations

from collections import defaultdict
import itertools
import random
import re
from typing import Any

from gym_v.envs.gui.webshop.web_agent_site.engine.normalize import normalize_color

PRICE_RANGE = [10.0 * i for i in range(1, 100)]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _fuzz_token_set_ratio(a: str, b: str) -> int:
    """Best-effort token_set_ratio in [0, 100] without hard deps."""
    try:
        from rapidfuzz import fuzz  # type: ignore

        return int(fuzz.token_set_ratio(a, b))
    except Exception:
        pass

    try:
        from thefuzz import fuzz  # type: ignore

        return int(fuzz.token_set_ratio(a, b))
    except Exception:
        pass

    # fallback: very rough similarity
    a_toks, b_toks = set(_tokenize(a)), set(_tokenize(b))
    if not a_toks and not b_toks:
        return 100
    if not a_toks or not b_toks:
        return 0
    return int(100 * (len(a_toks & b_toks) / len(a_toks | b_toks)))


def get_goals(
    all_products: list[dict[str, Any]], product_prices: dict, human_goals: bool
):
    return (
        get_human_goals(all_products, product_prices)
        if human_goals
        else get_synthetic_goals(all_products, product_prices)
    )


def get_human_goals(all_products: list[dict[str, Any]], product_prices: dict):
    goals = []
    cnt_atts = defaultdict(int)
    skipped = 0
    for item in all_products:
        asin = item.get("asin")
        if "instructions" not in item:
            continue
        for product in item["instructions"]:
            attributes = product.get("instruction_attributes", [])
            if not attributes:
                skipped += 1
                continue

            price_upper = 1_000_000
            price_text = ""
            if product_prices is not None and asin in product_prices:
                price = product_prices[asin]
                price_range = [p for p in PRICE_RANGE if p > price][:4]
                if len(price_range) >= 2:
                    _, price_upper = sorted(random.sample(price_range, 2))
                    price_text = f", and price lower than {price_upper:.2f} dollars"

            goals.append(
                {
                    "asin": asin,
                    "category": item.get("category"),
                    "query": item.get("query"),
                    "name": item.get("name"),
                    "product_category": item.get("product_category"),
                    "instruction_text": (
                        product.get("instruction", "").strip(".") + price_text
                    ),
                    "attributes": attributes,
                    "price_upper": price_upper,
                    "goal_options": product.get("instruction_options", {}),
                }
            )
            for att in attributes:
                cnt_atts[att] += 1

    for goal in goals:
        goal["weight"] = 1

    # Keep the original side-effect-ish behavior minimal: no prints here.
    _ = skipped, cnt_atts
    return goals


def get_synthetic_goals(all_products: list[dict[str, Any]], product_prices: dict):
    goals = []
    cnt_atts = defaultdict(int)
    for product in all_products:
        if product.get("instruction_text") is None:
            continue

        asin = product.get("asin")
        attributes = product.get("instruction_attributes", [])
        if not attributes:
            continue

        price_upper = 1_000_000
        price_text = ""
        if product_prices is not None and asin in product_prices:
            price = product_prices[asin]
            price_range = [p for p in PRICE_RANGE if p > price][:4]
            if len(price_range) >= 2:
                _, price_upper = sorted(random.sample(price_range, 2))
                price_text = f", and price lower than {price_upper:.2f} dollars"

        instruction_text = product.get("instruction_text", "")
        options = product.get("options", {})
        option_names = sorted(options)
        combinations = list(
            itertools.product(*(options[option_name] for option_name in option_names))
        )
        for combination in combinations:
            goal_options = {option_names[i]: o for i, o in enumerate(combination)}
            option_text = ", and ".join([f"{k}: {v}" for k, v in goal_options.items()])
            option_text = " with " + option_text if option_text else ""
            goals.append(
                {
                    "asin": asin,
                    "category": product.get("category"),
                    "query": product.get("query"),
                    "name": product.get("Title") or product.get("name"),
                    "product_category": product.get("product_category"),
                    "instruction_text": f"{instruction_text}{option_text}{price_text}",
                    "attributes": attributes,
                    "price_upper": price_upper,
                    "goal_options": goal_options,
                }
            )
            for att in attributes:
                cnt_atts[att] += 1

    for goal in goals:
        goal["weight"] = sum(
            1.0 / max(1, cnt_atts[att]) for att in goal["attributes"]
        ) / max(1, len(goal["attributes"]))
    return goals


def get_type_reward(purchased_product: dict[str, Any], goal: dict[str, Any]):
    query_match = purchased_product.get("query") == goal.get("query")

    purchased_product_category = [
        x.strip() for x in (purchased_product.get("product_category") or "").split("›")
    ]
    goal_product_category = [
        x.strip() for x in (goal.get("product_category") or "").split("›")
    ]
    category_match = (
        len(set(purchased_product_category) & set(goal_product_category)) >= 2
    )

    purchased_type = (
        purchased_product.get("name") or purchased_product.get("Title") or ""
    )
    desired_type = goal.get("name") or ""
    purchased_tokens = set(_tokenize(purchased_type))
    desired_tokens = set(_tokenize(desired_type))
    if not desired_tokens:
        title_score = 0.2
    else:
        title_score = len(purchased_tokens & desired_tokens) / len(desired_tokens)

    r_type = 1.0
    match = query_match or category_match or title_score > 0.2
    if not match:
        r_type = 0.5
    if title_score < 0.1:
        r_type = 0.1
    if title_score == 0.0:
        r_type = 0.0

    return dict(
        r_type=r_type,
        query_match=query_match,
        category_match=category_match,
        title_score=title_score,
    )


def get_attribute_reward(purchased_product: dict[str, Any], goal: dict[str, Any]):
    purchased_attrs = purchased_product.get("Attributes", []) or []
    goal_attrs = goal.get("attributes", []) or []
    if not goal_attrs:
        return 0.0, 0

    num_attr_matches = 0
    purchased_title = (purchased_product.get("Title") or "").lower()
    purchased_bullets = " ".join(
        purchased_product.get("BulletPoints", []) or []
    ).lower()
    purchased_desc = (purchased_product.get("Description") or "").lower()

    for g_attr in goal_attrs:
        matched = False
        for p_attr in purchased_attrs:
            score = _fuzz_token_set_ratio(str(p_attr), str(g_attr))
            if score > 85:
                num_attr_matches += 1
                matched = True
                break

        if not matched:
            g = str(g_attr).lower()
            if g in purchased_title or g in purchased_bullets or g in purchased_desc:
                num_attr_matches += 1

    r_attr = num_attr_matches / len(goal_attrs)
    return r_attr, num_attr_matches


def get_option_reward(purchased_options: list[str], goal_options: list[str]):
    purchased_options = [normalize_color(str(o).lower()) for o in purchased_options]
    goal_options = [normalize_color(str(o).lower()) for o in goal_options]

    if len(goal_options) == 0:
        return None, 0

    num_option_matches = 0
    for g_option in goal_options:
        for p_option in purchased_options:
            score = _fuzz_token_set_ratio(p_option, g_option)
            if score > 85:
                num_option_matches += 1
                break

    r_option = num_option_matches / len(goal_options)
    return r_option, num_option_matches


def get_reward(
    purchased_product: dict[str, Any],
    goal: dict[str, Any],
    price: float,
    options: dict,
    **kwargs,
):
    r_type_dict = get_type_reward(purchased_product, goal)

    r_price = (
        (price <= goal.get("price_upper", 0))
        if goal.get("price_upper", 0) > 0
        else None
    )

    r_att, num_attr_matches = get_attribute_reward(purchased_product, goal)

    goal_opt = goal.get("goal_options", {})
    if isinstance(goal_opt, dict):
        goal_opt_list = list(goal_opt.values())
    else:
        goal_opt_list = list(goal_opt)

    r_option, num_option_matches = get_option_reward(
        list(options.values()), goal_opt_list
    )

    denom = len(goal.get("attributes", []) or []) + len(goal_opt_list) + 1
    total_reward = (
        num_attr_matches + num_option_matches + (1 if r_price else 0)
    ) / max(1, denom)
    total_reward *= r_type_dict["r_type"]

    if kwargs.get("verbose", False):
        info = {
            "r_type": r_type_dict["r_type"],
            "r_att": r_att,
            "w_att": (len(goal.get("attributes", []) or []) / max(1, denom)),
            "query_match": r_type_dict["query_match"],
            "category_match": r_type_dict["category_match"],
            "title_score": r_type_dict["title_score"],
        }
        if r_option is not None:
            info["r_option"] = r_option
            info["w_option"] = len(goal_opt_list) / max(1, denom)
        if r_price is not None:
            info["r_price"] = r_price
            info["w_price"] = 1 / max(1, denom)
        return total_reward, info

    return total_reward
