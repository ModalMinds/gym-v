from __future__ import annotations

from collections import defaultdict
import random
import time
from typing import Any

from bs4 import BeautifulSoup
from bs4.element import Comment
from flask import Flask

from gym_v.envs.gui.webshop.web_agent_site.engine.engine import (
    ACTION_TO_TEMPLATE,
    BACK_TO_SEARCH,
    END_BUTTON,
    NEXT_PAGE,
    PREV_PAGE,
    build_goals,
    compute_reward,
    get_product_per_page,
    get_top_n_product_from_keywords,
    init_search_engine,
    load_products,
    map_action_to_html,
    parse_action,
)
from gym_v.envs.gui.webshop.web_agent_site.utils import (
    generate_mturk_code,
    random_session_id,
)

app = Flask(__name__)


def tag_visible(element):
    ignore = {"style", "script", "head", "title", "meta", "[document]"}
    return element.parent.name not in ignore and not isinstance(element, Comment)


class SimServer:
    """Lightweight simulator of WebShop Flask app for generating HTML observations."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:3000",
        items_path: str,
        attrs_path: str,
        human_attrs_path: str | None = None,
        human_goals: bool = False,
        limit_goals: int = -1,
        num_products: int | None = None,
        show_attrs: bool = False,
        seed: int = 233,
    ):
        self.base_url = base_url
        self.show_attrs = show_attrs

        (
            self.all_products,
            self.product_item_dict,
            self.product_prices,
            self.attribute_to_asins,
        ) = load_products(
            items_path=items_path,
            attrs_path=attrs_path,
            human_attrs_path=human_attrs_path,
            num_products=num_products,
            human_goals=human_goals,
        )

        self.search_engine = init_search_engine(all_products=self.all_products)
        self.goals = build_goals(
            all_products=self.all_products,
            product_prices=self.product_prices,
            human_goals=human_goals,
        )

        random.seed(seed)
        random.shuffle(self.goals)

        if limit_goals != -1 and limit_goals < len(self.goals):
            self.goals = self.goals[:limit_goals]

        self.user_sessions: dict[str, dict[str, Any]] = {}
        self.search_time = 0.0
        self.render_time = 0.0
        self.sample_time = 0.0

    # These Flask route decorators are here purely so Jinja `url_for('...')` works.
    @app.route("/", methods=["GET", "POST"])
    def index(self, session_id, **kwargs):
        html = map_action_to_html(
            "start",
            session_id=session_id,
            instruction_text=kwargs["instruction_text"],
        )
        url = f"{self.base_url}/{session_id}"
        return html, url

    @app.route("/", methods=["GET", "POST"])
    def search_results(self, session_id, **kwargs):
        session = self.user_sessions[session_id]
        keywords = kwargs["keywords"]
        assert isinstance(keywords, list)
        page = 1 if "page" not in kwargs else kwargs["page"]
        session["page"] = page
        session["keywords"] = keywords
        session["actions"]["search"] += 1
        session["asin"] = None
        session["options"] = {}

        old_time = time.time()
        top_n_products = get_top_n_product_from_keywords(
            keywords,
            self.search_engine,
            self.all_products,
            self.product_item_dict,
            attribute_to_asins=self.attribute_to_asins,
        )
        self.search_time += time.time() - old_time

        products = get_product_per_page(top_n_products, page)
        keywords_url_string = "+".join(keywords)
        url = (
            f"{self.base_url}/search_results/{session_id}/{keywords_url_string}/{page}"
        )

        old_time = time.time()
        html = map_action_to_html(
            "search",
            session_id=session_id,
            products=products,
            keywords=session["keywords"],
            page=page,
            total=len(top_n_products),
            instruction_text=session["goal"]["instruction_text"],
        )
        self.render_time += time.time() - old_time
        return html, url

    @app.route("/", methods=["GET", "POST"])
    def item_page(self, session_id, **kwargs):
        session = self.user_sessions[session_id]
        clickable_name = kwargs["clickable_name"]
        text_to_clickable = kwargs["text_to_clickable"]
        clickable = text_to_clickable[clickable_name]

        if (
            clickable.get("class") is not None
            and clickable.get("class")[0] == "product-link"
        ):
            session["asin"] = clickable_name.upper()
            session["actions"]["asin"] += 1
            session["asins"].add(session["asin"])
        elif clickable.get("name") is not None:
            clickable_key = clickable["name"].lower()
            session["options"][clickable_key] = clickable_name
            session["actions"]["options"] += 1

        product_info = self.product_item_dict[session["asin"]]
        keywords_url_string = "+".join(session["keywords"])
        url = f"{self.base_url}/item_page/{session_id}/{session['asin']}/{keywords_url_string}/{session['page']}/{session['options']}"

        html = map_action_to_html(
            "click",
            session_id=session_id,
            product_info=product_info,
            keywords=session["keywords"],
            page=session["page"],
            asin=session["asin"],
            options=session["options"],
            instruction_text=session["goal"]["instruction_text"],
            show_attrs=self.show_attrs,
        )
        return html, url

    @app.route("/", methods=["GET", "POST"])
    def item_sub_page(self, session_id, **kwargs):
        session = self.user_sessions[session_id]
        clickable_name = kwargs["clickable_name"]
        for k in ACTION_TO_TEMPLATE:
            if clickable_name.lower() == k.lower():
                clickable_name = k
                break

        product_info = self.product_item_dict[session["asin"]]
        session["actions"][clickable_name] += 1
        keywords_url_string = "+".join(session["keywords"])
        url = f"{self.base_url}/item_sub_page/{session_id}/{session['asin']}/{keywords_url_string}/{session['page']}/{clickable_name}/{session['options']}"

        html = map_action_to_html(
            f"click[{clickable_name}]",
            session_id=session_id,
            product_info=product_info,
            keywords=session["keywords"],
            page=session["page"],
            asin=session["asin"],
            options=session["options"],
            instruction_text=session["goal"]["instruction_text"],
        )
        return html, url

    @app.route("/", methods=["GET", "POST"])
    def done(self, session_id, **kwargs):
        session = self.user_sessions[session_id]
        goal = self.user_sessions[session_id]["goal"]
        purchased_product = self.product_item_dict[session["asin"]]
        session["actions"]["purchase"] += 1
        price = self.product_prices.get(session["asin"], 100.0)

        reward, verbose_info = compute_reward(
            purchased_product=purchased_product,
            goal=goal,
            price=price,
            options=session["options"],
        )

        mturk_code = generate_mturk_code(session_id)
        self.user_sessions[session_id]["verbose_info"] = verbose_info
        self.user_sessions[session_id]["done"] = True
        self.user_sessions[session_id]["reward"] = reward

        url = (
            f"{self.base_url}/done/{session_id}/{session['asin']}/{session['options']}"
        )
        html = map_action_to_html(
            f"click[{END_BUTTON}]",
            session_id=session_id,
            reward=reward,
            asin=session["asin"],
            options=session["options"],
            reward_info=verbose_info,
            goal_attrs=goal.get("attributes"),
            purchased_attrs=purchased_product.get("Attributes"),
            goal=goal,
            mturk_code=mturk_code,
            query=purchased_product.get("query"),
            category=purchased_product.get("category"),
            product_category=purchased_product.get("product_category"),
        )
        return html, url, reward

    def receive(
        self,
        session_id: str,
        current_url: str | None,
        session_int: int | None = None,
        **kwargs,
    ):
        status: dict[str, Any] = {"reward": 0.0, "done": False, "info": {}}

        with app.app_context(), app.test_request_context():
            if session_id not in self.user_sessions:
                if not self.goals:
                    raise RuntimeError(
                        "No goals loaded. Check your WebShop dataset files (items/attrs) and parameters."
                    )
                idx = (
                    session_int
                    if isinstance(session_int, int)
                    else random.randrange(len(self.goals))
                )
                goal = self.goals[idx]
                instruction_text = goal["instruction_text"]
                self.user_sessions[session_id] = {"goal": goal, "done": False}
            else:
                instruction_text = self.user_sessions[session_id]["goal"][
                    "instruction_text"
                ]

            session = self.user_sessions[session_id]

            if not kwargs:
                kwargs["instruction_text"] = instruction_text
                html, url = self.index(session_id, **kwargs)
                self.user_sessions[session_id].update(
                    {
                        "keywords": None,
                        "page": None,
                        "asin": None,
                        "asins": set(),
                        "options": dict(),
                        "actions": defaultdict(int),
                    }
                )
            elif "keywords" in kwargs:
                html, url = self.search_results(session_id, **kwargs)
            elif "clickable_name" in kwargs:
                clickable_name = kwargs["clickable_name"].lower()
                if clickable_name == END_BUTTON.lower():
                    html, url, reward = self.done(session_id, **kwargs)
                    status["reward"] = float(reward)
                    status["done"] = True
                elif clickable_name == BACK_TO_SEARCH.lower():
                    html, url, status = self.receive(session_id, current_url)
                elif (
                    clickable_name == NEXT_PAGE.lower()
                    and self.get_page_name(current_url) == "search_results"
                ):
                    html, url, status = self.receive(
                        session_id,
                        current_url,
                        keywords=session["keywords"],
                        page=session["page"] + 1,
                    )
                elif (
                    clickable_name == PREV_PAGE.lower()
                    and self.get_page_name(current_url) == "search_results"
                ):
                    html, url, status = self.receive(
                        session_id,
                        current_url,
                        keywords=session["keywords"],
                        page=session["page"] - 1,
                    )
                elif (
                    clickable_name == PREV_PAGE.lower()
                    and self.get_page_name(current_url) == "item_sub_page"
                ):
                    html, url = self.item_page(session_id, **kwargs)
                elif (
                    clickable_name == PREV_PAGE.lower()
                    and self.get_page_name(current_url) == "item_page"
                ):
                    html, url = self.search_results(
                        session_id,
                        keywords=session["keywords"],
                        page=session["page"],
                        **kwargs,
                    )
                elif clickable_name in [k.lower() for k in ACTION_TO_TEMPLATE]:
                    html, url = self.item_sub_page(session_id, **kwargs)
                else:
                    html, url = self.item_page(session_id, **kwargs)
            else:
                raise ValueError("Unknown action payload.")

            return html, url, status

    def get_page_name(self, url: str | None):
        if url is None:
            return None
        for page_name in ["search_results", "item_page", "item_sub_page", "done"]:
            if page_name in url:
                return page_name
        return ""


class SimBrowser:
    def __init__(self, server: SimServer):
        self.server = server
        self.current_url: str | None = None
        self.page_source: str | None = None
        self.session_id: str | None = None

    def get(
        self, url: str, session_id: str | None = None, session_int: int | None = None
    ):
        self.session_id = url.split("/")[-1] if session_id is None else session_id
        self.page_source, _, _ = self.server.receive(
            self.session_id, self.current_url, session_int=session_int
        )
        self.current_url = url

    def click(self, clickable_name: str, text_to_clickable: dict):
        self.page_source, self.current_url, status = self.server.receive(
            self.session_id,
            current_url=self.current_url,
            clickable_name=clickable_name,
            text_to_clickable=text_to_clickable,
        )
        return status

    def search(self, keywords: str | list[str]):
        if isinstance(keywords, str):
            keywords = keywords.split(" ")
        self.page_source, self.current_url, status = self.server.receive(
            self.session_id,
            current_url=self.current_url,
            keywords=keywords,
        )
        return status


class WebShopSim:
    """A minimal text-mode WebShop simulator that produces HTML pages."""

    def __init__(
        self,
        *,
        items_path: str,
        attrs_path: str,
        human_attrs_path: str | None = None,
        human_goals: bool = False,
        limit_goals: int = -1,
        num_products: int | None = None,
        show_attrs: bool = False,
        session_prefix: str | None = None,
        base_url: str = "http://127.0.0.1:3000",
    ):
        self.base_url = base_url
        self._session_prefix = session_prefix
        self.server = SimServer(
            base_url=base_url,
            items_path=items_path,
            attrs_path=attrs_path,
            human_attrs_path=human_attrs_path,
            human_goals=human_goals,
            limit_goals=limit_goals,
            num_products=num_products,
            show_attrs=show_attrs,
        )
        self.browser = SimBrowser(self.server)
        self.session: str | None = None
        self.instruction_text: str | None = None
        self.text_to_clickable: dict[str, Any] | None = None

    def _parse_html(self, html: str) -> BeautifulSoup:
        return BeautifulSoup(html, "html.parser")

    def get_available_actions(self):
        html = self.browser.page_source or ""
        html_obj = self._parse_html(html)
        search_bar = html_obj.find(id="search_input")
        has_search_bar = search_bar is not None

        buttons = html_obj.find_all(class_="btn")
        product_links = html_obj.find_all(class_="product-link")
        buying_options = html_obj.select('input[type="radio"]')

        text_to_clickable = {
            f"{b.get_text()}".lower(): b for b in (buttons + product_links)
        }
        for opt in buying_options:
            opt_value = opt.get("value")
            if opt_value is not None:
                text_to_clickable[f"{opt_value}"] = opt

        self.text_to_clickable = text_to_clickable
        return {
            "has_search_bar": has_search_bar,
            "clickables": list(text_to_clickable.keys()),
        }

    def get_instruction_text(self) -> str:
        html = self.browser.page_source or ""
        html_obj = self._parse_html(html)
        node = html_obj.find(id="instruction-text")
        if node is None or node.h4 is None:
            return ""
        return node.h4.text

    def convert_html_to_text(self, html: str, *, simple: bool = True) -> str:
        texts = self._parse_html(html).findAll(text=True)
        visible_texts = filter(tag_visible, texts)
        if simple:
            return " [SEP] ".join(t.strip() for t in visible_texts if t != "\n")
        observation = ""
        for t in visible_texts:
            if t == "\n":
                continue
            if t.parent.name == "button":
                processed_t = f"[button] {t} [button_]"
            elif t.parent.name == "label":
                processed_t = f"  [button] {t} [button_]"
            elif t.parent.get("class") == ["product-link"]:
                processed_t = f"\n[button] {t} [button_]"
            else:
                processed_t = str(t)
            observation += processed_t + "\n"
        return observation

    def reset(
        self, *, session: str | int | None = None, instruction_text: str | None = None
    ):
        session_int = None
        if session is not None:
            self.session = str(session)
            if isinstance(session, int):
                session_int = session
        else:
            self.session = random_session_id()
        if self._session_prefix is not None:
            self.session = self._session_prefix + self.session

        init_url = f"{self.base_url}/{self.session}"
        self.browser.get(init_url, session_id=self.session, session_int=session_int)

        self.text_to_clickable = None
        self.instruction_text = instruction_text or self.get_instruction_text()

        return self.browser.page_source or ""

    def step(self, action: str):
        self.get_available_actions()
        assert self.text_to_clickable is not None

        action_name, action_arg = parse_action(action)
        if action_arg is not None:
            action_arg = action_arg.lower()

        if action_name == "search" and action_arg:
            status = self.browser.search(action_arg)
        elif (
            action_name == "click"
            and action_arg
            and action_arg in self.text_to_clickable
            and action_arg != "search"
        ):
            status = self.browser.click(action_arg, self.text_to_clickable)
        else:
            status = {"reward": 0.0, "done": False, "info": {"invalid_action": True}}

        html = self.browser.page_source or ""
        return (
            html,
            float(status.get("reward", 0.0)),
            bool(status.get("done", False)),
            dict(status.get("info", {})),
        )
