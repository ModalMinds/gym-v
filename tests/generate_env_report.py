"""Generate HTML report for all registered gym-v environments.

Iterates over all registered environments, runs reset(seed=42),
captures images and metadata, and generates a self-contained HTML report
with base64-embedded images.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import time
import traceback
from typing import Any

import gym_v
from gym_v.core import Observation
from gym_v.envs.registration import registry

SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent
JSONL_PATH = OUTPUT_DIR / "env_report_v2.jsonl"
HTML_PATH = OUTPUT_DIR / "env_report_v2.html"

# ---------------------------------------------------------------------------
# Chinese annotation data
# ---------------------------------------------------------------------------

CATEGORY_CN: dict[str, str] = {
    "Arc": "抽象推理 — ARC 类视觉模式识别与序列推理",
    "Algorithmic": "算法与数据结构 — 矩阵运算、博弈论、BFS/DFS、模拟等计算问题",
    "Cognition": "认知理解 — 颜色感知、空间理解、图形变换、序列补全等",
    "Geometry": "几何计算 — 凸包、最小圆、面积、七巧板拼接等",
    "Graphs": "图论 — 路径、着色、匹配、生成树、连通性等",
    "Logic": "逻辑推理 — 数独变种、战舰、Hitori、逻辑电路等",
    "Perception": "视觉感知 — 图表/函数图/DAG/流网络的视觉信息提取",
    "Puzzles": "益智谜题 — 数独、迷宫、滑块、纸牌、消除等",
    "Games": "多回合博弈 — 棋类、纸牌、策略等交互式游戏",
    "Spatial": "空间导航 — 2D/3D 网格世界探索与路径规划",
    "Temporal": "时序决策 — Sega Genesis/Retro 风格经典动作游戏",
    "Offline": "离线评估 — 预录制轨迹评估",
    "Unknown": "其他 — 特殊评估环境",
}

# env name (without version suffix) -> Chinese description
ENV_CN: dict[str, str] = {
    # ---- Arc ----
    "Arc1D": "一维 ARC 抽象推理",
    # ---- Algorithmic ----
    "AdditionTable": "进制系统解密",
    "BinaryMatrix": "矩阵曼哈顿距离计算",
    "BinaryTreeLeafNumExpectation": "二叉树叶节点期望",
    "CardColoringCounting": "Burnside 着色计数",
    "CirculatingGrid": "循环网格方向优化",
    "CoinSquareGame": "硬币博弈",
    "ColoringCounting": "图着色方案计数",
    "FaceRightWay": "翻转数组最少操作",
    "GameOfLife": "生命游戏模拟",
    "GraMinimaGame": "Gra Minima 博弈",
    "GridBFS": "网格 BFS 距离",
    "GridLocalMinimumCounting": "网格局部最小值统计",
    "GridTriangleCounting": "网格三角形枚举",
    "LandformGenerationCounting": "地形排列计数",
    "LangtonAnt-QA": "兰顿蚂蚁模拟",
    "Lifegame-QA": "生命游戏模拟",
    "MatrixPermutationBothDiagonalOne": "矩阵排列使双对角全1",
    "MatrixPermutationMainDiagonalOne": "矩阵排列使主对角全1",
    "MatrixPooling": "矩阵最大池化",
    "MaxGridPathIntersection": "网格路径最大交集",
    "MoneyChargingGame": "树上概率博弈",
    "MonochromeBlockCounting": "单色塔层数计数",
    "NewNimGame": "Nim 博弈变种",
    "RotateMatrix": "矩阵旋转变换",
    "RottenOranges": "多源 BFS 传播",
    "SpiralMatrix": "螺旋矩阵遍历",
    "StoneGame": "石子博弈",
    "StoneIntervalsGame": "石子区间博弈",
    "TuringMachine2d-QA": "2D 图灵机模拟",
    "WarehouseConstruction": "仓库建设优化",
    "WhackAMole": "打地鼠网格覆盖",
    # ---- Cognition (moved FbiBinaryTree, WeightedBinarytree to Graphs) ----
    "Hue-QA": "颜色渐变识别",
    "Maze3D-QA": "3D 迷宫空间理解",
    "OddOneOutPoly": "找不同图形",
    "RectangleCount": "图像中矩形计数",
    "RubiksCube-QA": "魔方状态理解",
    "SequenceCompletionPoly": "图形序列补全",
    "SymmetryFillPoly": "对称图形填充",
    "TransformResultPoly": "图形变换预测",
    # ---- Geometry ----
    "ConvexHull": "凸包计算",
    "LargestConvexPolygon": "最大凸多边形",
    "LargestRectangleAmongPoints": "点集最大矩形",
    "PipelineArrangement": "管道排列优化",
    "SkaRockGarden": "坐标交换最小周长",
    "SmallestCircle": "最小包围圆",
    "SumTriangleArea": "三角形面积求和",
    "Tangram-QA": "七巧板几何拼接",
    "VisibleLine": "可见线段判定",
    # ---- Graphs ----
    "FbiBinaryTree": "FBI 二叉树分类",
    "GraphContainTreeCounting": "图包含树方案计数",
    "GraphIsomorphism": "图同构判定",
    "GridComponent": "网格连通分量",
    "HamiltonianPath": "最小权哈密顿路径",
    "HamiltonianPathExistence": "哈密顿路径存在性",
    "LargestIsland": "最大岛屿面积",
    "LongestPath": "最长简单路径",
    "MaximumAchromaticNumber": "最大完全着色数",
    "MaximumClique": "最大团",
    "MaximumIndependentSetGrid": "网格最大独立集",
    "MaximumIndependentSetTree": "树最大独立集",
    "MaximumWeightMatching": "最大权重匹配",
    "MinimumChromaticNumber": "最小色数",
    "MinimumDirectedSpanningTree": "最小有向生成树",
    "MinimumDominatingSetGrid": "网格最小支配集",
    "MinimumSpanningTreeCounting": "最小生成树计数",
    "MinimumWeightedSpanningTree": "最小加权生成树",
    "MixedGraphEulerianCircuit": "混合图欧拉回路",
    "Patrol": "树巡逻路径优化",
    "ShortestPath": "图/网格最短路径",
    "SpyNetwork": "有向图最小顶点覆盖",
    "TreeAddOneEdgeDiameter": "添加边最小化树直径",
    "TreeCenter": "加权树中心",
    "TreeChangeOneEdgeDiameter": "改变边最小化树直径",
    "TreeColoring": "树着色最大化距离",
    "TreeDistanceEqualTriadCounting": "等距三元组计数",
    "TreeEvenPartitioning": "树均匀分区",
    "TreeTopologicalSequenceCounting": "拓扑序列计数",
    "WeightedBinarytree": "带权二叉树构造",
    # ---- Logic ----
    "Battleships": "战舰谜题",
    "Binairo": "Binairo 填充",
    "CircuitLogic": "逻辑电路评估",
    "Futoshiki": "不等式数独",
    "Hitori": "Hitori 涂黑消除",
    "Renzoku": "连续约束数独",
    "StarBattle": "星之战求解",
    "StarBattle-QA": "星之战问答",
    "Tents-QA": "帐篷谜题",
    "Thermometers": "温度计谜题",
    # ---- Perception ----
    "3DReconstruction-QA": "3D 重建问答",
    "ChartToTable": "图表数据提取",
    "ContourPlot": "等高线图函数识别",
    "DAGToTopoOrder": "DAG 拓扑排序提取",
    "FlowNetwork": "流网络最大流",
    "FunctionGraph": "函数图像表达式识别",
    "GraphToAdjacency": "图结构邻接矩阵提取",
    "GraphToMST": "图 MST 边集识别",
    "ParametricCurve": "参数曲线方程识别",
    "PolarPlot": "极坐标图方程识别",
    "TreeToTraversal": "树遍历序列提取",
    "VectorField": "向量场表达式识别",
    # ---- Puzzles ----
    "BinarioNoAdjacencyRequirement": "简化版 Binario",
    "CampsitePuzzle": "营地谜题",
    "ChessRanger-QA": "棋子移动范围问答",
    "EightDigitPuzzle": "八数码滑块",
    "Freecell-QA": "空当接龙问答",
    "GridParityConstruction": "网格奇偶构造",
    "HitoriPuzzle": "Hitori 变种",
    "Jewel2-QA": "宝石消除问答",
    "JugPuzzle": "倒水问题",
    "Kakurasu": "Kakurasu 谜题",
    "KloBlocks": "积木操作",
    "Klondike-QA": "纸牌接龙问答",
    "KnightSwap": "骑士交换",
    "MagicSquarePuzzle": "幻方填充",
    "Maze": "迷宫寻路",
    "Maze-QA": "迷宫问答",
    "MiniSudoku": "迷你数独",
    "NQueens": "N 皇后",
    "NinePuzzle": "九宫格推盘",
    "Numbrix": "数路谜题",
    "Pacman-QA": "吃豆人问答",
    "PyramidChess-QA": "金字塔棋问答",
    "RhythmGame-QA": "节奏游戏问答",
    "SkyscraperPuzzle": "摩天大楼谜题",
    "SkyscraperSumPuzzle": "摩天大楼求和",
    "Snake-QA": "贪吃蛇问答",
    "Sokoban-QA": "推箱子问答",
    "SpaceInvaders-QA": "太空侵略者问答",
    "SpiderSolitaire-QA": "蜘蛛纸牌问答",
    "Survo": "Survo 谜题",
    "Tetris-QA": "俄罗斯方块问答",
    "TetrisAttack": "方块交换消除",
    "TicTacToe-QA": "井字棋问答",
    "TowerOfHanoi": "河内塔",
    "Tsumego": "围棋死活题",
    "TwiddlePuzzle": "旋转拼图",
    "UltraTicTacToe-QA": "超级井字棋问答",
    "WordSearch-QA": "单词搜索问答",
    "Zuma-QA": "祖玛问答",
    # ---- Games (multi-turn) ----
    "Alquerque": "中世纪双人直棋",
    "Breakthrough": "突破棋",
    "Chess": "国际象棋",
    "ConnectFour": "四子棋",
    "ConnectFourMultiAgent": "多智能体四子棋",
    "Crosswords": "填字游戏",
    "Crusade": "十字军棋",
    "FifteenPuzzle": "十五数码推盘",
    "FrozenLake": "冰湖导航",
    "Game2048": "2048 数字合并",
    "GinRummy": "金拉米纸牌",
    "Go": "围棋",
    "LeducHoldem": "Leduc 德州扑克",
    "LightsOut": "关灯游戏",
    "LinesOfAction": "连接棋",
    "Minesweeper": "扫雷",
    "Nim": "Nim 取子博弈",
    "Othello": "黑白棋",
    "PegJump": "独粒钻石棋",
    "RushHour": "华容道停车场",
    "SimpleTak": "Tak 简化策略棋",
    "Sokoban": "推箱子",
    "Sudoku": "数独",
    "TexasHoldem": "限注德州扑克",
    "TexasHoldemNoLimit": "无限注德州扑克",
    "TicTacToe": "井字棋",
    "TowerOfHanoiMultiTurn": "多回合河内塔",
    "UltimateTicTacToe": "超级井字棋",
    "WildTicTacToe": "自由井字棋",
    "WordSearch": "单词搜索",
    "Wordle": "Wordle 猜词",
    # ---- Spatial (multi-turn) ----
    "CollectHealth": "收集血包导航",
    "DoorKey": "钥匙开门导航",
    "DynamicObstacles": "动态障碍物避让",
    "Empty": "空房间导航基线",
    "FourRooms2D": "2D 四房间导航",
    "FourRooms3D": "3D 四房间导航",
    "Hallway": "走廊导航",
    "LavaGap": "岩浆间隙穿越",
    "MazeS2": "迷宫导航(尺寸2)",
    "MazeS3": "迷宫导航(尺寸3)",
    "MazeS3Fast": "快速迷宫(尺寸3)",
    "MultiRoom": "多房间导航",
    "OneRoom": "单房间导航",
    "OneRoomS6": "单房间(尺寸6)",
    "OneRoomS6Fast": "快速单房间(尺寸6)",
    "PickupObjects": "拾取物品导航",
    "PutNext": "放置物品导航",
    "RoomObjects": "房间物品交互",
    "Sidewalk": "人行道导航",
    "Sign": "标志识别导航",
    "TMaze": "T 形迷宫",
    "TMazeLeft": "T 形迷宫(左转)",
    "TMazeRight": "T 形迷宫(右转)",
    "ThreeRooms": "三房间导航",
    "Unlock": "解锁房门导航",
    "WallGap": "墙壁缺口穿越",
    "YMaze": "Y 形迷宫",
    "YMazeLeft": "Y 形迷宫(左转)",
    "YMazeRight": "Y 形迷宫(右转)",
    # ---- Temporal (multi-turn) ----
    "Airstriker": "空中打击射击游戏",
    "AlteredBeast": "兽王记动作游戏",
    "CastleOfIllusion": "幻影城堡平台游戏",
    "CastlevaniaBloodlines": "恶魔城血族动作",
    "Columns": "宝石方块消除",
    "DynamiteHeaddy": "炸弹人动作游戏",
    "GoldenAxe": "战斧动作游戏",
    "KidChameleon": "变色龙小子平台",
    "MortalKombatII": "真人快打II格斗",
    "SpaceHarrierII": "太空战士II射击",
    "StreetsOfRage2": "怒之铁拳2格斗",
    "Strider": "出击飞龙动作",
    "ThunderForceIII": "雷电力量III射击",
    # ---- Special ----
    "GenEval": "文本到图像生成质量评估",
    "SingleTurn": "离线单回合轨迹评估",
    "VLMEval-Base": "VLM 基准评测",
}


def _env_name(env_id: str) -> str:
    """Extract env name without category prefix and version suffix."""
    name = env_id.split("/")[-1]
    if name.endswith("-v0"):
        name = name[:-3]
    return name


def image_to_base64(img) -> str:
    """Convert PIL Image to base64 data URI."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def get_oracle_answer(env: Any, info: dict[str, Any]) -> str | None:
    """Retrieve oracle answer from environment or info dict."""

    def _normalize(value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            return value
        try:
            import numpy as np

            if isinstance(value, np.generic):
                return str(value.item())
        except Exception:
            pass
        if isinstance(value, list | tuple):
            if all(isinstance(row, list | tuple) for row in value):
                return "\n".join(" ".join(map(str, row)) for row in value)
            return " ".join(map(str, value))
        return str(value)

    # Try wrapper attribute (ReasoningGym)
    try:
        oracle = env.get_wrapper_attr("_oracle_answer")
        oracle = _normalize(oracle)
        if oracle:
            return oracle
    except (AttributeError, KeyError):
        pass

    # Try info dict
    oracle = _normalize(info.get("oracle_answer"))
    if oracle:
        return oracle

    # Try reference_answer (RLVE)
    oracle = _normalize(info.get("reference_answer"))
    if oracle:
        return oracle

    return None


def test_reward(env: Any, env_id: str, oracle: str, seed: int) -> dict:
    """Test reward for correct and empty answers."""
    result = {"oracle": oracle, "oracle_reward": None, "empty_reward": None}

    def _get_agent_key(obs_dict: dict) -> str:
        return next(k for k in obs_dict if k != "__all__")

    # Test correct answer
    try:
        obs_dict, _ = env.reset(seed=seed)
        agent_key = _get_agent_key(obs_dict)
        _, reward_dict, _, _, _ = env.step({agent_key: oracle})
        result["oracle_reward"] = reward_dict[agent_key]
    except Exception as e:
        result["oracle_reward_error"] = str(e)

    # Test empty answer
    try:
        obs_dict, _ = env.reset(seed=seed)
        agent_key = _get_agent_key(obs_dict)
        _, reward_dict, _, _, _ = env.step({agent_key: ""})
        result["empty_reward"] = reward_dict[agent_key]
    except Exception as e:
        result["empty_reward_error"] = str(e)

    return result


def run_env(env_id: str) -> dict:
    """Run a single environment and collect report data."""
    category = env_id.split("/")[0] if "/" in env_id else "Unknown"
    record = {
        "env_id": env_id,
        "status": "error",
        "category": category,
        "category_cn": CATEGORY_CN.get(category, ""),
        "env_cn": ENV_CN.get(_env_name(env_id), ""),
    }

    try:
        env = gym_v.make(env_id)
        obs_dict, info_dict = env.reset(seed=SEED)

        # Pick the first real agent key (skip "__all__")
        agent_key = next(k for k in obs_dict if k != "__all__")
        obs: Observation = obs_dict[agent_key]
        info = info_dict.get(agent_key, {})

        # Description
        try:
            record["description"] = env.description
        except Exception:
            record["description"] = ""

        # Image
        if obs.image is not None:
            record["image_b64"] = image_to_base64(obs.image)
            record["image_size"] = list(obs.image.size)
        else:
            record["image_b64"] = None
            record["image_size"] = None

        # Text
        record["obs_text"] = obs.text

        # Oracle answer
        oracle = get_oracle_answer(env, info)
        record["oracle_answer"] = oracle

        # Reward tests
        if oracle:
            record["reward_tests"] = test_reward(env, env_id, oracle, SEED)
        else:
            record["reward_tests"] = None

        # Metadata
        record["obs_metadata"] = {
            k: str(v)[:200] for k, v in (obs.metadata or {}).items()
        }

        record["status"] = "ok"
        env.close()

    except Exception as e:
        record["error"] = str(e)
        record["traceback"] = traceback.format_exc()

    return record


def generate_html(records: list[dict]) -> str:
    """Generate self-contained HTML report from records."""
    ok_count = sum(1 for r in records if r["status"] == "ok")
    err_count = sum(1 for r in records if r["status"] == "error")
    total = len(records)

    # Collect categories
    categories = sorted(set(r["category"] for r in records))

    # Build category description JSON for JS
    cat_cn_json = json.dumps(CATEGORY_CN, ensure_ascii=False)

    cards_html = []
    for r in records:
        env_id = r["env_id"]
        status_class = "ok" if r["status"] == "ok" else "err"
        status_label = r["status"]

        # Chinese annotations
        cat_cn = r.get("category_cn", "")
        env_cn = r.get("env_cn", "")
        cat_cn_escaped = (
            cat_cn.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        env_cn_escaped = (
            env_cn.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )

        cn_html = ""
        if cat_cn or env_cn:
            parts = []
            if cat_cn:
                parts.append(f'<span class="cat-cn-tag">{cat_cn_escaped}</span>')
            if env_cn:
                parts.append(f'<span class="env-cn-tag">{env_cn_escaped}</span>')
            cn_html = f'<div class="cn-info">{" ".join(parts)}</div>'

        # Image
        if r.get("image_b64"):
            img_html = f'<img src="{r["image_b64"]}" alt="{env_id}" loading="lazy" />'
        else:
            img_html = '<div class="no-img">No Image</div>'

        # Description
        desc = r.get("description", "") or ""
        if not isinstance(desc, str):
            desc = json.dumps(desc, ensure_ascii=False, indent=2)
        desc_escaped = (
            desc.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )

        # Oracle + rewards
        oracle = r.get("oracle_answer", "") or ""
        oracle_display = oracle[:300] + "..." if len(oracle) > 300 else oracle
        oracle_escaped = (
            oracle_display.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

        reward_html = ""
        if r.get("reward_tests"):
            rt = r["reward_tests"]
            oracle_r = rt.get("oracle_reward", "N/A")
            empty_r = rt.get("empty_reward", "N/A")
            reward_html = f"""
            <div class="kv">
                <div>oracle_reward</div><div>{oracle_r}</div>
                <div>empty_reward</div><div>{empty_r}</div>
            </div>"""

        # Error
        error_html = ""
        if r.get("error"):
            err_escaped = (
                r["error"]
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            error_html = f'<pre class="error-detail">{err_escaped}</pre>'

        # Build category options for annotation dropdown
        cat_options = ['<option value="">-- 选择操作 --</option>']
        cat_options.append(
            f'<option value="keep">✓ 保持当前 ({r["category"]})</option>'
        )
        cat_options.append('<option value="pending">⏳ 待定</option>')
        for cat in categories:
            if cat != r["category"]:
                cat_label = CATEGORY_CN.get(cat, cat)
                cat_options.append(
                    f'<option value="move:{cat}">→ {cat} ({cat_label})</option>'
                )

        card = f"""
<div class="card" data-category="{r['category']}" data-status="{r['status']}" data-envid="{env_id}">
  <h2>{env_id} <span class="tag {status_class}">{status_label}</span></h2>
  {cn_html}
  <div class="card-body">
    <div class="card-img">{img_html}</div>
    <div class="card-info">
      <h3>Description</h3>
      <pre class="desc">{desc_escaped}</pre>
      <h3>Oracle Answer</h3>
      <pre class="oracle">{oracle_escaped}</pre>
      {reward_html}
      {error_html}
    </div>
  </div>
  <div class="annotation-bar">
    <label>分类标注：</label>
    <select class="ann-select" data-envid="{env_id}" onchange="updateAnnotation(this)">
      {"".join(cat_options)}
    </select>
    <input class="note-input" type="text" placeholder="备注（可选）" data-envid="{env_id}" onchange="updateNote(this)" />
  </div>
</div>"""
        cards_html.append(card)

    # Filter buttons
    filter_buttons = [
        '<button class="filter-btn active" data-filter="all">All ({total})</button>'
    ]
    for cat in categories:
        count = sum(1 for r in records if r["category"] == cat)
        cat_cn = CATEGORY_CN.get(cat, "")
        title_attr = f' title="{cat_cn}"' if cat_cn else ""
        filter_buttons.append(
            f'<button class="filter-btn" data-filter="{cat}"{title_attr}>{cat} ({count})</button>'
        )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Gym-V Environment Report v2</title>
<style>
* {{ box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }}
header {{ margin-bottom: 20px; }}
h1 {{ margin: 0 0 8px 0; }}
.summary {{ font-size: 18px; margin-bottom: 12px; }}
.summary .ok-count {{ color: #1a7f37; font-weight: bold; }}
.summary .err-count {{ color: #cf222e; font-weight: bold; }}
.filters {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
.filter-btn {{ padding: 6px 14px; border: 1px solid #ccc; border-radius: 20px; background: #fff; cursor: pointer; font-size: 13px; transition: all 0.2s; }}
.filter-btn:hover {{ border-color: #0969da; color: #0969da; }}
.filter-btn.active {{ background: #0969da; color: #fff; border-color: #0969da; }}
#cat-desc {{ font-size: 14px; color: #555; padding: 6px 0 12px 4px; min-height: 28px; }}
.card {{ border: 1px solid #ddd; border-radius: 10px; padding: 16px; margin: 12px 0; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
.card.hidden {{ display: none; }}
.card h2 {{ margin: 0 0 6px 0; font-size: 16px; }}
.cn-info {{ margin-bottom: 10px; font-size: 13px; line-height: 1.6; }}
.cat-cn-tag {{ display: inline-block; background: #eef3ff; color: #0550ae; padding: 2px 10px; border-radius: 4px; margin-right: 8px; font-weight: 500; }}
.env-cn-tag {{ display: inline-block; background: #fff8e1; color: #7a5d00; padding: 2px 10px; border-radius: 4px; font-weight: 500; }}
.card-body {{ display: flex; gap: 16px; align-items: flex-start; }}
.card-img {{ flex-shrink: 0; }}
.card-img img {{ max-width: 400px; max-height: 300px; border: 1px solid #eee; border-radius: 6px; cursor: pointer; transition: transform 0.2s; }}
.card-img img:hover {{ transform: scale(1.02); }}
.card-info {{ flex: 1; min-width: 0; }}
.card-info h3 {{ margin: 8px 0 4px 0; font-size: 13px; color: #666; text-transform: uppercase; }}
pre {{ background: #f6f8fa; padding: 8px 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; white-space: pre-wrap; word-break: break-word; margin: 0 0 8px 0; }}
.desc {{ max-height: 120px; overflow-y: auto; }}
.oracle {{ max-height: 80px; overflow-y: auto; }}
.no-img {{ width: 200px; height: 120px; display: flex; align-items: center; justify-content: center; background: #f0f0f0; border-radius: 6px; color: #999; }}
.tag {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
.ok {{ background: #e6ffed; color: #1a7f37; }}
.err {{ background: #ffebe9; color: #cf222e; }}
.kv {{ display: grid; grid-template-columns: 140px 1fr; gap: 4px 8px; font-size: 13px; }}
.kv div:nth-child(odd) {{ color: #666; }}
.error-detail {{ background: #ffebe9; color: #cf222e; }}
.modal {{ display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.8); z-index: 1000; cursor: pointer; }}
.modal img {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); max-width: 95vw; max-height: 95vh; border-radius: 8px; }}

/* Annotation UI */
.annotation-bar {{ display: flex; align-items: center; gap: 10px; margin-top: 10px; padding: 10px 12px; background: #f6f8fa; border-radius: 8px; border: 1px solid #e1e4e8; flex-wrap: wrap; }}
.annotation-bar label {{ font-size: 13px; font-weight: 600; color: #333; white-space: nowrap; }}
.annotation-bar select {{ padding: 4px 8px; border: 1px solid #ccc; border-radius: 6px; font-size: 13px; background: #fff; cursor: pointer; min-width: 150px; }}
.annotation-bar select:focus {{ border-color: #0969da; outline: none; box-shadow: 0 0 0 2px rgba(9,105,218,0.2); }}
.annotation-bar .note-input {{ flex: 1; min-width: 200px; padding: 4px 8px; border: 1px solid #ccc; border-radius: 6px; font-size: 13px; }}
.annotation-bar .note-input:focus {{ border-color: #0969da; outline: none; box-shadow: 0 0 0 2px rgba(9,105,218,0.2); }}
.card[data-annotation="keep"] {{ border-left: 4px solid #1a7f37; }}
.card[data-annotation="pending"] {{ border-left: 4px solid #bf8700; }}
.card[data-annotation="move"] {{ border-left: 4px solid #0969da; }}
.annotation-status {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; margin-left: 8px; }}
.annotation-status.keep {{ background: #e6ffed; color: #1a7f37; }}
.annotation-status.pending {{ background: #fff8e1; color: #7a5d00; }}
.annotation-status.move {{ background: #ddf4ff; color: #0550ae; }}

/* Floating toolbar */
#annotation-toolbar {{ position: fixed; bottom: 20px; right: 20px; background: #fff; border: 1px solid #ddd; border-radius: 12px; padding: 12px 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); z-index: 999; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; max-width: 480px; }}
#annotation-toolbar .toolbar-stats {{ font-size: 12px; color: #666; margin-right: 4px; }}
#annotation-toolbar button {{ padding: 6px 14px; border: 1px solid #ccc; border-radius: 6px; font-size: 13px; cursor: pointer; font-weight: 500; transition: all 0.2s; }}
#annotation-toolbar .btn-export {{ background: #0969da; color: #fff; border-color: #0969da; }}
#annotation-toolbar .btn-export:hover {{ background: #0550ae; }}
#annotation-toolbar .btn-import {{ background: #fff; color: #333; }}
#annotation-toolbar .btn-import:hover {{ border-color: #0969da; color: #0969da; }}
#annotation-toolbar .btn-clear {{ background: #fff; color: #cf222e; border-color: #ffcdd2; }}
#annotation-toolbar .btn-clear:hover {{ background: #ffebe9; }}
.filter-annotation {{ display: flex; gap: 6px; margin-top: 6px; }}
.filter-annotation .filter-ann-btn {{ padding: 4px 10px; border: 1px solid #ccc; border-radius: 14px; background: #fff; cursor: pointer; font-size: 12px; transition: all 0.2s; }}
.filter-annotation .filter-ann-btn:hover {{ border-color: #0969da; color: #0969da; }}
.filter-annotation .filter-ann-btn.active {{ background: #0969da; color: #fff; border-color: #0969da; }}
</style>
</head>
<body>
<header>
  <h1>Gym-V Environment Report v2</h1>
  <div class="summary">
    Total: {total} |
    <span class="ok-count">OK: {ok_count}</span> |
    <span class="err-count">Error: {err_count}</span>
  </div>
  <div class="filters">
    {"".join(filter_buttons)}
  </div>
  <div id="cat-desc"></div>
  <div class="filter-annotation">
    <span style="font-size:13px;color:#666;line-height:24px;">标注筛选：</span>
    <button class="filter-ann-btn active" data-ann-filter="all">全部</button>
    <button class="filter-ann-btn" data-ann-filter="annotated">已标注</button>
    <button class="filter-ann-btn" data-ann-filter="unannotated">未标注</button>
    <button class="filter-ann-btn" data-ann-filter="keep">保持</button>
    <button class="filter-ann-btn" data-ann-filter="pending">待定</button>
    <button class="filter-ann-btn" data-ann-filter="move">需迁移</button>
  </div>
</header>

<div id="modal" class="modal" onclick="this.style.display='none'">
  <img id="modal-img" src="" />
</div>

<div id="cards">
{"".join(cards_html)}
</div>

<div id="annotation-toolbar">
  <div class="toolbar-stats" id="ann-stats">已标注: 0/{total}</div>
  <button class="btn-export" onclick="exportAnnotations()">导出 JSON</button>
  <button class="btn-import" onclick="document.getElementById('import-file').click()">导入 JSON</button>
  <button class="btn-clear" onclick="clearAnnotations()">清除全部</button>
  <input type="file" id="import-file" accept=".json" style="display:none" onchange="importAnnotations(event)" />
</div>

<script>
const catCN = {cat_cn_json};
const STORAGE_KEY = 'gymv-annotations';

// --- Annotation state ---
let annotations = {{}};

function loadAnnotations() {{
  try {{
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) annotations = JSON.parse(saved);
  }} catch(e) {{}}
  // Apply to UI
  for (const [envId, ann] of Object.entries(annotations)) {{
    const select = document.querySelector(`.ann-select[data-envid="${{envId}}"]`);
    if (select) {{
      select.value = ann.decision || '';
      const card = select.closest('.card');
      applyCardStyle(card, ann.decision);
    }}
    const noteInput = document.querySelector(`.note-input[data-envid="${{envId}}"]`);
    if (noteInput && ann.note) noteInput.value = ann.note;
  }}
  updateStats();
}}

function saveAnnotations() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(annotations));
  updateStats();
}}

function updateAnnotation(select) {{
  const envId = select.dataset.envid;
  const val = select.value;
  const card = select.closest('.card');
  if (!val) {{
    delete annotations[envId];
    applyCardStyle(card, '');
  }} else {{
    if (!annotations[envId]) annotations[envId] = {{}};
    annotations[envId].decision = val;
    annotations[envId].current_category = card.dataset.category;
    applyCardStyle(card, val);
  }}
  saveAnnotations();
}}

function updateNote(input) {{
  const envId = input.dataset.envid;
  if (!annotations[envId]) return;
  annotations[envId].note = input.value;
  saveAnnotations();
}}

function applyCardStyle(card, decision) {{
  card.removeAttribute('data-annotation');
  // Remove old status badge
  const oldBadge = card.querySelector('.annotation-status');
  if (oldBadge) oldBadge.remove();
  if (!decision) return;

  let annType, label;
  if (decision === 'keep') {{
    annType = 'keep'; label = '保持';
  }} else if (decision === 'pending') {{
    annType = 'pending'; label = '待定';
  }} else if (decision.startsWith('move:')) {{
    annType = 'move'; label = '→ ' + decision.split(':')[1];
  }}
  card.setAttribute('data-annotation', annType);
  const badge = document.createElement('span');
  badge.className = 'annotation-status ' + annType;
  badge.textContent = label;
  card.querySelector('h2').appendChild(badge);
}}

function updateStats() {{
  const total = document.querySelectorAll('.card[data-envid]').length;
  const annotated = Object.keys(annotations).length;
  const keep = Object.values(annotations).filter(a => a.decision === 'keep').length;
  const pending = Object.values(annotations).filter(a => a.decision === 'pending').length;
  const move = Object.values(annotations).filter(a => a.decision && a.decision.startsWith('move:')).length;
  document.getElementById('ann-stats').innerHTML =
    `已标注: <b>${{annotated}}</b>/${{total}} &nbsp;|&nbsp; 保持: ${{keep}} &nbsp; 待定: ${{pending}} &nbsp; 迁移: ${{move}}`;
}}

function exportAnnotations() {{
  // Build a clean export with summary
  const exportData = {{
    _meta: {{
      exported_at: new Date().toISOString(),
      total_annotated: Object.keys(annotations).length,
    }},
    annotations: {{}}
  }};
  for (const [envId, ann] of Object.entries(annotations)) {{
    let target = ann.current_category;
    if (ann.decision === 'pending') target = '待定';
    else if (ann.decision && ann.decision.startsWith('move:')) target = ann.decision.split(':')[1];
    exportData.annotations[envId] = {{
      current: ann.current_category,
      decision: ann.decision,
      target: target,
      note: ann.note || ''
    }};
  }}
  const blob = new Blob([JSON.stringify(exportData, null, 2)], {{ type: 'application/json' }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'env_annotations.json';
  a.click();
  URL.revokeObjectURL(url);
}}

function importAnnotations(event) {{
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function(e) {{
    try {{
      const data = JSON.parse(e.target.result);
      // Support both flat format and nested format
      const anns = data.annotations || data;
      // Clear current
      annotations = {{}};
      for (const [envId, ann] of Object.entries(anns)) {{
        if (typeof ann === 'object' && ann.decision) {{
          annotations[envId] = {{
            decision: ann.decision,
            current_category: ann.current || '',
            note: ann.note || ''
          }};
        }}
      }}
      saveAnnotations();
      // Reload UI
      document.querySelectorAll('.card[data-envid]').forEach(card => {{
        const envId = card.dataset.envid;
        const select = card.querySelector('.ann-select');
        const noteInput = card.querySelector('.note-input');
        const ann = annotations[envId];
        if (ann) {{
          select.value = ann.decision;
          applyCardStyle(card, ann.decision);
          if (noteInput && ann.note) noteInput.value = ann.note;
        }} else {{
          select.value = '';
          applyCardStyle(card, '');
          if (noteInput) noteInput.value = '';
        }}
      }});
      updateStats();
      alert('导入成功！共导入 ' + Object.keys(annotations).length + ' 条标注。');
    }} catch(err) {{
      alert('导入失败: ' + err.message);
    }}
  }};
  reader.readAsText(file);
  event.target.value = '';
}}

function clearAnnotations() {{
  if (!confirm('确定清除所有标注？此操作不可撤销。')) return;
  annotations = {{}};
  saveAnnotations();
  document.querySelectorAll('.card[data-envid]').forEach(card => {{
    card.querySelector('.ann-select').value = '';
    const noteInput = card.querySelector('.note-input');
    if (noteInput) noteInput.value = '';
    applyCardStyle(card, '');
  }});
}}

// --- Category filter ---
let activeCatFilter = 'all';
let activeAnnFilter = 'all';

function applyFilters() {{
  document.querySelectorAll('.card').forEach(card => {{
    let showCat = (activeCatFilter === 'all' || card.dataset.category === activeCatFilter);
    let showAnn = true;
    const ann = card.getAttribute('data-annotation');
    if (activeAnnFilter === 'annotated') showAnn = !!ann;
    else if (activeAnnFilter === 'unannotated') showAnn = !ann;
    else if (activeAnnFilter === 'keep') showAnn = ann === 'keep';
    else if (activeAnnFilter === 'pending') showAnn = ann === 'pending';
    else if (activeAnnFilter === 'move') showAnn = ann === 'move';

    if (showCat && showAnn) card.classList.remove('hidden');
    else card.classList.add('hidden');
  }});
}}

document.querySelectorAll('.filter-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeCatFilter = btn.dataset.filter;
    applyFilters();
    const descEl = document.getElementById('cat-desc');
    descEl.textContent = (activeCatFilter === 'all') ? '' : (catCN[activeCatFilter] || '');
  }});
}});

document.querySelectorAll('.filter-ann-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.filter-ann-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeAnnFilter = btn.dataset.annFilter;
    applyFilters();
  }});
}});

// Image modal
document.querySelectorAll('.card-img img').forEach(img => {{
  img.addEventListener('click', (e) => {{
    e.stopPropagation();
    document.getElementById('modal-img').src = img.src;
    document.getElementById('modal').style.display = 'block';
  }});
}});

// Load saved annotations on page load
loadAnnotations();
</script>
</body>
</html>"""
    return html


def main():
    print(f"Found {len(registry)} registered environments")

    # Collect all env IDs, sorted
    env_ids = sorted(registry.keys())

    records = []
    for i, env_id in enumerate(env_ids):
        spec = registry[env_id]
        # Skip environments that require special setup (multi-turn, retro, etc.)
        max_steps = spec.max_episode_steps
        print(
            f"[{i+1}/{len(env_ids)}] {env_id} (max_steps={max_steps}) ... ",
            end="",
            flush=True,
        )

        t0 = time.time()
        record = run_env(env_id)
        elapsed = time.time() - t0

        print(f"{record['status']} ({elapsed:.1f}s)")
        records.append(record)

    # Write JSONL (without base64 images to keep file size reasonable)
    print(f"\nWriting JSONL to {JSONL_PATH}")
    with open(JSONL_PATH, "w") as f:
        for r in records:
            row = {k: v for k, v in r.items() if k != "image_b64"}
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    # Write HTML
    print(f"Writing HTML to {HTML_PATH}")
    html = generate_html(records)
    with open(HTML_PATH, "w") as f:
        f.write(html)

    # Summary
    ok = sum(1 for r in records if r["status"] == "ok")
    err = sum(1 for r in records if r["status"] == "error")
    print(f"\nDone! Total: {len(records)} | OK: {ok} | Error: {err}")

    if err > 0:
        print("\nFailed environments:")
        for r in records:
            if r["status"] == "error":
                print(f"  - {r['env_id']}: {r.get('error', 'unknown')}")


if __name__ == "__main__":
    main()
