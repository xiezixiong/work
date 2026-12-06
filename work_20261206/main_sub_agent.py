import os
import re
from operator import add
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

API_KEY = os.getenv("QWEN_API_KEY")
BASE_URL = os.getenv(
    "QWEN_BASE_URL",
    "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
)
MODEL_NAME = os.getenv("QWEN_MODEL", "qwen4-max")

MAX_ROUNDS = 4      # 主图最多执行几轮子任务，防止死循环
MAX_REWRITE = 1     # 事实核查不通过后，最多重写几次
DEFAULT_CITY = "成都"


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_NAME,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0,
        extra_body={"enable_thinking": False},
    )



# %%
WEATHER = {
    "成都": "未来 3 天多雨，气温 18-24℃，户外活动受限",
    "北京": "未来 3 天晴，气温 25-32℃",
    "上海": "未来 3 天多云，气温 22-28℃",
    "杭州": "未来 3 天小雨，气温 20-26℃",
}
DAILY_COST = {"成都": 600, "北京": 800, "上海": 900, "杭州": 700}
ATTRACTIONS = {
    "成都": "武侯祠、宽窄巷子、杜甫草堂；雨天可去成都博物馆、四川博物院",
    "北京": "故宫、颐和园、天坛；雨天可去国家博物馆",
    "上海": "外滩、豫园、迪士尼；雨天可去上海博物馆",
    "杭州": "西湖、灵隐寺、西溪湿地；雨天可去浙江省博物馆",
}


@tool
def get_weather(city: str) -> str:
    """查询城市未来 3 天天气。"""
    return WEATHER.get(city, f"{city}：暂无天气数据")


@tool
def estimate_budget(city: str, days: int = 3) -> str:
    """估算旅行预算，返回总价和费用构成。"""
    daily = DAILY_COST.get(city)
    if daily is None:
        return f"{city}：暂无预算数据"
    total = daily * days
    return (
        f"{city} {days} 天预计 {total} 元"
        f"（住宿 {daily * 0.5 * days:.0f} + 餐饮 {daily * 0.3 * days:.0f}"
        f" + 门票交通 {daily * 0.2 * days:.0f}）"
    )


@tool
def get_attractions(city: str) -> str:
    """推荐城市景点，并给出雨天备选（演示数据）。"""
    return ATTRACTIONS.get(city, f"{city}：暂无景点数据")


TOOLS = {
    "get_weather": get_weather,
    "estimate_budget": estimate_budget,
    "get_attractions": get_attractions,
}


class MainState(TypedDict, total=False):
    # 输入
    user_request: str

    # 计划：覆写字段（对应“消息的覆盖”）
    plan: list[str]
    round: int

    # 证据：追加字段（对应“消息的追加”）
    observations: Annotated[list[str], add]

    # 本轮快照，供观察节点使用
    last_task: str
    last_tool: str
    last_result: str

    # 输出与核查
    final_answer: str
    grounded: bool
    review_feedback: str
    review_count: int


class SubState(TypedDict, total=False):
    task: str
    tool_name: str
    city: str
    days: int
    tool_result: str
    note: str


class Plan(BaseModel):
    tasks: list[str] = Field(description="按执行顺序排列的待办任务，每条一句话")


class ToolChoice(BaseModel):
    tool_name: Literal["get_weather", "estimate_budget", "get_attractions"]
    city: str = Field(description="城市名")
    days: int = Field(default=3, description="行程天数，只有预算工具需要")
    reason: str = Field(default="", description="为什么选这个工具")


class ReplanResult(BaseModel):
    remaining_plan: list[str] = Field(description="覆写后的剩余任务；全部完成时返回空列表")
    adjustment_reason: str = Field(default="", description="调整计划的原因；没调整就留空")


class GroundCheck(BaseModel):
    grounded: bool = Field(description="回答是否完全由工具证据支持")
    unsupported_claims: list[str] = Field(default_factory=list, description="没有证据支持的具体说法")

def extract_city(text: str) -> str:
    for city in WEATHER:
        if city in text:
            return city
    return DEFAULT_CITY


def choose_tool(state: SubState) -> dict:
    """子图节点 1：根据任务选一个工具。"""
    task = state["task"]
    prompt = f"""你是子图的工具调度员。根据任务选择最合适的一个工具，并给出参数。
可用工具：
- get_weather(city): 查天气
- estimate_budget(city, days): 估算预算
- get_attractions(city): 推荐景点

任务：{task}
只调用一个工具，城市从任务里提取；任务没说天数就按 3 天。"""
    try:
        choice = get_llm().with_structured_output(ToolChoice, method="function_calling").invoke(prompt)
        return {"tool_name": choice.tool_name, "city": choice.city or extract_city(task), "days": choice.days or 3}
    except Exception as exc:
        # 模型不可用时按关键词兜底，保证子图仍能跑
        print(f"[子图] 选工具模型不可用，按关键词兜底: {exc}")
        name = "get_weather"
        if "预算" in task or "花费" in task or "钱" in task:
            name = "estimate_budget"
        elif "景点" in task or "玩" in task or "逛" in task:
            name = "get_attractions"
        days_match = re.search(r"(\d+)\s*天", task)
        return {
            "tool_name": name,
            "city": extract_city(task),
            "days": int(days_match.group(1)) if days_match else 3,
        }


def run_tool(state: SubState) -> dict:
    """子图节点 2：执行工具，错误也作为结果返回，不抛出。"""
    name = state.get("tool_name") or ""
    tool_fn = TOOLS.get(name)
    if tool_fn is None:
        return {"tool_result": f"未知工具：{name}"}

    args = {"city": state.get("city") or DEFAULT_CITY}
    if name == "estimate_budget":
        args["days"] = state.get("days") or 3
    try:
        result = tool_fn.invoke(args)
    except Exception as exc:
        result = f"工具执行失败：{exc}"
    print(f"[子图] {name}({args}) -> {result}")
    return {"tool_result": result}


def summarize(state: SubState) -> dict:
    """子图节点 3：把任务、工具、结果整理成一条观察记录。"""
    return {"note": f"任务：{state['task']}｜工具：{state['tool_name']}｜结果：{state['tool_result']}"}


def build_subgraph():
    builder = StateGraph(SubState)
    builder.add_node("choose_tool", choose_tool)
    builder.add_node("run_tool", run_tool)
    builder.add_node("summarize", summarize)
    builder.add_edge(START, "choose_tool")
    builder.add_edge("choose_tool", "run_tool")
    builder.add_edge("run_tool", "summarize")
    builder.add_edge("summarize", END)
    return builder.compile()


subgraph = build_subgraph()


def plan_tasks(state: MainState) -> dict:
    """主图节点 1：把用户请求拆成 2-4 个可用工具完成的任务。"""
    prompt = f"""你是旅行助手的主图规划器。把用户请求拆成 2-4 个可以用工具完成的任务。
可用工具：
- get_weather(city): 查天气
- estimate_budget(city, days): 估算预算
- get_attractions(city): 推荐景点

要求：每个任务一句话，包含城市和必要参数；不要写“联系酒店”这类工具做不到的任务。
用户请求：{state['user_request']}"""
    try:
        result = get_llm().with_structured_output(Plan, method="function_calling").invoke(prompt)
        tasks = [task.strip() for task in result.tasks if task.strip()][:4]
    except Exception as exc:
        print(f"[主图] 拆解任务模型不可用，使用兜底计划: {exc}")
        tasks = [f"查询{DEFAULT_CITY}未来天气", f"估算{DEFAULT_CITY} 3 天预算", f"推荐{DEFAULT_CITY}景点"]
    print(f"[主图] 初始计划：{tasks}")
    return {"plan": tasks, "round": 0, "review_count": 0}


def run_subtask(state: MainState) -> dict:
    """主图节点 2：取出 plan[0]，调用子图，把子图 State 转回主图 State。

    这里就是“主图套子图”的关键：子图有自己的 State，用函数做输入/输出转换。
    """
    task = state["plan"][0]
    sub_result = subgraph.invoke({"task": task})
    observation = f"任务：{task}\n工具：{sub_result.get('tool_name')}\n结果：{sub_result.get('tool_result')}"
    return {
        "observations": [observation],
        "last_task": task,
        "last_tool": sub_result.get("tool_name", ""),
        "last_result": sub_result.get("tool_result", ""),
        "round": state.get("round", 0) + 1,
    }


def observe_and_replan(state: MainState) -> dict:
    """主图节点 3（核心）：根据工具结果覆写剩余计划。

    `plan` 没有 reducer，返回的列表会整体替换旧计划 —— 这就是“覆写”。
    如果工具结果暴露了新约束（比如下雨、预算超支），就在这里插入新任务，
    而不是让主图沿着原计划“假装知道”。
    """
    remaining = state.get("plan", [])[1:]
    evidence = "\n".join(state.get("observations", []))

    prompt = f"""你是主图的任务调度官。子图刚刚执行完一个任务并返回了工具结果。
请根据**工具结果**覆写剩余计划：
- 已完成的任务从计划里删除；
- 如果工具结果暴露了新约束（例如下雨、预算超支），插入能由工具验证的跟进任务；
- 不要添加工具无法完成的任务；
- 最多保留 3 条任务，全部完成时返回空列表。

用户请求：{state['user_request']}
刚完成的任务：{state['last_task']}
工具：{state['last_tool']}
工具结果：{state['last_result']}
当前剩余计划：{remaining}
已收集的工具证据：
{evidence}"""
    try:
        result = get_llm().with_structured_output(ReplanResult, method="function_calling").invoke(prompt)
        new_plan = [task.strip() for task in result.remaining_plan if task.strip()]
        reason = result.adjustment_reason.strip()
    except Exception as exc:
        print(f"[主图] 重规划模型不可用，按顺序推进: {exc}")
        new_plan, reason = remaining, ""

    # 防止模型把刚完成的任务又放回来
    new_plan = [task for task in new_plan if task != state.get("last_task")][:3]
    print(f"[主图] 覆写计划：{new_plan}" + (f"｜原因：{reason}" if reason else ""))

    updates = {"plan": new_plan}  # ← 覆写（没有 reducer 的字段）
    if reason:
        updates["observations"] = [f"计划调整：{reason}"]
    return updates


def write_answer(state: MainState) -> dict:
    """主图节点 4：只根据工具证据生成回答。"""
    evidence = "\n\n".join(state.get("observations", []))
    feedback = (state.get("review_feedback") or "").strip()
    feedback_text = (
        f"\n上一版回答被指出包含无依据内容：{feedback}\n请删掉或改写这些说法。"
        if feedback
        else ""
    )
    prompt = f"""你是旅行规划助手。根据工具证据回答用户请求。
规则：
1. 只能使用【工具证据】里的信息，禁止编造天气、价格、景点。
2. 证据不足时直接说明，不要猜。
3. 回答简洁，分点列出，并注明信息来自哪个工具。
{feedback_text}
用户请求：{state['user_request']}

【工具证据】
{evidence}"""
    try:
        text = get_llm().invoke(prompt).content
    except Exception as exc:
        print(f"[主图] 回答模型不可用，直接返回证据: {exc}")
        text = f"根据工具结果：\n{evidence}"
    return {"final_answer": text}


def review_answer(state: MainState) -> dict:
    """主图节点 5：事实核查，找出回答里没有证据支持的内容。"""
    prompt = f"""你是事实核查员。判断回答中的每个具体事实（天气、价格、景点、天数）
是否都能在工具证据中找到依据。泛泛的建议（如“注意保暖”）不算事实。
只指出没有依据的具体说法。

【工具证据】
{chr(10).join(state.get('observations', []))}

【回答】
{state.get('final_answer', '')}"""
    try:
        check = get_llm().with_structured_output(GroundCheck, method="function_calling").invoke(prompt)
    except Exception as exc:
        print(f"[主图] 核查模型不可用，放行: {exc}")
        return {"grounded": True, "review_feedback": ""}

    if check.grounded:
        print("[主图] 事实核查：通过")
        return {"grounded": True, "review_feedback": ""}
    print(f"[主图] 事实核查：不通过 -> {check.unsupported_claims}")
    return {
        "grounded": False,
        "review_feedback": "；".join(check.unsupported_claims) or "存在无证据支持的内容",
        "review_count": state.get("review_count", 0) + 1,
    }


def route_after_replan(state: MainState) -> str:
    """还有任务且没到轮次上限 → 继续跑子图；否则收尾。"""
    if not state.get("plan"):
        return "收尾"
    if state.get("round", 0) >= MAX_ROUNDS:
        print(f"[主图] 达到最大轮次 {MAX_ROUNDS}，强制收尾")
        return "收尾"
    return "继续"


def route_after_review(state: MainState) -> str:
    """核查通过 → 结束；不通过且还有重写次数 → 带着反馈重写。"""
    if state.get("grounded"):
        return "通过"
    if state.get("review_count", 0) <= MAX_REWRITE:
        return "重写"
    return "通过"


def build_agent(checkpointer=None):
    builder = StateGraph(MainState)
    builder.add_node("plan_tasks", plan_tasks)
    builder.add_node("run_subtask", run_subtask)          # 主图里嵌入子图
    builder.add_node("observe_and_replan", observe_and_replan)
    builder.add_node("write_answer", write_answer)
    builder.add_node("review_answer", review_answer)

    builder.add_edge(START, "plan_tasks")
    builder.add_edge("plan_tasks", "run_subtask")
    builder.add_edge("run_subtask", "observe_and_replan")
    builder.add_conditional_edges(
        "observe_and_replan",
        route_after_replan,
        {"继续": "run_subtask", "收尾": "write_answer"},
    )
    builder.add_edge("write_answer", "review_answer")
    builder.add_conditional_edges(
        "review_answer",
        route_after_review,
        {"通过": END, "重写": "write_answer"},
    )
    return builder.compile(checkpointer=checkpointer)


memory = MemorySaver()
graph = build_agent(checkpointer=memory)

print("主图节点：")
for name in graph.get_graph().nodes:
    print(" -", name)
print("\n主图边：")
for edge in graph.get_graph().edges:
    print(f" - {edge.source} --{edge.data if edge.conditional else ''}--> {edge.target}")

# %%
if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    print("\n--- 展开子图 ---")
    print(graph.get_graph(xray=True).draw_mermaid())

    os.makedirs("output", exist_ok=True)
    try:
        with open(os.path.join("output", "main_sub_agent.png"), "wb") as file:
            file.write(graph.get_graph(xray=True).draw_mermaid_png())
        print("已保存 output/main_sub_agent.png")
    except Exception as exc:
        print(f"PNG 渲染跳过：{exc}")

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "travel-demo-1"}}
    result = graph.invoke(
        {"user_request": "我下个月想去成都玩 3 天，帮我查天气、算预算、推荐景点"},
        config=config,
    )

    print("\n=== 最终回答 ===")
    print(result.get("final_answer"))
    print("\n=== 工具证据 ===")
    for item in result.get("observations", []):
        print(" -", item)

    print("\n=== plan 覆写轨迹（从新到旧）===")
    for snapshot in graph.get_state_history(config):
        plan = snapshot.values.get("plan")
        if plan is not None:
            print(f"next={str(snapshot.next):<24} plan={plan}")
