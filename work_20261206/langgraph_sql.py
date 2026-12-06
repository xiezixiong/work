import os
import re
from dataclasses import dataclass
from operator import add
from typing import Annotated, Any, TypedDict

import sqlglot
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.runtime import Runtime

load_dotenv()

API_KEY = os.getenv("QWEN_API_KEY")
BASE_URL = os.getenv("QWEN_BASE_URL")
MODEL_NAME = os.getenv("QWEN_MODEL")
DB_URI = os.getenv("SQL_DB_URI")

MAX_SQL_RETRY = 2      # 多层 SQL 校验失败后，最多重新生成几次
MAX_RESULT_RETRY = 2   # 结果校验失败后，最多重新生成几次
MAX_ROWS = 100         # 单次查询返回行数上限
ENABLE_LLM_REVIEW = True  # L4 语义审查开关（多一次模型调用）


@dataclass
class Context:
    """运行时上下文：调用谁、有什么权限，不写入 state。"""

    user_id: str = "demo"


# 用户 → 可访问的表
USER_PERMISSIONS = {
    "demo": ["employees", "salaries", "titles", "departments", "dept_manager", "dept_emp"],
}


def get_llm() -> ChatOpenAI:
    """每次调用返回一个模型实例"""
    return ChatOpenAI(
        model=MODEL_NAME,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0,
        extra_body={"enable_thinking": False},
    )


_db: SQLDatabase | None = None


def get_db() -> SQLDatabase:
    """懒加载数据库连接，构图/导入时不会连库。"""
    global _db
    if _db is None:
        _db = SQLDatabase.from_uri(DB_URI, sample_rows_in_table_info=2)
    return _db


class SQLState(TypedDict, total=False):
    # 输入
    question: str
    user_id: str

    # 意图 / 权限
    intent_ok: bool
    permission_ok: bool
    reject_reason: str

    # Schema 检索
    selected_tables: list[str]
    schema_text: str
    few_shot_examples: list[dict]

    # SQL 生成 / 校验
    sql: str
    sql_valid: bool
    sql_retry: int
    last_error: str
    checks: Annotated[list[str], add]

    # 执行 / 结果
    explain_plan: str
    rows: list[list]
    execute_error: str
    result_status: str   # ok / empty / abnormal / failed
    result_reason: str
    result_retry: int

    # 输出
    answer: str


class IntentResult(BaseModel):
    """意图/权限校验的结构化输出。"""

    is_data_query: bool = Field(description="问题是否属于数据库查询/取数类问题")
    permission_ok: bool = Field(description="问题涉及的表是否都在用户权限范围内")
    tables: list[str] = Field(default_factory=list, description="问题涉及的表名")
    reason: str = Field(description="判断理由；拒绝时写给用户看的原因")


class SQLDraft(BaseModel):
    """SQL 生成的结构化输出。"""

    sql: str = Field(description="一条可执行的 MySQL SELECT 语句，不要 Markdown 代码块")
    reasoning: str = Field(default="", description="一句话说明查询思路")


class SQLReview(BaseModel):
    """L4 语义审查的结构化输出。"""

    is_correct: bool = Field(description="SQL 是否准确、合理地回答了用户问题")
    issues: list[str] = Field(default_factory=list, description="发现的问题，逐条列出")


TABLE_DESCRIPTIONS = {
    "employees": "员工基本信息表，包含员工ID、姓名、性别、出生日期、入职日期",
    "salaries": "员工薪资记录表，包含员工ID、薪资、薪资起始和结束日期",
    "titles": "员工职位表，包含员工ID、职位名称、职位起始和结束日期",
    "departments": "部门表，包含部门编号和部门名称",
    "dept_manager": "部门经理表，包含员工ID、部门编号、经理任期起止日期",
    "dept_emp": "员工部门关系表，包含员工ID、部门编号、任职起止日期",
}

FEW_SHOT_EXAMPLES = [
    {
        "question": "统计各部门的员工数量",
        "tables": ["employees", "departments", "dept_emp"],
        "sql": "SELECT d.dept_name, COUNT(DISTINCT de.emp_no) AS emp_count\nFROM departments d\nJOIN dept_emp de ON d.dept_no = de.dept_no\nGROUP BY d.dept_name\nLIMIT 10",
    },
    {
        "question": "查询薪资最高的前5名员工",
        "tables": ["employees", "salaries"],
        "sql": "SELECT e.first_name, e.last_name, MAX(s.salary) AS max_salary\nFROM employees e\nJOIN salaries s ON e.emp_no = s.emp_no\nGROUP BY e.emp_no, e.first_name, e.last_name\nORDER BY max_salary DESC\nLIMIT 5",
    },
    {
        "question": "1987年入职的员工有哪些",
        "tables": ["employees"],
        "sql": "SELECT first_name, last_name, hire_date\nFROM employees\nWHERE YEAR(hire_date) = 1987\nLIMIT 10",
    },
    {
        "question": "查询部门经理及其任期",
        "tables": ["employees", "dept_manager", "departments"],
        "sql": "SELECT e.first_name, e.last_name, d.dept_name, dm.from_date, dm.to_date\nFROM dept_manager dm\nJOIN employees e ON dm.emp_no = e.emp_no\nJOIN departments d ON dm.dept_no = d.dept_no\nORDER BY dm.from_date DESC\nLIMIT 10",
    },
]

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://192.168.1.105:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")

_table_vs: Any = None
_few_vs: Any = None


def get_vectorstores():
    """构建/加载两个 Chroma 集合：表描述 + Few-Shot。不可用时抛异常，由调用方降级。"""
    global _table_vs, _few_vs
    if _table_vs is not None:
        return _table_vs, _few_vs

    from langchain_ollama import OllamaEmbeddings
    from langchain_community.vectorstores import Chroma

    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    _table_vs = Chroma(
        collection_name="table_descriptions",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    _few_vs = Chroma(
        collection_name="few_shot_examples",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    if not _table_vs.get(limit=1)["ids"]:
        _table_vs.add_texts(
            texts=list(TABLE_DESCRIPTIONS.values()),
            metadatas=[{"table_name": name} for name in TABLE_DESCRIPTIONS],
        )
    if not _few_vs.get(limit=1)["ids"]:
        _few_vs.add_texts(
            texts=[ex["question"] for ex in FEW_SHOT_EXAMPLES],
            metadatas=[
                {**ex, "tables": ",".join(ex["tables"])}
                for ex in FEW_SHOT_EXAMPLES
            ],
        )
    return _table_vs, _few_vs


def clean_sql(text: str) -> str:
    """去掉 Markdown 代码块、首尾分号和空白。"""
    text = (text or "").strip()
    text = re.sub(r"^```(?:sql)?\s*|```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    return text.rstrip(";").strip()


def rows_to_text(rows: list[list], limit: int = 30) -> str:
    """把二维结果转成便于模型阅读的文本。"""
    if not rows:
        return "(无数据)"
    lines = []
    for row in rows[:limit]:
        lines.append(" | ".join("NULL" if value is None else str(value) for value in row))
    if len(rows) > limit:
        lines.append(f"... 共 {len(rows)} 行")
    return "\n".join(lines)


def parse_sql(sql: str):
    """解析为单条 sqlglot 表达式；失败或非单条时返回 (None, 错误信息)。"""
    if not sql or not sql.strip():
        return None, "SQL 为空"
    try:
        statements = [s for s in sqlglot.parse(sql.rstrip(";"), dialect="mysql") if s is not None]
    except sqlglot.errors.ParseError as exc:
        return None, f"SQL 语法错误: {exc}"
    if len(statements) != 1:
        return None, f"只允许单条 SQL，实际解析到 {len(statements)} 条"
    return statements[0], ""


def user_question(state: SQLState) -> dict:
    """图里的“用户问题”节点：规范化问题并重置重试计数。"""
    return {
        "question": (state.get("question") or "").strip(),
        "sql_retry": 0,
        "result_retry": 0,
        "last_error": "",
        "checks": [],
    }


def intent_permission_check(state: SQLState, runtime: Runtime[Context]) -> dict:
    """意图/权限校验：先让模型判断“是不是取数问题、涉及哪些表”，再用白名单硬校验。"""
    context = getattr(runtime, "context", None)
    user_id = getattr(context, "user_id", None) or state.get("user_id") or "demo"
    allowed = USER_PERMISSIONS.get(user_id, [])
    catalog = "\n".join(f"- {name}: {desc}" for name, desc in TABLE_DESCRIPTIONS.items())

    prompt = f"""你是数据查询平台的入口守卫，负责两件事：
1. 判断用户问题是否属于“查数据库/取数”类问题（闲聊、写操作、与数据无关的问题应拒绝）。
2. 判断问题涉及的数据库表是否都在该用户的可访问范围内。

当前用户：{user_id}
该用户可访问的表：{', '.join(allowed) if allowed else '(无)'}
全部表及描述：
{catalog}

用户问题：{state['question']}

请只依据以上信息判断；表名无法确定时 tables 留空。"""
    try:
        result = get_llm().with_structured_output(IntentResult, method="function_calling").invoke(prompt)
    except Exception as exc:
        # 守卫本身不可用时选择放行，保证主链路可用（生产环境可改为拒绝）
        print(f"[意图/权限校验] 模型不可用，跳过校验: {exc}")
        return {"intent_ok": True, "permission_ok": True, "reject_reason": ""}

    allowed_lower = {name.lower() for name in allowed}
    forbidden = [name for name in result.tables if name.lower() not in allowed_lower]
    permission_ok = result.permission_ok and not forbidden

    if not result.is_data_query:
        return {
            "intent_ok": False,
            "permission_ok": True,
            "reject_reason": result.reason or "这个问题看起来不是数据查询类问题。",
        }
    if not permission_ok:
        reason = (
            f"无权访问表：{', '.join(forbidden)}"
            if forbidden
            else (result.reason or "当前账号没有访问所需表的权限。")
        )
        return {"intent_ok": True, "permission_ok": False, "reject_reason": reason}

    print(f"[意图/权限校验] 通过，涉及表: {result.tables or '(未指定)'}")
    return {"intent_ok": True, "permission_ok": True, "reject_reason": ""}


def schema_search(state: SQLState) -> dict:
    """Schema 检索：向量检索相关表 + Few-Shot，读取 DDL 写入 state。"""
    question = state["question"]
    selected: list[str] = []
    shots: list[dict] = []

    try:
        table_vs, few_vs = get_vectorstores()
        selected = [doc.metadata["table_name"] for doc in table_vs.similarity_search(question, k=3)]
        shots = [doc.metadata for doc in few_vs.similarity_search(question, k=2)]
        print(f"[Schema 检索] 向量检索选表: {selected}")
    except Exception as exc:
        print(f"[Schema 检索] 向量检索不可用，降级: {exc}")

    db = get_db()
    usable = db.get_usable_table_names()
    selected = [name for name in selected if name in usable] or usable
    if not shots:
        shots = FEW_SHOT_EXAMPLES[:2]

    schema_text = db.get_table_info(selected)
    return {
        "selected_tables": selected,
        "few_shot_examples": shots,
        "schema_text": schema_text,
    }


def generate_sql(state: SQLState) -> dict:
    """SQL 生成：结构化输出一条 SELECT，把上一次的错误反馈给模型。"""
    schema_text = state.get("schema_text") or get_db().get_table_info()
    shots = state.get("few_shot_examples") or []
    last_error = (state.get("last_error") or "").strip()

    few_shot_text = ""
    for index, shot in enumerate(shots, 1):
        tables = shot.get("tables") or ""
        tables = ", ".join(tables) if isinstance(tables, list) else tables
        few_shot_text += (
            f"\n### 参考范例 {index}\n"
            f"问题：{shot.get('question', '')}\n"
            f"涉及表：{tables}\n"
            f"SQL：\n{shot.get('sql', '')}\n"
        )

    retry_text = f"\n注意：上一次生成未通过校验，原因如下，请修正：\n{last_error}\n" if last_error else ""

    prompt = f"""你是一位严谨的 MySQL SQL 专家。根据用户问题和表结构，生成一条查询 SQL。
规则：
1. 只能写 SELECT，禁止 INSERT / UPDATE / DELETE / DROP 等任何写操作。
2. 只能使用下面表结构中出现的表名和列名。
3. 不要 SELECT *，只返回问题需要的列。
4. 多表关联时使用明确的表别名。
5. 最多返回 {MAX_ROWS} 行；能聚合就聚合。
{few_shot_text}{retry_text}
可用表结构：
{schema_text}

用户问题：{state['question']}
只返回 SQL 语句本身。"""

    draft = get_llm().with_structured_output(SQLDraft, method="function_calling").invoke(prompt)
    sql = clean_sql(draft.sql)
    print(f"[SQL 生成] {sql}")
    return {"sql": sql}


def validate_sql_layers(state: SQLState) -> dict:
    """多层 SQL 校验：L1 语法 → L2 只读安全 → L3 表绑定/LIMIT → L4 LLM 语义审查。"""
    sql = clean_sql(state.get("sql") or "")
    retry = state.get("sql_retry", 0)
    checks: list[str] = []

    # L1：语法解析
    parsed, error = parse_sql(sql)
    if parsed is None:
        message = f"L1 语法校验失败：{error}"
        return {"sql_valid": False, "last_error": message, "sql_retry": retry + 1, "checks": [message]}
    checks.append("L1 语法校验：通过")

    # L2：只读安全
    if parsed.key.upper() != "SELECT":
        message = f"L2 安全校验失败：只允许 SELECT，实际是 {parsed.key.upper()}"
        return {"sql_valid": False, "last_error": message, "sql_retry": retry + 1, "checks": checks + [message]}
    dangerous_types = (
        sqlglot.exp.Insert,
        sqlglot.exp.Update,
        sqlglot.exp.Delete,
        sqlglot.exp.Drop,
        sqlglot.exp.Create,
        sqlglot.exp.Alter,
        sqlglot.exp.Command,
    )
    dangerous = [node for node in parsed.walk() if isinstance(node, dangerous_types)]
    if dangerous:
        message = f"L2 安全校验失败：检测到写操作 {type(dangerous[0]).__name__}"
        return {"sql_valid": False, "last_error": message, "sql_retry": retry + 1, "checks": checks + [message]}
    checks.append("L2 只读安全：通过")

    # L3：表名绑定 + 自动 LIMIT
    cte_names = {cte.alias_or_name.lower() for cte in parsed.find_all(sqlglot.exp.CTE)}
    referenced = {
        table.name.lower()
        for table in parsed.find_all(sqlglot.exp.Table)
        if table.name
    } - cte_names
    usable = {name.lower() for name in (state.get("selected_tables") or [])}
    unknown = referenced - usable
    if unknown:
        message = (
            f"L3 表名绑定失败：不存在的表 {', '.join(sorted(unknown))}；"
            f"可用表 {', '.join(sorted(usable)) or '(空)'}"
        )
        return {"sql_valid": False, "last_error": message, "sql_retry": retry + 1, "checks": checks + [message]}

    if parsed.args.get("limit") is None and not any(True for _ in parsed.find_all(sqlglot.exp.AggFunc)):
        parsed = parsed.limit(MAX_ROWS)
        checks.append(f"L3 表名绑定：通过；已自动补充 LIMIT {MAX_ROWS}")
    else:
        checks.append("L3 表名绑定：通过")
    sql = parsed.sql(dialect="mysql")

    # L4：LLM 语义审查（问题 ↔ SQL 是否一致）
    if ENABLE_LLM_REVIEW:
        review_prompt = f"""你是 SQL 审核员。判断下面的 SQL 是否准确、合理地回答了用户问题。
只要发现明显的语义错误（查错表、聚合口径错误、条件写反等）就判定不通过；
不要因为写法风格挑刺。

用户问题：{state['question']}
可用表结构：
{state.get('schema_text') or '(略)'}

待审核 SQL：
{sql}"""
        try:
            review = get_llm().with_structured_output(SQLReview, method="function_calling").invoke(review_prompt)
            if not review.is_correct:
                message = "L4 语义审查失败：" + "；".join(review.issues or ["SQL 与问题不一致"])
                return {
                    "sql_valid": False,
                    "sql": sql,
                    "last_error": message,
                    "sql_retry": retry + 1,
                    "checks": checks + [message],
                }
            checks.append("L4 语义审查：通过")
        except Exception as exc:
            checks.append(f"L4 语义审查：跳过（模型不可用：{exc}）")

    return {"sql_valid": True, "sql": sql, "last_error": "", "sql_retry": retry, "checks": checks}


def explain_execute(state: SQLState) -> dict:
    """EXPLAIN + 执行：先试运行，再取数；错误留给“结果校验”节点分类。"""
    db = get_db()
    sql = state["sql"]
    plan_text = ""
    error = ""

    try:
        plan = db.run(f"EXPLAIN {sql}", fetch="all")
        plan_text = rows_to_text(plan, limit=30)
        print("[EXPLAIN + 执行] EXPLAIN 通过")
    except Exception as exc:
        error = f"EXPLAIN 失败：{exc}"
        print(f"[EXPLAIN + 执行] {error}")

    rows: list[list] = []
    if not error:
        try:
            rows = db.run(sql, fetch="all") or []
            print(f"[EXPLAIN + 执行] 查询返回 {len(rows)} 行")
        except Exception as exc:
            error = f"执行失败：{exc}"
            print(f"[EXPLAIN + 执行] {error}")

    return {"explain_plan": plan_text, "rows": rows, "execute_error": error}


def validate_result(state: SQLState) -> dict:
    """结果校验：区分 空 / 异常 / 失败 三种情况。"""
    retry = state.get("result_retry", 0)
    error = state.get("execute_error") or ""
    rows = state.get("rows") or []

    status, reason = "ok", ""
    if error:
        status, reason = "failed", error
    elif not rows:
        status, reason = "empty", "查询执行成功，但结果为空（0 行）"
    else:
        flat = [value for row in rows for value in row]
        if flat and all(value is None for value in flat):
            status, reason = "abnormal", "查询结果全部为 NULL，可能是关联条件或过滤条件有误"
        elif len(rows) > MAX_ROWS:
            status, reason = "abnormal", f"返回行数 {len(rows)} 超过上限 {MAX_ROWS}"

    print(f"[结果校验] {status}" + (f"：{reason}" if reason else "：通过"))
    if status == "ok":
        return {"result_status": "ok", "result_reason": "", "result_retry": retry}
    return {
        "result_status": status,
        "result_reason": reason,
        "result_retry": retry + 1,
        "last_error": reason,
    }


def final_answer(state: SQLState) -> dict:
    """自然语言回答：成功时让模型总结结果；拒绝/放弃时给出说明。"""
    if state.get("answer"):
        return {}

    if not (state.get("intent_ok") and state.get("permission_ok")):
        reason = state.get("reject_reason") or "这个问题不在可查询的数据范围内。"
        return {"answer": f"抱歉，无法处理：{reason}"}

    if state.get("result_status") != "ok":
        reason = state.get("result_reason") or state.get("last_error") or "查询未能得到有效结果。"
        return {
            "answer": (
                f"抱歉，这次没有查到可用结果：{reason}\n\n"
                f"最后一次执行的 SQL：\n{state.get('sql') or '(无)'}"
            )
        }

    prompt = f"""你是数据分析助手。请根据 SQL 查询结果，用简洁的中文回答用户问题。
要求：
- 只依据查询结果，不要编造数据；
- 结果是多行时先概括整体，再给关键示例；
- 不要输出 SQL，除非用户要求。

用户问题：{state['question']}
执行的 SQL：{state['sql']}
查询结果（每行一条，列顺序与 SQL 的 SELECT 一致）：
{rows_to_text(state.get('rows') or [], limit=30)}"""

    try:
        text = get_llm().invoke(prompt).content
    except Exception as exc:
        print(f"[自然语言回答] 模型不可用，返回原始结果: {exc}")
        text = (
            f"查询完成，共 {len(state.get('rows') or [])} 行结果：\n"
            f"{rows_to_text(state.get('rows') or [], limit=20)}"
        )
    return {"answer": text}


def route_after_intent(state: SQLState) -> str:
    """图的入口分支：通过校验才进入 Schema 检索。"""
    if state.get("intent_ok") and state.get("permission_ok"):
        return "继续"
    return "拒绝"


def route_after_sql_check(state: SQLState) -> str:
    """多层 SQL 校验之后：通过 → 执行；失败 → 回 SQL 生成；超过次数 → 放弃。"""
    if state.get("sql_valid"):
        return "通过"
    if state.get("sql_retry", 0) > MAX_SQL_RETRY:
        return "放弃"
    return "失败"


def route_after_result_check(state: SQLState) -> str:
    """结果校验之后：正常 → 回答；空/异常或失败 → 回 SQL 生成；超过次数 → 放弃。"""
    status = state.get("result_status")
    if status == "ok":
        return "正常"
    if state.get("result_retry", 0) > MAX_RESULT_RETRY:
        return "放弃"
    if status == "empty":
        return "空/异常"
    return "失败"


def build_graph(checkpointer=None):
    """按架构图装配 StateGraph。"""
    builder = StateGraph(SQLState, context_schema=Context)

    # ---- 节点（英文名便于渲染与追踪，中文对应见上方映射表）----
    builder.add_node("user_question", user_question)                    # 用户问题
    builder.add_node("intent_permission_check", intent_permission_check)  # 意图/权限校验
    builder.add_node("schema_search", schema_search)                    # Schema 检索
    builder.add_node("generate_sql", generate_sql)                      # SQL 生成
    builder.add_node("validate_sql", validate_sql_layers)               # 多层 SQL 校验
    builder.add_node("explain_execute", explain_execute)                # EXPLAIN + 执行
    builder.add_node("validate_result", validate_result)                # 结果校验
    builder.add_node("final_answer", final_answer)                      # 自然语言回答

    # ---- 边 ----
    builder.add_edge(START, "user_question")
    builder.add_edge("user_question", "intent_permission_check")

    # 意图/权限校验 → Schema 检索（通过）/ 自然语言回答（拒绝，图中省略的兜底分支）
    builder.add_conditional_edges(
        "intent_permission_check",
        route_after_intent,
        {"继续": "schema_search", "拒绝": "final_answer"},
    )

    builder.add_edge("schema_search", "generate_sql")
    builder.add_edge("generate_sql", "validate_sql")

    # 多层 SQL 校验 → EXPLAIN + 执行（通过）/ SQL 生成（失败，图中“失败”回路）
    builder.add_conditional_edges(
        "validate_sql",
        route_after_sql_check,
        {"通过": "explain_execute", "失败": "generate_sql", "放弃": "final_answer"},
    )

    builder.add_edge("explain_execute", "validate_result")

    # 结果校验 → 自然语言回答（正常）/ SQL 生成（空/异常、失败两个回路）
    builder.add_conditional_edges(
        "validate_result",
        route_after_result_check,
        {
            "正常": "final_answer",
            "空/异常": "generate_sql",
            "失败": "generate_sql",
            "放弃": "final_answer",
        },
    )

    builder.add_edge("final_answer", END)
    return builder.compile(checkpointer=checkpointer)


memory = MemorySaver()
graph = build_graph(checkpointer=memory)

print("节点：")
for name in graph.get_graph().nodes:
    print(" -", name)

print("\n边：")
for edge in graph.get_graph().edges:
    label = edge.data if edge.conditional else ""
    print(f" - {edge.source} --{label}--> {edge.target}")


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())

    # 保存图片
    os.makedirs("output", exist_ok=True)
    try:
        png = graph.get_graph().draw_mermaid_png()
        with open(os.path.join("output", "text2sql_graph.png"), "wb") as file:
            file.write(png)
        print("\n已保存 output/text2sql_graph.png")
    except Exception as exc:
        print(f"\nPNG 渲染跳过：{exc}")


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "text2sql-demo-1"}}
    result = graph.invoke(
        {"question": "统计各部门的员工数量", "user_id": "demo"},
        config=config,
        context=Context(user_id="demo"),
    )
    print("\n=== 最终回答 ===")
    print(result.get("answer"))
    print("\n=== 校验记录 ===")
    for item in result.get("checks", []):
        print(" -", item)
