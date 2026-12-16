

## 一、RAG 基础概念

### 1.1 什么是 RAG

**RAG（Retrieval-Augmented Generation，检索增强生成）** 是一种把信息检索系统与生成式大语言模型结合起来的 AI 框架：

- 先从外部知识库检索相关信息；
- 再把检索结果作为提示（Prompt）的一部分输入给 LLM；
- 最终由 LLM 生成更准确、更丰富、更有依据的回答。

该方案由 Facebook AI Research（FAIR）于 2020 年提出，现已成为大模型应用的主流范式。

### 1.2 为什么需要 RAG：LLM 的三个问题

| 问题 | 说明 | RAG 的缓解方式 |
| --- | --- | --- |
| **知识截止** | 模型知识停留在训练数据截止时点，无法回答新信息 | 连接外部知识库，实时获取最新信息 |
| **幻觉** | 模型“自信地”编造错误内容 | 答案基于检索到的真实文本，有据可依 |
| **数据安全** | 敏感数据直接训练有泄露风险 | 数据留在外部知识库，按需检索而非写进模型 |

此外，相比传统知识库问答（KBQA），RAG 不仅能查结构化知识库，也能处理非结构化的自然语言文本，检索方式更灵活。

### 1.3 如何理解「检索、增强、生成」

关键要分清主语：是知识库中检索到的内容，增强了 LLM 的 prompt，由 LLM 拿着增强后的 prompt 生成答案。

- **检索（Retrieval）**：从预先建好的知识库中，找与问题相关的信息片段（chunk），为生成提供上下文和知识支撑。
- **增强（Augmentation）**：把检索结果作为上下文拼进 prompt，让模型结合外部知识回答。
- **生成（Generation）**：LLM 结合原始问题与检索上下文，生成最终回答。

一句话：RAG 摆脱了模型的知识限制，整合外部数据，用检索到的信息增强模型的生成能力。

### 1.4 RAG 工作流程

把用户查询与索引知识融合，再由 LLM 生成答案。一个常用类比是开卷考试：先让 LLM“翻书”，再回答问题。

### 1.5 落地时的三个模块

1. **数据准备与知识库构建**
   - 收集数据：文档、网页、数据库等；
   - 数据清洗：去噪、去重、去除无关信息；
   - 知识库构建：切分成 chunk → 用嵌入模型转成向量 → 存入向量数据库（FAISS、Milvus、Chroma 等）。
2. **检索模块设计**
   - 问题向量化（与建库用同一个嵌入模型）；
   - 相似度检索（如余弦相似度）；
   - 结果排序，选出最相关的片段。
3. **生成模块设计**
   - 上下文融合：检索片段 + 原始问题；
   - LLM 生成：基于增强后的上下文作答。

---

## 二、基于 LangChain 搭建 RAG 系统

### 2.1 组件总览

| 组件 | 职责 | 常用工具 |
| --- | --- | --- |
| 文档加载器 | 从各种来源读取文档 | `PyMuPDFLoader`、`UnstructuredWordDocumentLoader` |
| 文档转换器 | 清洗、分割文档 | `RecursiveCharacterTextSplitter` 等 |
| 文本嵌入模型 | 文本 → 浮点数向量 | `OllamaEmbeddings`、`DashScopeEmbeddings` |
| 向量存储 | 存储并检索向量 | `Chroma`、`Milvus` |
| 检索器 | 按查询取回相关文档 | `vectorstore.as_retriever()` |

LangChain 提供约 100 多种文档加载器。

### 2.2 文档加载

#### PDF：PyMuPDFLoader

PDF 解析器中速度最快的一种，结果包含 PDF 及页面级元数据，每页返回一个 Document。

```python
from langchain_community.document_loaders import PyMuPDFLoader

pdf_loader = PyMuPDFLoader("car_info.pdf")
pdf_pages = pdf_loader.load()   # List[Document]，长度 = 页数
```

每个元素是 `langchain_core.documents.base.Document`，有两个核心属性：

- `page_content`：文档内容；
- `metadata`：描述性数据（如 source、page 等）。

#### Word：UnstructuredWordDocumentLoader / UnstructuredLoader

```python
from langchain_unstructured import UnstructuredLoader

loader = UnstructuredLoader("./峨眉山讲解词.docx", mode="elements")
docs = loader.load()
```

三种 mode：

| mode | 粒度 | 适用场景 |
| --- | --- | --- |
| `single` | 整个文档 | 文档较短、需整体处理 |
| `elements` | 段落/标题/列表等元素 | 需要精细结构化解析、保留语义边界 |
| `paged` | 按页 | 需要按页面区分内容 |

`elements` 模式下 metadata 会带 `category`（Title、NarrativeText、ListItem、Table、Header、Footer 等），可据此过滤无用元素：

```python
SKIP_CATEGORIES = {"Header", "Footer", "PageNumber"}
filtered = [d for d in docs if d.metadata.get("category") not in SKIP_CATEGORIES]
```

注意：`UncategorizedText` 不要轻易丢，它常包含有效正文。

#### 加载器的选择思路

不同格式选不同 loader：PDF 用 PyMuPDF，Word 用 Unstructured 保留结构；需要元数据（页码、标题层级）时优先选保留结构的加载器，为后续过滤和引用打基础。

### 2.3 数据清洗

目标：知识库数据尽量有序、优质、精简，删除低质量或干扰理解的文本。常见清洗对象：HTML、URL、邮箱、电话、异常字符、异常换行。

#### 方式一：正则（针对 PDF 排版折行）

```python
def clean_pdf_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 合并汉字之间的排版折行
    text = re.sub(r"(?<=[一-鿿])\n(?=[一-鿿])", "", text)
    # 合并标点后的折行
    text = re.sub(r"(?<=[，。；：！？、）」』])\n(?=[一-鿿])", "", text)
    # 多个空行压成段落分隔
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
```

要点：清洗应在分割之前做，按文档逐条处理并保留 metadata。

#### 方式二：jionlp

中文场景的“一键清洗”：

```python
import jionlp as jio

jio.clean_text(text)          # HTML、URL、邮箱、电话、异常字符
jio.remove_phone_number(text) # 单独删电话
jio.remove_email(text)
jio.remove_url(text)
jio.split_sentence(text)      # 中文分句，对 chunk 很有用
```

#### 方式三：clean-text

```python
from cleantext import clean

cleaned = clean(text, fix_unicode=True, to_ascii=False, no_urls=True,
                no_emails=True, no_phone_numbers=True, no_line_breaks=False)
```

注意 `to_ascii=False` 保留中文、`no_line_breaks=False` 保留换行；可在清洗后按长度（如 >20 字符）过滤掉空壳文档。

### 2.4 文本分割（Chunking）

#### 为什么切

单个文档长度常超过模型上下文；且检索以 chunk 为基本单位（每次召回 k 个 chunk）。切分后每个 chunk 单独向量化入库。

#### 两个核心参数

- `chunk_size`：每块包含的字符或 Token 数量；
- `chunk_overlap`：相邻块共享的字符数，用于保持上下文连贯，避免语义在切口处断裂。经验值：overlap 取 chunk_size 的 20%~30%。

#### 切分粒度的影响

- 粒度过大：检索不精准，噪声多；
- 粒度过小：信息不完整；
- 答案可能横跨两个片段——这是 overlap 存在的原因。

#### 常用分割器

| 分割器 | 特点 |
| --- | --- |
| `RecursiveCharacterTextSplitter` | **推荐**。按分隔符优先级递归切分，尽量保留语义完整 |
| `CharacterTextSplitter` | 按指定字符切 |
| `MarkdownHeaderTextSplitter` | 按 Markdown 标题层级切，并把标题写入 metadata |
| `TokenTextSplitter` | 按 token 数直接切 |
| `SentenceTransformersTokenTextSplitter` | 按 token 切 |
| `Language` | 按编程语言语法切 |
| `NLTKTextSplitter` / `SpacyTextSplitter` | 按句子切 |

#### RecursiveCharacterTextSplitter 参数

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],  # 优先级从高到低
    chunk_size=500,
    chunk_overlap=70,
    length_function=len,
    is_separator_regex=True,   # 分隔符含正则时必须开启
)
chunks = splitter.split_documents(docs)
```

| 参数 | 含义 |
| --- | --- |
| `separators` | 分隔符列表，按优先级依次尝试；`""` 是兜底按字符切 |
| `chunk_size` | 每块最大长度 |
| `chunk_overlap` | 相邻块重叠长度 |
| `length_function` | 长度计算方式（`len` 按字符；也可换成 token 计数） |
| `is_separator_regex` | 分隔符是否按正则解析 |
| `keep_separator` | 是否在结果中保留分隔符 |
| `add_start_index` | 是否在 metadata 记录块在原文中的起始位置 |

#### Token 计数的两种写法

```python
# 先按语义分隔符递归切，再用 token 计数约束（可读性更好）
token_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base", chunk_size=200, chunk_overlap=50
)

# 直接按 token 数切
pure_token_splitter = TokenTextSplitter(
    encoding_name="cl100k_base", chunk_size=200, chunk_overlap=50
)
```

#### 按 Markdown 标题切

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

headers_to_split_on = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
splits = md_splitter.split_text(markdown_document)
# 每个块的 metadata 会自动带上所属标题，方便溯源与过滤
```

#### 块级过滤

切完后过滤掉过短的块（如 `len(c.page_content.strip()) > 30`），避免噪声入库。

### 2.5 文本词嵌入（Embedding）

把文本变成浮点数向量，是“语义相似度检索”的基础。

```python
from langchain_ollama import OllamaEmbeddings

embedding_model = OllamaEmbeddings(model="qwen3-embedding:0.6b")

vec = embedding_model.embed_query("这是一个测试文本。")          # 单条查询
vecs = embedding_model.embed_documents(["文本1", "文本2"])     # 批量文档
```

也可用云服务：`DashScopeEmbeddings(model="text-embedding-v3")`。

要点：

- 建库和查询必须使用同一个嵌入模型，否则向量空间不一致；
- 查询用 `embed_query`，入库用 `embed_documents`；
- 向量模型的选择直接影响检索质量（另有多篇选型参考文章）。

### 2.6 向量数据库：Chroma

向量数据库是专门存储和查询向量的中间件，能处理文本、图像、音频等非结构化数据的向量表示。

存储结构示例：

```json
{
  "id": "doc_001",
  "vector": [0.123, -0.456, 0.789, ...],
  "metadata": {
    "text": "原始文档内容",
    "source": "file.txt",
    "timestamp": "2025-11-26"
  }
}
```

#### ChromaDB 特点

轻量级、API 简单、支持元数据过滤与相似度搜索、可与 LangChain/LlamaIndex 集成、Python/JS SDK、Apache 2.0 开源。

#### 两种运行方式

```python
import chromadb

# 本地持久化
client = chromadb.PersistentClient(path="./testdb")
# 远端服务（先启动：chroma run）
client = chromadb.HttpClient(host="localhost", port=8000)
```

Collection 是向量库中的容器（类比关系型数据库的表）：

```python
collection = client.get_or_create_collection(name="test_01")
collection.add(documents=["小明喜欢吃苹果", ...], ids=["id0", "id1", ...])
res = collection.query(query_texts=["谁是老师"], n_results=5)
```

原生 `chromadb` 的 `query_texts` 会用它自带的默认嵌入函数；如果用 LangChain 自建了嵌入模型，建议统一走 LangChain 的 Chroma 封装。

#### LangChain 封装：写入与检索

```python
from langchain_community.vectorstores import Chroma

# 从纯文本建库
db = Chroma.from_texts(
    texts=datas, embedding=embedding_model,
    collection_name="text_data",
    persist_directory="./test_data/chroma_db",
)

# 从 Document 建库
db = Chroma.from_documents(
    documents=chunks, embedding=embedding_model,
    collection_name="car_info",
    persist_directory="./test_data/chroma_db",
)

results = db.similarity_search_with_score("谁是老师", k=1)
# 返回 [(Document, score), ...]
```

#### 重新加载与追加

```python
db = Chroma(persist_directory="./test_data/chroma_db",
            collection_name="car_info",
            embedding_function=embedding_model)
db.add_documents(chunks)   # 追加，不要整页直接入库，先切分
```

要点：

- 只要目录里已有数据，传入同样的 `persist_directory + collection_name` 就是“加载”而非重建；
- 追加时嵌入模型必须与原库一致，否则新旧向量不可比。

### 2.7 检索器与相似度计算

#### 余弦相似度

```python
import numpy as np
from numpy import dot
from numpy.linalg import norm

def cos_sim(a, b):
    """余弦相似度——越大越相似"""
    return dot(a, b) / (norm(a) * norm(b))
```

手写余弦相似度可以直观感受“查询向量与候选文档向量谁更接近”。笔记中还演示了跨语言检索：用 “global conflicts” 也能召回中文的“国际争端”相关新闻，说明嵌入模型的语义/跨语言能力。

#### 向量库 → 检索器

```python
vectordb = Chroma(
    persist_directory="./test_data/chroma_db",
    collection_name="car_info",
    embedding_function=embedding_model,
)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke("你的查询问题")
```

#### 检索器 → 工具（给 Agent 用）

```python
from langchain_core.tools.retriever import create_retriever_tool

retriever_tool = create_retriever_tool(
    retriever,
    name="info_retriever",
    description="搜索并返回领克汽车相关信息。",  # Agent 依据描述决定何时调用
)
```

`description` 直接影响 Agent 的工具选择，要写清“查什么领域、返回什么”。

### 2.8 RAG 常见问题

1. **切片很粗暴** —— 固定长度切分破坏语义边界；→ 用递归/语义切分、标题切分、overlap 改善。
2. **检索不精准** —— 单一向量检索对关键词、专有名词不敏感；→ 混合检索、多查询、重排序。
3. **没有大局观** —— 只召回局部 chunk，缺少全局/多跳信息；→ 多路召回、上下文扩展、查询分解。

---

## 三、检索增强进阶

### 3.1 Milvus 向量数据库

#### 部署

```bash
# standalone（GPU 版 compose 文件按官方仓库下载）
docker compose -f milvus-standalone-docker-compose-gpu.yml up -d
```

可视化工具 Attu：

```bash
docker run -d --name attu -p 3000:3000 \
  -e MILVUS_URL=host.docker.internal:19530 zilliz/attu:v2.5
docker start attu
# 访问 http://127.0.0.1:3000
```

#### 客户端

```python
from pymilvus import MilvusClient

client = MilvusClient(uri="http://192.168.2.61:19530")
print(client.get_server_version())
client.close()
```

安装注意：`pymilvus==2.5.10` 与 `setuptools==80.10.2`；测试可用 `pymilvus[milvus_lite]`，企业环境用 Docker 部署。

#### LangChain + Milvus 写入

```python
from langchain_milvus import Milvus

vector = Milvus.from_documents(
    documents=split_docs,
    embedding=embeddings,
    connection_args={"uri": "http://192.168.2.147:19530"},
    collection_name="car_info_collection",
)

vector.similarity_search("领克汽车车顶行李架最大载荷是多少?")
```

也支持本地文件模式：`connection_args={"uri": ".../milvus.db"}`。

#### 检索器 + Agent

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

retriever = vector.as_retriever(search_kwargs={"k": 2})
retriever_tool = create_retriever_tool(retriever, name="info_retriever",
                                       description="搜索并返回领克汽车相关信息。")

agent_executor = create_agent(llm, [retriever_tool], checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "abc123"}}
for s in agent_executor.stream({"messages": [("human", query)]},
                               config=config, stream_mode="updates"):
    print(s)
```

Agent 会在需要时自动调用检索工具，并用 MemorySaver 按 `thread_id` 保存多轮记忆。

### 3.2 语义分块：SemanticChunker

不再按固定长度切，而是按语义断裂点切：相邻句子 embedding 的余弦距离越大，说明话题跳转越明显，越可能是分块边界。

```python
from langchain_experimental.text_splitter import SemanticChunker

text_splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95,  # 距离超过第 95 百分位的点才切
)
docs = text_splitter.split_documents(loader.load())
```

理解百分位阈值：

- 先把文本切成句子，逐对计算相邻句子的余弦距离；
- 例如距离数组 `[0.05, 0.72, 0.08, 0.65]`，取第 95 百分位值为阈值；
- 阈值越高 → 切点越少（只切最不相关的位置）；阈值越低 → 切得越碎。

适合内容主题切换明显的长文档，但会额外消耗 embedding 调用。

### 3.3 多路召回（Multi-path Retrieval）

目的：扩充候选集，让后续融合/重排序有更多好候选。分类框架：

```
├── 基于检索器的多路召回
│   ├── 稠密检索（Dense / 向量检索）
│   ├── 稀疏检索（Sparse / BM25 / 关键词）
│   └── 混合检索（Hybrid：不同嵌入模型或不同索引组合）
├── 基于查询变换的多路召回
│   ├── 查询扩展（Query Expansion）
│   ├── 查询重写（Query Rewriting）
│   ├── 多查询生成（Multi-Query Generation）
│   └── 查询分解（Query Decomposition）
└── 基于数据源的多路召回
    ├── 不同知识库 / 不同领域文档
    ├── 不同时间分片数据
    └── 不同数据模态或结构
```

#### BM25 检索（稀疏、关键词）

BM25 基于词频与逆文档频率，对关键词/专有名词匹配很有效，与向量检索互补。中文需要先分词：

```python
from langchain_community.retrievers import BM25Retriever
import jieba

def chinese_tokenizer(text: str):
    return [w for w in jieba.cut(text) if w.strip()]

bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=chinese_tokenizer)
result = bm25_retriever.invoke("车顶行李架?")
```

#### Milvus 混合检索（稠密 + 稀疏）

Milvus 内置 BM25 函数，可以一次写入 dense（embedding）和 sparse（BM25 词项权重）两个向量字段：

```python
from langchain_milvus import BM25BuiltInFunction, Milvus

vectorstore = Milvus.from_documents(
    documents=chunks,
    embedding=embeddings,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri": "http://192.168.1.105:19530"},
    collection_name="car_info",
    consistency_level="Session",
    drop_old=False,   # 追加写入
)
```

一致性级别：`Session`（同会话写完可立刻读到，适合实验）、`Strong`（所有人立即可见，更慢更耗）、`Bounded`（折中）。

用原生客户端查询稀疏路结果：

```python
client.search(
    collection_name="car_info",
    data=["领克汽车"],
    anns_field="sparse",
    search_params={"metric_type": "BM25"},
    limit=3,
    output_fields=["text"],
)
```

#### 融合排序一：weighted（加权融合）

```python
retriever = vectorstore.as_retriever(search_kwargs={
    "k": 2,
    "fetch_k": 20,
    "ranker_type": "weighted",
    "ranker_params": {"weights": [0.6, 0.4]},  # dense=0.6, sparse=0.4
})
```

**缺陷**：若某文档只被 BM25 召回、向量路没召回，向量分数补 0：

```
最终分 = 0.6 × 0 + 0.4 × BM25分 = 0.4 × BM25分
```

该文档直接损失 60% 权重，很可能被挤出 top-k，即使语义上相关。加权融合对“单路召回”的文档不公平。

#### 融合排序二：RRF（Reciprocal Rank Fusion）

**只看排名，不看原始分数**，用 `1/(k + rank)` 把多路贡献相加：

| 排名 | `1/rank` | `1/(60+rank)` |
| --- | --- | --- |
| 1 | 1.0 | 0.016 |
| 2 | 0.5 | 0.016 |
| 10 | 0.1 | 0.014 |
| 60 | — | 0.008 |

- 直接用 `1/rank` 时第 1 名和第 2 名差距过大（1.0 vs 0.5），不公平；
- 加平滑常数 `k=60` 后，名次间差距变缓，Top-60 都有价值，之后才明显衰减；
- 无需调参、即插即用，是混合检索的常用默认融合方式。

```python
retriever = vectorstore.as_retriever(search_kwargs={
    "k": 2,
    "fetch_k": 20,                     # 融合前每路各召回多少候选
    "ranker_type": "rrf",
    "ranker_params": {"k": 60},
})
```

注意区分两个 k：`fetch_k` 是每路预召回数量，`ranker_params.k` 是 RRF 的平滑常数。

#### 查询变换：MultiQueryRetriever

让 LLM 把一个问题改写成多个不同角度的相似问题，分别检索后合并去重，提升召回覆盖率：

```python
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate

CUSTOM_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""你是一个专业的问题改写助手。请为下面的问题生成4个不同的改写版本，
每个版本应该：从不同角度表达相同的意图；使用不同的关键词和表达方式；保持核心含义。
每个问题单独一行，不要编号。

原始问题: {question}

改写后的问题:""",
)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm,          # 通常生成 3~5 个相似问题
    prompt=CUSTOM_PROMPT,
)
```

#### 重排序（Rerank）

召回阶段追求“快而全”，重排序阶段用 Cross-Encoder 精算“问题-文档”相关性，取最相关的 top_n：

```python
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import ContextualCompressionRetriever

model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-large")
# 也可用 Qwen/Qwen3-Reranker-0.6B，国内可先设 HF_ENDPOINT=https://hf-mirror.com

compressor = CrossEncoderReranker(model=model, top_n=3)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=multi_query_retriever,
)

docs = compression_retriever.invoke("领克汽车车顶行李架的最大载重是多少")
```

结构理解：

```
基础检索器（BM25 / 向量 / 混合 / 多查询）
        ↓ 召回较多候选
CrossEncoderReranker（逐对精算相关性）
        ↓ 截取 top_n
ContextualCompressionRetriever（把压缩/重排包装成检索器）
```

重排后的检索器同样可以再包成工具 `create_retriever_tool` 给 Agent 使用。

#### LangChain 端到端示例：混合检索 + 多查询 + 重排

`LangChainRAGSystem` 类把上述策略组装在一起：

| 组件 | 配置 |
| --- | --- |
| 分块 | `SemanticChunker(percentile, amount=90)` |
| BM25 检索器 | `k=10` |
| 向量检索器 | `Chroma`，`k=10` |
| 混合检索器 | `EnsembleRetriever(weights=[0.4, 0.6])` |
| 多查询检索器 | 在 ensemble 之上做查询改写 |
| 重排序 | `CrossEncoderReranker(top_n=3)` 包在 multi-query 外层 |

```python
from langchain_classic.retrievers import EnsembleRetriever

ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6],   # BM25 0.4，向量 0.6
)
```

该类还提供按类型选择检索器（`bm25` / `vector` / `ensemble` / `multi_query`），便于对比不同策略的效果。

召回数量的控制：应放在底层 `vector_retriever` / `bm25_retriever` 的 `k` 上；`EnsembleRetriever` 本身不直接控制最终返回数量。

### 3.4 完整进阶链路小结

```
文档 → PyMuPDFLoader → 清洗 → SemanticChunker/递归切分
     → Ollama qwen3-embedding → Milvus(dense + sparse)
用户问题
  → MultiQuery 改写 → 混合检索(BM25 + Dense, RRF 融合, fetch_k=20/50)
  → CrossEncoder 重排序(top_n=3)
  → 拼接上下文 → ChatOllama 生成答案
```

---

## 四、RAG 效果评估

### 4.1 RAGAS 四大核心指标（基于 LLM 评判）

| 指标 | 核心作用 | 原理 / 公式 |
| --- | --- | --- |
| **Faithfulness（忠实度）** | 防幻觉，确保答案有据可依 | 把答案拆成独立陈述，逐条检查能否被检索上下文支持；`被支持陈述数 / 总陈述数` |
| **Answer Relevancy（答案相关性）** | 确保答案直接回答问题、不跑题 | 让 LLM 根据答案反向生成问题，计算其与原问题的 embedding 余弦相似度 |
| **Context Precision（上下文精确度）** | 评估检索结果的排序质量 | 检查各位置上下文是否相关，相关的应排在前面（类似 Precision@K） |
| **Context Recall（上下文召回率）** | 评估是否找全了所需信息 | 需要 ground truth；`可归因陈述数 / 标准答案总陈述数` |

示例理解：

- 忠实度：答案中两个陈述都能由上下文支持 → 1.0；
- 上下文召回：标准答案 3 个信息点，检索上下文只覆盖 2 个 → 2/3 ≈ 0.67。

### 4.2 RAGAS 实战要点

```python
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall, Faithfulness

# 用 Ollama 的 OpenAI 兼容接口创建评委
judge = llm_factory(
    "qwen3.5:9b",
    client=AsyncOpenAI(base_url="http://.../v1", api_key="ollama"),
    extra_body={"reasoning_effort": "none"},  # 关闭思考，否则占满 token 收不到完整 JSON
    max_tokens=8192,
)
faithfulness = Faithfulness(llm=judge)
context_recall = ContextRecall(llm=judge)
```

关键注意事项（踩坑记录）：

1. 0.4 的指标只接受 `llm_factory` 创建的评委，不能直接传 `ChatOllama`；
2. Ollama 的 `/v1` 接口不认 `think:false`，要用 `reasoning_effort="none"` 关闭思考；
3. 思考过程会占满默认 token 预算，导致 Instructor 收不到完整 JSON —— 务必加大 `max_tokens`；
4. 评分为 `nan` 表示评委没给出分类，统计平均分时应剔除；
5. ragas 0.4.3 导入时可能引用 langchain-community 已移除的 Vertex 类，可用空类补丁绕过（评测用不到）。

评估流程：

```python
retrieved_docs = retriever.invoke(question)
contexts = [doc.page_content for doc in retrieved_docs]
answer = answer_llm.invoke(答题 prompt).content
faith = faithfulness.score(user_input=question, response=answer,
                           retrieved_contexts=contexts).value
recall = context_recall.score(user_input=question, retrieved_contexts=contexts,
                              reference=ground_truth).value
```

答题 prompt 要明确“上下文没有相关信息就说无法回答”，这本身也是降低幻觉的手段。

### 4.3 用 RAGAS 生成测试集

```python
from ragas.testset import TestsetGenerator

generator = TestsetGenerator.from_langchain(llm=model, embedding_model=embedding_model)
```

问题类型分布（query_distribution）：

| Synthesizer | 占比 | 问题特点 |
| --- | --- | --- |
| `SingleHopSpecificQuerySynthesizer` | 0.5 | 单跳、单事实，通常一块上下文即可回答 |
| `MultiHopAbstractQuerySynthesizer` | 0.3 | 多跳、抽象，需要推理/归纳/对比 |
| `MultiHopSpecificQuerySynthesizer` | 0.2 | 多跳、具体，需跨多个 chunk/实体综合 |

```python
testset = generator.generate_with_langchain_docs(
    documents=docs,             # 未切分的 docs
    testset_size=1,
    query_distribution=query_distribution,
)
# 也可 generate_with_chunks(chunks=chunks, ...)
df = testset.to_pandas()
```

注意参数名：0.4.x 用 `embedding_model`、`testset_size`，不是 `embeddings` / `test_size`。

### 4.4 传统评估指标

| 指标 | 用途 | 说明 |
| --- | --- | --- |
| **Recall（召回率）** | 检索质量 | `检索到的相关文档数 / 所有相关文档数` |
| **ROUGE-1** | 摘要/生成 | unigram 重叠 |
| **ROUGE-2** | 摘要/生成 | bigram 重叠，要求词序 |
| **ROUGE-L** | 摘要/生成 | 基于最长公共子序列（LCS），不要求连续 |
| **BLEU** | 翻译质量 | n-gram 精确率为主 |
| **Perplexity（困惑度）** | 语言模型 | `exp(交叉熵损失)`；模型越确定 PPL 越低 |

ROUGE 每个指标都包含 Precision / Recall / F1 三个维度：

```
Precision = 匹配 n-gram 数 / 生成文本 n-gram 总数
Recall    = 匹配 n-gram 数 / 参考文本 n-gram 总数
F1        = 2 × (P × R) / (P + R)
```

困惑度直觉：候选词概率很集中（“好”0.7）→ PPL ≈ 2~3；概率都很平均 → PPL 100+。

### 4.5 数据标注方法

- **人工标注**：为每个问题标注所有相关文档 `relevant_docs`，再与系统检索结果 `retrieved_docs` 计算召回率。质量高但成本高。
- **池化标注法（pooling）**：把 BM25、向量、混合等多种检索的 Top-5 取并集作为候选池，只标注池内文档，而非全库。这是信息检索评测中的经典做法，大幅降低标注成本。

```python
def calculate_recall(retrieved, relevant):
    tp = len(set(retrieved) & set(relevant))
    return tp / len(relevant) if relevant else 0
```

---

## 五、参数与最佳实践速查

### 关键参数

| 参数 | 经验值 | 说明 |
| --- | --- | --- |
| `chunk_size` | 500 字符（中文短文档可更小） | 依据文档内容与模型上下文窗口调整 |
| `chunk_overlap` | chunk_size 的 20%~30%（如 70） | 防止语义在切口断裂 |
| `k`（检索） | 3~5 | 最终交给 LLM 的文档数 |
| `fetch_k` | 20~50 | 融合/重排前的候选池大小 |
| `RRF k` | 60 | 平滑常数 |
| `weights` | dense 0.6 / sparse 0.4 | 混合检索权重 |
| `top_n`（重排） | 3 | 重排后保留的文档数 |
| `testset_size` | 按需 | RAGAS 生成测试集规模 |
