import logging
import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
    Visitor,
)
from langchain_deepseek import ChatDeepSeek

from bilibili_documents import load_video_documents


class ChromaFilterTranslator(Visitor):
    """将自查询检索器生成的结构化条件转换为 Chroma 过滤器。"""

    allowed_comparators = [
        Comparator.EQ, Comparator.NE, Comparator.GT,
        Comparator.GTE, Comparator.LT, Comparator.LTE,
    ]
    allowed_operators = [Operator.AND, Operator.OR]

    def visit_comparison(self, comparison: Comparison) -> dict:
        self._validate_func(comparison.comparator)
        return {comparison.attribute: {f"${comparison.comparator.value}": comparison.value}}

    def visit_operation(self, operation: Operation) -> dict:
        self._validate_func(operation.operator)
        filters = [argument.accept(self) for argument in operation.arguments]
        return filters[0] if len(filters) == 1 else {f"${operation.operator.value}": filters}

    def visit_structured_query(self, query: StructuredQuery) -> tuple[str, dict]:
        if query.filter is None:
            return query.query, {}
        return query.query, {"filter": query.filter.accept(self)}


logging.basicConfig(level=logging.INFO)

# 1. 初始化视频数据
video_urls = [
    "https://www.bilibili.com/video/BV1Bo4y1A7FU", 
    "https://www.bilibili.com/video/BV1ug4y157xA",
    "https://www.bilibili.com/video/BV1yh411V7ge",
]

try:
    bili = load_video_documents(video_urls)
except Exception as e:
    raise SystemExit(f"加载BiliBili视频失败: {e}") from e

if not bili:
    print("没有成功加载任何视频，程序退出")
    exit()

# 2. 创建向量存储
embed_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vectorstore = Chroma.from_documents(bili, embed_model)

# 3. 配置元数据字段信息
metadata_field_info = [
    AttributeInfo(
        name="title",
        description="视频标题（字符串）",
        type="string", 
    ),
    AttributeInfo(
        name="author",
        description="视频作者（字符串）",
        type="string",
    ),
    AttributeInfo(
        name="view_count",
        description="视频观看次数（整数）",
        type="integer",
    ),
    AttributeInfo(
        name="length",
        description="视频长度（整数）",
        type="integer"
    )
]

# 4. 创建自查询检索器
llm = ChatDeepSeek(
    model="deepseek-chat", 
    temperature=0, 
    api_key=os.getenv("DEEPSEEK_API_KEY")
    )

retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents="记录视频标题、作者、观看次数等信息的视频元数据",
    metadata_field_info=metadata_field_info,
    structured_query_translator=ChromaFilterTranslator(),
    enable_limit=True,
    verbose=True
)

# 5. 执行查询示例
queries = [
    "时间最短的视频",
    "时长大于600秒的视频"
]

for query in queries:
    print(f"\n--- 查询: '{query}' ---")
    results = retriever.invoke(query)
    if results:
        for doc in results:
            title = doc.metadata.get('title', '未知标题')
            author = doc.metadata.get('author', '未知作者')
            view_count = doc.metadata.get('view_count', '未知')
            length = doc.metadata.get('length', '未知')
            print(f"标题: {title}")
            print(f"作者: {author}")
            print(f"观看次数: {view_count}")
            print(f"时长: {length}秒")
            print("="*50)
    else:
        print("未找到匹配的视频")
