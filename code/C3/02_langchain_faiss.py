from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# 1. 示例文本和嵌入模型
texts = [
    "张三是法外狂徒",
    "FAISS是一个用于高效相似性搜索和密集向量聚类的库。",
    "LangChain是一个用于开发由语言模型驱动的应用程序的框架。"
]
docs = [Document(page_content=t) for t in texts]
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

# 2. 创建向量存储并保存到本地
vectors = np.asarray(embeddings.embed_documents(texts), dtype=np.float32)
index = faiss.IndexFlatL2(vectors.shape[1])
index.add(vectors)

local_faiss_path = Path("faiss_index_store/native.faiss")
local_faiss_path.parent.mkdir(parents=True, exist_ok=True)
faiss.write_index(index, str(local_faiss_path))

print(f"FAISS index has been saved to {local_faiss_path}")

# 3. 加载索引并执行查询，FAISS 返回原文档列表中的位置
loaded_index = faiss.read_index(str(local_faiss_path))
query = "FAISS是做什么的？"
query_vector = np.asarray([embeddings.embed_query(query)], dtype=np.float32)
_, indices = loaded_index.search(query_vector, 1)

print(f"\n查询: '{query}'")
print("相似度最高的文档:")
for index_position in indices[0]:
    print(f"- {docs[index_position].page_content}")
