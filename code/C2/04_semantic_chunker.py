import re
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import paired_cosine_distances


def split_semantically(
    document: Document, embeddings: Embeddings, percentile: float = 95
) -> list[Document]:
    """按相邻句子上下文的余弦距离切分文档。"""
    sentences = [
        sentence
        for sentence in re.split(r"(?<=[。！？])\s*|(?<=[.?!])\s+", document.page_content.strip())
        if sentence
    ]
    if len(sentences) <= 1:
        return [document] if sentences else []

    # 为每个句子补上前后各一句，再比较相邻上下文。
    windows = [
        " ".join(sentences[max(index - 1, 0):index + 2])
        for index in range(len(sentences))
    ]
    vectors = np.asarray(embeddings.embed_documents(windows))
    distances = paired_cosine_distances(vectors[:-1], vectors[1:])
    threshold = np.percentile(distances, percentile)
    breakpoints = (np.flatnonzero(distances > threshold) + 1).tolist()
    boundaries = [0, *breakpoints, len(sentences)]

    return [
        Document(page_content=" ".join(sentences[start:end]), metadata=document.metadata.copy())
        for start, end in zip(boundaries, boundaries[1:])
    ]


if __name__ == "__main__":
    file_path = Path(__file__).resolve().parents[2] / "data/C2/txt/蜂医.txt"
    document = Document(
        page_content=file_path.read_text(encoding="utf-8"), metadata={"source": str(file_path)}
    )
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    docs = split_semantically(document, embeddings)

    print(f"文本被切分为 {len(docs)} 个块。\n")
    print("--- 前2个块内容示例 ---")
    for i, chunk in enumerate(docs[:2], start=1):
        print("=" * 60)
        print(f'块 {i} (长度: {len(chunk.page_content)}):\n"{chunk.page_content}"')
