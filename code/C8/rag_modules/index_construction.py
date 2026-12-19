"""
索引构建模块
"""

import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import List
from uuid import uuid4

import chromadb
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

logger = logging.getLogger(__name__)
ACTIVE_COLLECTION_FILE = "active_collection.txt"

class IndexConstructionModule:
    """索引构建模块 - 负责向量化和索引构建"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", index_save_path: str = "./vector_index"):
        """
        初始化索引构建模块

        Args:
            model_name: 嵌入模型名称
            index_save_path: 索引保存路径
        """
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = None
        self.vectorstore = None
        self._collection_name = None
        self.setup_embeddings()
    
    def setup_embeddings(self):
        """初始化嵌入模型"""
        logger.info(f"正在初始化嵌入模型: {self.model_name}")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        logger.info("嵌入模型初始化完成")
    
    def build_vector_index(self, chunks: List[Document]) -> Chroma:
        """
        构建向量索引
        
        Args:
            chunks: 文档块列表
            
        Returns:
            Chroma向量存储对象
        """
        logger.info("正在构建Chroma向量索引...")
        
        if not chunks:
            raise ValueError("文档块列表不能为空")
        
        collection_name = f"recipe_rag_{uuid4().hex}"
        self.vectorstore = Chroma.from_documents(
            chunks,
            embedding=self.embeddings,
            collection_name=collection_name,
            collection_metadata={"embedding_model": self.model_name},
            persist_directory=self.index_save_path,
        )
        self._collection_name = collection_name
        
        logger.info(f"向量索引构建完成，包含 {len(chunks)} 个向量")
        return self.vectorstore
    
    def add_documents(self, new_chunks: List[Document]):
        """
        向现有索引添加新文档
        
        Args:
            new_chunks: 新的文档块列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建向量索引")
        
        logger.info(f"正在添加 {len(new_chunks)} 个新文档到索引...")
        self.vectorstore.add_documents(new_chunks)
        logger.info("新文档添加完成")

    def save_index(self):
        """将已写入的 Chroma 集合设为下次启动时加载的索引。"""
        if self._collection_name is None:
            raise ValueError("请先构建向量索引")

        # 原子切换索引，避免加载一个尚未写入完毕的集合指针。
        directory = Path(self.index_save_path)
        pending_collection = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
                pending_collection = Path(handle.name)
                handle.write(self._collection_name)
            pending_collection.replace(directory / ACTIVE_COLLECTION_FILE)
        finally:
            if pending_collection is not None:
                pending_collection.unlink(missing_ok=True)
        logger.info(f"向量索引已保存到: {self.index_save_path}")

    def load_index(self):
        """
        从配置的路径加载向量索引

        Returns:
            加载的向量存储对象，如果加载失败返回None
        """
        if not self.embeddings:
            self.setup_embeddings()

        try:
            active_collection = Path(self.index_save_path) / ACTIVE_COLLECTION_FILE
            collection_name = active_collection.read_text(encoding="utf-8").strip()
            client = chromadb.PersistentClient(path=self.index_save_path)
            collection = client.get_collection(collection_name)
            if (collection.metadata or {}).get("embedding_model") != self.model_name:
                return None
            self.vectorstore = Chroma(
                client=client,
                collection_name=collection_name,
                embedding_function=self.embeddings,
                create_collection_if_not_exists=False,
            )
            self._collection_name = collection_name
            logger.info(f"向量索引已从 {self.index_save_path} 加载")
            return self.vectorstore
        except (FileNotFoundError, NotFoundError):
            return None
        except Exception as e:
            logger.warning(f"加载向量索引失败: {e}，将构建新索引")
            return None
    
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """
        相似度搜索
        
        Args:
            query: 查询文本
            k: 返回结果数量
            
        Returns:
            相似文档列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建或加载向量索引")
        
        return self.vectorstore.similarity_search(query, k=k)
