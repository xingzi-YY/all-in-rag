import re

from bilibili_api import sync, video
from langchain_core.documents import Document


def load_video_documents(video_urls: list[str]) -> list[Document]:
    """通过公开视频信息构建用于元数据检索的文档。"""
    documents = []
    for url in video_urls:
        match = re.search(r"/video/(BV[0-9A-Za-z]+|av[0-9]+)(?:[/?#]|$)", url)
        if match is None:
            raise ValueError(f"无法从链接识别视频 ID: {url}")

        video_id = match.group(1)
        if video_id.startswith("BV"):
            entry = video.Video(bvid=video_id)
        else:
            entry = video.Video(aid=int(video_id[2:]))
        info = sync(entry.get_info())
        title = info.get("title", "未知标题")
        documents.append(
            Document(
                page_content=f"{title}\n{info.get('desc', '')}".strip(),
                metadata={
                    "title": title,
                    "author": info.get("owner", {}).get("name", "未知作者"),
                    "source": info.get("bvid", video_id),
                    "view_count": info.get("stat", {}).get("view", 0),
                    "length": info.get("duration", 0),
                },
            )
        )
    return documents
