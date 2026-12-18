from huggingface_hub import hf_hub_download, try_to_load_from_cache


MODEL_REPO = "BAAI/bge-visualized"
MODEL_FILENAME = "Visualized_base_en_v1.5.pth"


def download_visualized_bge_model() -> str:
    """返回本地权重路径，缺失时下载到 Hugging Face 缓存。"""
    cached_path = try_to_load_from_cache(MODEL_REPO, MODEL_FILENAME)
    if isinstance(cached_path, str):
        return cached_path

    return hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME)


if __name__ == "__main__":
    model_path = download_visualized_bge_model()
    print(f"✅ 模型准备就绪: {model_path}")
