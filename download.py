from pathlib import Path

from huggingface_hub import snapshot_download

LLM_ID = "speakleash/Bielik-1.5B-v3.0-Instruct"
LLM_PATH = "llm"

EMBEDDING_ID = "sdadas/st-polish-paraphrase-from-distilroberta"
EMBEDDING_PATH = "embedding_model"

if not Path(LLM_PATH, "config.json").exists():
    snapshot_download(LLM_ID, local_dir=LLM_PATH)

if not Path(EMBEDDING_PATH, "config.json").exists():
    snapshot_download(EMBEDDING_ID, local_dir=EMBEDDING_PATH)