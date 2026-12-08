import json
import re
from pathlib import Path

from transformers import AutoModel, AutoTokenizer

EMBEDDING_MODEL_PATH = "embedding_model"
KNOWLEDGE_PATH = "knowledge_1.txt"
RAG_DB_PATH = "rag/rag_db_1.json"
MAX_CHUNK_CHARS = 300

# dodac komentarze
def load_embedding_model(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path)
    return tokenizer, model

#dziwnie dzieli na fragmenty
def split_into_chunks(text, max_chars=MAX_CHUNK_CHARS):
    chunks = []
    for block in re.split(r"\n\s*\n", text.strip()):
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", block):
            if current and len(current) + len(sentence) + 1 > max_chars:
                chunks.append(current)
                current = sentence
            else:
                current = (current + " " + sentence).strip()
        if current:
            chunks.append(current)
    return chunks


def vectorize_text(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1)[0].detach().numpy()


def main(knowledge_path=KNOWLEDGE_PATH, rag_db_path=RAG_DB_PATH):
    tokenizer, model = load_embedding_model(EMBEDDING_MODEL_PATH)

    with open(knowledge_path, encoding="utf-8") as file:
        text = file.read()

    chunks = split_into_chunks(text)
    vectors = [vectorize_text(chunk, tokenizer, model) for chunk in chunks]

    records = [
        {"text": chunk, "vector": vector.tolist()}
        for chunk, vector in zip(chunks, vectors)
    ]
    Path(rag_db_path).parent.mkdir(parents=True, exist_ok=True)
    with open(rag_db_path, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False)
    print(f"Saved {len(records)} records to {rag_db_path}")


if __name__ == "__main__":
    main()