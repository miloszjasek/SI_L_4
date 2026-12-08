import json

import numpy as np

from script_2 import (
    EMBEDDING_MODEL_PATH,
    RAG_DB_PATH,
    load_embedding_model,
    vectorize_text,
)

TOP_K = 3


def load_rag_db(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def cosine_similarity(vector_a, vector_b):
    return np.dot(vector_a, vector_b) / (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )


def find_top_k(prompt_vector, records, k=TOP_K):
    scores = [
        cosine_similarity(prompt_vector, np.array(record["vector"]))
        for record in records
    ]
    best_indices = np.argsort(scores)[::-1][:k]
    return [(scores[i], records[i]["text"]) for i in best_indices]


def main(rag_db_path=RAG_DB_PATH):
    tokenizer, model = load_embedding_model(EMBEDDING_MODEL_PATH)
    records = load_rag_db(rag_db_path)

    prompt = input("Prompt: ")
    prompt_vector = vectorize_text(prompt, tokenizer, model)

    for score, text in find_top_k(prompt_vector, records):
        print(f"[{score:.3f}] {text}")


if __name__ == "__main__":
    main()