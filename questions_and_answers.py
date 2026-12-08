from skrypt_1 import LLM_PATH, generate_answer, load_llm
from skrypt_2 import (
    EMBEDDING_MODEL_PATH,
    RAG_DB_PATH,
    load_embedding_model,
    vectorize_text,
)
from skrypt_3 import find_top_k, load_rag_db
from skrypt_4 import build_prompt


def compare_answers(question_file, rag_db_path=RAG_DB_PATH):
    llm_tokenizer, llm = load_llm(LLM_PATH)
    embedding_tokenizer, embedding_model = load_embedding_model(EMBEDDING_MODEL_PATH)
    records = load_rag_db(rag_db_path)

    with open(question_file, "r", encoding="utf-8") as file:
        for row in file:
            question, answer = row.strip().split("; ")
            question_vector = vectorize_text(question, embedding_tokenizer, embedding_model)
            context_chunks = [text for _, text in find_top_k(question_vector, records)]
            prompt = build_prompt(question, context_chunks)
            print(f"Pytanie: {question}")
            print("\nOdpowiedz:", generate_answer(prompt, llm_tokenizer, llm))
            print(f"\nPoprawna odpowiedz: {answer}")
            print("-" * 20)


if __name__ == "__main__":
    compare_answers("questions_1.txt")