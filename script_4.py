from script_1 import LLM_PATH, generate_answer, load_llm
from script_2 import (
    EMBEDDING_MODEL_PATH,
    RAG_DB_PATH,
    load_embedding_model,
    vectorize_text,
)
from script_3 import find_top_k, load_rag_db


def build_prompt(question, context_chunks):
    context = "\n".join(context_chunks)
    return (
        "Odpowiedz na pytanie, korzystając wyłącznie z poniższego kontekstu.\n\n"
        f"Kontekst:\n{context}\n\n"
        f"Pytanie: {question}"
    )


def main(rag_db_path=RAG_DB_PATH):
    llm_tokenizer, llm = load_llm(LLM_PATH)
    embedding_tokenizer, embedding_model = load_embedding_model(EMBEDDING_MODEL_PATH)
    records = load_rag_db(rag_db_path)

    while True:
        print("type \"exit\" to close")
        question = input("Prompt: ")
        if question.lower() == "exit":
            break

        question_vector = vectorize_text(question, embedding_tokenizer, embedding_model)
        context_chunks = [text for _, text in find_top_k(question_vector, records)]

        prompt = build_prompt(question, context_chunks)
        print("Answer:", generate_answer(prompt, llm_tokenizer, llm))


if __name__ == "__main__":
    main()