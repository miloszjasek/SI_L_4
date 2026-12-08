from transformers import AutoModelForCausalLM, AutoTokenizer

LLM_PATH = "llm"
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 256


def load_llm(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path)
    return tokenizer, model


def generate_answer(prompt, tokenizer, model, temperature=TEMPERATURE):
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=temperature,
    )
    answer_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(answer_tokens, skip_special_tokens=True)


def main():
    tokenizer, model = load_llm(LLM_PATH)

    while True:
        print("type \"exit\" to close")
        prompt = input("Prompt: ")
        if prompt.lower() == "exit":
            break
        print("Answer:", generate_answer(prompt, tokenizer, model))


if __name__ == "__main__":
    main()