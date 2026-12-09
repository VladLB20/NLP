
import numpy as np
import torch
import re
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def load_tokenizer_and_model(model_name_or_path):
    return GPT2Tokenizer.from_pretrained(model_name_or_path), GPT2LMHeadModel.from_pretrained(model_name_or_path)


def generate(model, tok, text,
             do_sample=True, max_length=400, repetition_penalty=5.0,
             top_k=5, top_p=0.95, temperature=1,
             num_beams=1, no_repeat_ngram_size=3):

    input_ids = tok.encode(text, return_tensors="pt").to(model.device)

    out = model.generate(
        input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_length=max_length,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        num_beams=num_beams,
        no_repeat_ngram_size=no_repeat_ngram_size,
        pad_token_id=tok.eos_token_id
    )

    return tok.batch_decode(out, clean_up_tokenization_spaces=False)


name = "ai-forever/rugpt3large_based_on_gpt2"
tok, model = load_tokenizer_and_model(name)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()
prompts = [
    "Самый страшный кошмар студента — это зимняя",
    "У всех нормальных людей скоро Новый год, а у студентов",
    "В университете закончились лекции и началась зимняя",
    "Кроссворд. Период сдачи экзаменов (6 букв). Сильнейший страх (4 буквы). Ответы:",
    "Студенческий анекдот. — Почему ты боишься декабря? — Потому что начинается",
    "Словарь студента: каникулы — радость, лекции — скука, экзамены — страх, зимняя",
    "Два самых страшных слова для студента в конце семестра:",
    "Опять декабрь, опять бессонные ночи, опять",
    "Студенты со страхом ждут декабря, ведь скоро начнётся",
    "Для школьников декабрь означает каникулы, а для студентов —"
]

for text in prompts:
    for seed in range(42, 62):
        np.random.seed(seed)
        torch.manual_seed(seed)

        result = generate(model, tok, text,
                          max_length=400,
                          repetition_penalty=1.2,
                          top_k=50,
                          top_p=0.95,
                          temperature=0.9)

        print("Промпт:", text)
        print("Seed:", seed)
        print(result[0])

        if re.search(r"\bсессия\b.*?\bужас\b",
                     result[0], re.DOTALL | re.IGNORECASE):
            print("Оба слова найдены!")
            raise SystemExit

print("Подходящий результат не найден.")