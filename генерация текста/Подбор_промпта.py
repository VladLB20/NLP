import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def generate(model, tok, text,
             do_sample=True, max_length=100, repetition_penalty=5.0,
             top_k=5, top_p=0.95, temperature=1,
             num_beams=1, no_repeat_ngram_size=3):
    input_ids = tok.encode(text, return_tensors="pt").to(model.device)
    out = model.generate(
        input_ids,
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
    return list(map(tok.decode, out))


name = "ai-forever/rugpt3large_based_on_gpt2"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name).to(device)
model.eval()

prompts = [
    "Студенческий дневник. Декабрь. Скоро экзамены, а я ничего не выучил. Завтра начинается",
    "Из дневника студента: завтра начинаются экзамены. Каждый раз, когда приближается конец семестра, я думаю об одном и том же. Скоро начнётся",
    "Два раза в год в жизни каждого студента наступает самый страшный период. Этот период называется",
    "Студенческая жизнь прекрасна, но два раза в год наступает время зачётов и экзаменов. Скоро начнётся",
    "До конца учебного семестра осталась одна неделя. Студенты в панике, никто не готов к экзаменам. Впереди",
    "Самое страшное время в жизни студента наступает зимой и летом. Как только заканчиваются лекции, начинается"
]

print("Устройство:", device)

for text in prompts:
    for seed in range(42, 52):
        torch.manual_seed(seed)
        result = generate(model, tok, text, max_length=250,
                          repetition_penalty=1.2, top_k=50,
                          top_p=0.95, temperature=0.9)

        print("\nПромпт:", text)
        print("Seed:", seed)
        print(result[0], flush=True)

        if re.search(r"\bсессия\b.*?\bужас\b", result[0], re.DOTALL):
            print("Оба слова найдены в нужном порядке!")
            raise SystemExit

print("Подходящий результат не найден.")
