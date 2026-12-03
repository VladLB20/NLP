from transformers import BertTokenizer, BertForMaskedLM
from torch.nn import functional as F
import torch

name = "ai-forever/ruBert-base"
tokenizer = BertTokenizer.from_pretrained(name)
model = BertForMaskedLM.from_pretrained(name, return_dict=True)
model.eval()

word1 = input("Первое слово: ").strip()
word2 = input("Второе слово: ").strip()
text = input("Введите предложение: ")

inputs = tokenizer(text, return_tensors="pt")
mask_index = torch.where(inputs["input_ids"][0] == tokenizer.mask_token_id)

if len(mask_index[0]) != 1:
    print("Неподходящее предложение.")
    raise SystemExit

with torch.no_grad():
    output = model(**inputs)

logits = output.logits
softmax = F.softmax(logits, dim=-1)
mask_word = softmax[0, mask_index[0], :]
top = torch.topk(mask_word, 10)

words = []
print("Десять наиболее вероятных вариантов:")
for token in top.indices[0]:
    word = tokenizer.decode([token.item()])
    words.append(word)
    print(word)

if word1 in words and word2 in words:
    print("Оба слова входят в первую десятку.")
else:
    print("Не входят они в первую десятку(.")
