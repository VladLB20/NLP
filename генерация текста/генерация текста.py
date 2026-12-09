
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def load_tokenizer_and_model(model_name_or_path):
    return GPT2Tokenizer.from_pretrained(model_name_or_path), GPT2LMHeadModel.from_pretrained(model_name_or_path)


def generate(model, tok, text,
             do_sample=True, max_length=100, repetition_penalty=5.0,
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

text = "Самый страшный кошмар студента — это зимняя"

np.random.seed(48)
torch.manual_seed(48)

result = generate(model, tok, text, max_length=400,
                  repetition_penalty=1.2, top_k=50,
                  top_p=0.95, temperature=0.9)

print(result[0])
