import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList


class UnixLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, prompt_length):
        self.target_ids = tokenizer.encode(
            " UNIX", add_special_tokens=False
        )
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:

        for row in range(input_ids.shape[0]):
            generated = input_ids[row, self.prompt_length:].tolist()
            length = len(self.target_ids)

            found = False

            for i in range(len(generated) - length + 1):
                if generated[i:i + length] == self.target_ids:
                    found = True
                    break

            if found:
                continue

            matched = 0

            for n in range(1, length):
                if generated[-n:] == self.target_ids[:n]:
                    matched = n

            bonus = min(12.0, 3.0 + 0.25 * len(generated))
            scores[row, self.target_ids[matched]] += bonus + 2.0 * matched

        return scores


class BanWordsLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, banned_words):
        self.banned_sequences = []

        for word in banned_words:
            variants = [
                word,
                word.lower(),
                word.upper(),
                " " + word,
                " " + word.lower(),
                " " + word.upper()
            ]

            for variant in variants:
                ids = tokenizer.encode(
                    variant, add_special_tokens=False
                )
                if ids and ids not in self.banned_sequences:
                    self.banned_sequences.append(ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:

        for row in range(input_ids.shape[0]):
            tokens = input_ids[row].tolist()

            for ids in self.banned_sequences:
                if len(ids) == 1:
                    scores[row, ids[0]] = -float("inf")

                elif tokens[-(len(ids) - 1):] == ids[:-1]:
                    scores[row, ids[-1]] = -float("inf")

        return scores


model_name = "gpt2"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
model.eval()

prompt = "The most popular desktop operating system is"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

banned_words = ["Windows", "Microsoft", "Bill", "Gates",
                "Office", "explorer", "Edge"
                ]

processor = UnixLogitsProcessor(tokenizer, inputs["input_ids"].shape[1])

ban_processor = BanWordsLogitsProcessor(tokenizer, banned_words)

logits_processor = LogitsProcessorList([processor, ban_processor])

torch.manual_seed(42)

outputs = model.generate(
                            **inputs,
                            max_new_tokens=100,
                            do_sample=True,
                            temperature=0.9,
                            logits_processor=logits_processor,
                            pad_token_id=tokenizer.eos_token_id,
                        )

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(generated_text)