"""The language model that writes the answer from the retrieved context."""

from __future__ import annotations


class Generator:
    """A Hugging Face sequence-to-sequence model (FLAN-T5 by default).

    Loaded with ``AutoModelForSeq2SeqLM`` rather than ``pipeline("text2text-generation")``:
    that pipeline task was removed in transformers 5, while this works on 4.x and 5.x.
    """

    def __init__(self, model_name: str = "google/flan-t5-base", device: str | None = None, max_input_tokens: int = 512):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()
        self.model_name = model_name
        self.max_input_tokens = max_input_tokens

    def generate(self, prompt: str, max_new_tokens: int = 48) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
