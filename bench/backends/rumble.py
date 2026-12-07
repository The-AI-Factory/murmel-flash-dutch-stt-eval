"""Rumble-2-Flash (a fine-tune of Qwen3-ASR-0.6B: an audio encoder in front of a small language model) through
Hugging Face transformers: bf16 on GPU, language fixed to Dutch, greedy decoding, the model's own default output
options (fillers left out, repeated words kept, numbers as digits). The answer is capped at 14 tokens per second of
audio plus 32, about twice what fast speech needs, so that a clip the model loops on costs seconds, not minutes."""
from __future__ import annotations

OPTIONS = {"filler": False, "verbatim": True, "digits": True}   # the model's defaults


class Backend:
    def __init__(self, model: str, device: str | None = None):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.proc = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForMultimodalLM.from_pretrained(model, dtype=self.dtype).to(self.device).eval()
        self.settings = {"language": "Dutch", "num_beams": 1, "dtype": str(self.dtype), **OPTIONS,
                         "max_new_tokens": "14 per second of audio + 32, at most 2048"}

    def versions(self) -> dict:
        import transformers
        return {"transformers": transformers.__version__}

    def transcribe(self, wave) -> str:
        import torch
        x = self.proc.apply_transcription_request(audio=[wave], language="Dutch", **OPTIONS)
        x = x.to(self.device, dtype=self.dtype)
        cap = int(min(2048, 14 * len(wave) / 16000 + 32))
        with torch.inference_mode():
            out = self.model.generate(**x, max_new_tokens=cap, do_sample=False)
        return self.proc.decode(out[:, x["input_ids"].shape[-1]:], return_format="transcription_only")[0].strip()
