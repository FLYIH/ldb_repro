"""VLM edit-success judge (Qwen2.5-VL-Instruct).  Given the source image, the edited image and the source/target
prompts, returns P(Yes) for: "the edited image shows the intended change, cleanly and realistically".
Asked in two phrasings (Yes-means-success and Yes-means-failure) and averaged, to cancel the model's yes-bias.

Two prompt versions:
  v2 (used when an editing instruction is given, e.g. PIE-Bench editing_instruction or MagicBrush instruction):
     asks whether that instruction was carried out, and says explicitly that "looks the same as Image 1" = No.
  v1 (no instruction): asks whether the caption change src_prompt -> tgt_prompt is shown.
  v1 rates unchanged images as successes on PIE-Bench (source vs itself: 8/20 >= 0.5; n=8 near-no-op edits 7/7),
  because the full target caption already describes most of the unchanged image.  v2: 1/20 and 4/7.
  See docs/IMPLEMENTATION_NOTES.md.
success_vlm = P >= 0.5.  Calibrated in docs/IMPLEMENTATION_NOTES.md.

artifact(src, edit): separate question about Image 2 only (noise / confetti / glitch / garbled), no instruction.
  With the instruction in the prompt, v2 accepts colourful confetti as "a blooming tree" or "robots"; the
  artifact question flags those (0.87-0.98 vs <= 0.07 on clean edits).  success_strict in scripts/judge_vlm.py
  combines both with the dmask no-op check.

max_gpu_gb: if set, keep at most this many GiB of (bf16) weights on the GPU and the rest in CPU RAM (accelerate
offload).  Same weights and dtype; offloaded layers are copied to the GPU when used, so the scores are the same,
only slower.  For shared GPUs with < 17 GB free."""
import torch
from PIL import Image

VLM_ID = "Qwen/Qwen2.5-VL-7B-Instruct"  # 3B was rejected in calibration (IMPLEMENTATION_NOTES.md)


class EditJudge:
    def __init__(self, model_id=VLM_ID, device="cuda", max_gpu_gb=None):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        if max_gpu_gb:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto",
                max_memory={0: f"{max_gpu_gb}GiB", "cpu": "64GiB"}).eval()
            device = "cuda:0"
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=448 * 448)
        tok = self.proc.tokenizer
        self.yes, self.no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
        self.device = device

    @torch.no_grad()
    def _p_yes(self, src, edit, q):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "Image 1 (original):"}, {"type": "image"},
                                             {"type": "text", "text": "Image 2 (edited):"}, {"type": "image"},
                                             {"type": "text", "text": q}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[src, edit], return_tensors="pt").to(self.device)
        lg = self.model(**inp).logits[0, -1].float()
        return float(torch.softmax(lg[[self.yes, self.no]], 0)[0])

    ART_Q = ("Look only at Image 2. Does Image 2 contain visual artifacts such as noise, colorful speckles or confetti, "
             "mosaic or glitch patterns, garbled text, or broken, melted shapes? Answer Yes or No.")

    def artifact(self, src: Image.Image, edit: Image.Image) -> float:
        """P(Yes) that the edited image contains artifacts (two-image layout kept so scores match the calibration)."""
        return self._p_yes(src.convert("RGB").resize((448, 448)), edit.convert("RGB").resize((448, 448)), self.ART_Q)

    def __call__(self, src: Image.Image, edit: Image.Image, src_prompt: str, tgt_prompt: str, instruction: str = None) -> float:
        src, edit = src.convert("RGB").resize((448, 448)), edit.convert("RGB").resize((448, 448))
        if instruction:
            ctx = f'Image 2 should be Image 1 edited according to this instruction: "{instruction.strip().rstrip(".")}."'
            q1 = (f"{ctx} Has the instruction been clearly carried out in Image 2? Answer No if the relevant part of Image 2 "
                  f"looks essentially the same as in Image 1, if the change is only partial, or if the edited area is noisy, "
                  f"garbled or unrealistic. Answer Yes or No.")
            q2 = f"{ctx} Is the requested edit missing, incomplete, noisy or garbled in Image 2? Answer Yes or No."
            return 0.5 * (self._p_yes(src, edit, q1) + 1 - self._p_yes(src, edit, q2))
        task = f'The edit should turn "{src_prompt}" into "{tgt_prompt}".'
        q1 = (f"{task} Does Image 2 clearly show the intended change, as a clean and realistic image "
              f"(no noise, glitch, broken or garbled patterns)? Answer Yes or No.")
        q2 = (f"{task} Did the edit fail, i.e. is the intended change missing or is the edited region noisy, "
              f"glitchy, garbled or unrealistic? Answer Yes or No.")
        return 0.5 * (self._p_yes(src, edit, q1) + 1 - self._p_yes(src, edit, q2))
