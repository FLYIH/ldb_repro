"""Image-quality metrics of paper Table 1: ImageReward (IR), HPS v2 (HPS), LAION aesthetic score (AS).
Adds columns IR, HPS, AS to <dir>/rows.csv in place (resumable).  Scored on the edited image with the target prompt.

Runs in the separate env .venv_metrics (image-reward and hpsv2 need package versions that would break the main env):
  python -m venv --system-site-packages .venv_metrics      # reuses torch etc. from ./.conda (run with .conda/bin/python)
  .venv_metrics/bin/pip install image-reward hpsv2 "transformers==4.51.3" "huggingface_hub<1.0" "tokenizers<0.22" \
      git+https://github.com/openai/CLIP.git
  CUDA_VISIBLE_DEVICES=0 [HF_HOME=... IR_CACHE=...] .venv_metrics/bin/python scripts/quality_metrics.py results/table1_final

Models: ImageReward-v1.0 (THUDM); HPS v2.0 (xswu/HPSv2, open_clip ViT-H-14, as the hpsv2 package does by default);
AS = LAION improved aesthetic predictor (sac+logos+ava1-l14-linearMSE, CLIP ViT-L/14) via ImageReward.load_score.
Paper Table 1 scales (inferred from its values): IR x100, HPS x100, AS raw - summarize_table1.py prints them so."""
import os, sys, warnings
import pandas as pd, torch
from PIL import Image

warnings.filterwarnings("ignore")
d = sys.argv[1]; f = f"{d}/rows.csv"
df = pd.read_csv(f, dtype={"id": str})
for c in ["IR", "HPS", "AS"]:
    if c not in df: df[c] = float("nan")
todo = df.index[df[["IR", "HPS", "AS"]].isna().any(axis=1)]
print(f"{len(todo)} rows to score", flush=True)
if len(todo):
    import ImageReward as RM
    import huggingface_hub
    from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
    from hpsv2.utils import hps_version_map
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = os.environ.get("IR_CACHE", os.path.expanduser("~/.cache/ImageReward"))   # model files go here (set HF_HOME too)
    ir = RM.load("ImageReward-v1.0", device=dev, download_root=root)
    aes = RM.load_score("Aesthetic", device=dev, download_root=root)
    # pretrained=None: the HPS v2 checkpoint holds the full fine-tuned ViT-H-14, so the 3.9 GB LAION weights are not needed
    hps, _, hps_pre = create_model_and_transforms("ViT-H-14", None, precision="amp", device=dev, jit=False,
                                                  force_quick_gelu=False, force_custom_text=False, force_patch_dropout=False,
                                                  force_image_size=None, pretrained_image=False, image_mean=None, image_std=None,
                                                  light_augmentation=True, aug_cfg={}, output_dict=True,
                                                  with_score_predictor=False, with_region_predictor=False)
    ck = torch.load(huggingface_hub.hf_hub_download("xswu/HPSv2", hps_version_map["v2.0"]), map_location=dev)
    hps.load_state_dict(ck["state_dict"]); hps.eval(); tok = get_tokenizer("ViT-H-14")
    for c, i in enumerate(todo):
        r = df.loc[i]; p = r["tgt_prompt"]; img = Image.open(r["img"]).convert("RGB")
        with torch.no_grad():
            df.loc[i, "IR"] = float(ir.score(p, img))
            df.loc[i, "AS"] = float(aes.score(p, r["img"]))
            with torch.autocast(dev, enabled=dev == "cuda"):
                o = hps(hps_pre(img).unsqueeze(0).to(dev), tok([p]).to(dev))
                df.loc[i, "HPS"] = float((o["image_features"] @ o["text_features"].T).diagonal()[0])
        if (c + 1) % 100 == 0:
            df.to_csv(f, index=False); print(f"{c + 1}/{len(todo)}", flush=True)
df.to_csv(f, index=False)
print(df.groupby("method")[["IR", "HPS", "AS"]].mean().round(4).to_string())
