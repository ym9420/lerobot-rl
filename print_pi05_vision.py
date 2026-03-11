import os
from collections import Counter
from safetensors.torch import load_file

PI05_DIR = os.environ.get("PI05_DIR", "/root/autodl-tmp/lerobot/pi05")
CKPT = os.path.join(PI05_DIR, "model.safetensors")

sd = load_file(CKPT)
keys = list(sd.keys())

# 1) 找所有 vision_tower / vision_model 相关 keys
vision_keys = [k for k in keys if "vision_tower" in k.lower() or "vision_model" in k.lower() or "vit" in k.lower()]
print(f"[OK] Total keys: {len(keys)}")
print(f"[OK] Vision-like keys: {len(vision_keys)}")

if not vision_keys:
    # 退化：再宽松一点
    vision_keys = [k for k in keys if any(x in k.lower() for x in ["vision", "patch", "pixel", "image"])]
    print(f"[WARN] Fallback vision-like keys: {len(vision_keys)}")

print("\n=== Examples (first 30) ===")
for k in vision_keys[:30]:
    print(k)

# 2) 统计最常见的“前缀”，帮助你确定模块树路径
def prefix(k, n):
    parts = k.split(".")
    return ".".join(parts[:n]) if len(parts) >= n else k

print("\n=== Top prefixes (2/3/4/5 segments) ===")
for n in [2,3,4,5,6]:
    cnt = Counter(prefix(k, n) for k in vision_keys)
    top = cnt.most_common(10)
    print(f"\n-- top {n}-segment prefixes --")
    for p, c in top:
        print(f"{c:6d}  {p}")

# 3) 直接抽取你最关心的：attention q/k/v/out 路径（用于加LoRA或改注意力）
attn_keys = [k for k in vision_keys if any(x in k.lower() for x in ["self_attn", "q_proj", "k_proj", "v_proj", "out_proj", "o_proj"])]
print("\n=== Likely ViT attention parameter paths (first 80) ===")
for k in attn_keys[:80]:
    print(k)

# 4) 输出一个“最可能的 ViT 模块根路径”（以 vision_tower 为锚点）
candidates = [k for k in keys if "vision_tower.vision_model" in k]
if candidates:
    parts = candidates[0].split(".")
    root = ".".join(parts[:parts.index("vision_tower")+2])  # "...vision_tower.vision_model"
    print("\n=== Inferred ViT root ===")
    print(root)
else:
    print("\n[INFO] Could not find exact 'vision_tower.vision_model' substring; use the prefix table above.")
