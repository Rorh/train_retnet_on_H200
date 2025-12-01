download dataset
```bash
hf download HuggingFaceFW/fineweb-edu \
  --repo-type dataset \
  --include "sample/10BT/*.parquet" \
  --local-dir .
```


解决 RetNet 模型注册在训练过程中丢失的方法：
1. 在 flame/train.py 中添加模型注册
修改 flame/flame/train.py 文件，在第12行后添加：
```python
import fla  # noqa
import torch
from fla.modules.fused_linear_cross_entropy import FusedLinearCrossEntropyLoss
from fla.ops.utils import prepare_position_ids

# 添加模型注册 - 在导入其他模块之前
try:
    from fla.models.retnet import RetNetConfig, RetNetForCausalLM
    from transformers import AutoConfig, AutoModelForCausalLM
    
    # 手动注册 RetNet
    AutoConfig.register('retnet', RetNetConfig)
    AutoModelForCausalLM.register(RetNetConfig, RetNetForCausalLM)
    print("✅ RetNet model registered successfully")
except Exception as e:
    print(f"❌ Failed to register RetNet: {e}")

from torch.distributed.elastic.multiprocessing.errors import record
# ... 其余代码保持不变
```

every time before tun train_fixed.sh
rm -rf /home/pzhou/retnet_train/train_retnet/exp/retnet-340M-10B/

kill process
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' '$2 > 2000 {print "kill -9", $1}' | sh

plot loss curves
```bash
EXP_DIR="/home/pzhou/retnet_train/train_retnet/exp/retnet-340M-10B/batch32.seqlen2048.warmup1024.update1.steps20480.lr3e-4"

python - << 'PY' "$EXP_DIR"
import os, re, glob, sys, matplotlib.pyplot as plt
exp = sys.argv[1]
# 找所有候选日志
cands = []
for pat in ["logs/**/attempt_*/*/stdout.log", "logs/**/attempt_*/*/stderr.log", "logs/**/*.log", "logs/**/*.txt"]:
    cands += glob.glob(os.path.join(exp, pat), recursive=True)
cands = sorted(set(cands))

ansi = re.compile(r'\x1B\[[0-9;]*[mK]')
num  = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
pats = [
    re.compile(rf"step:\s*(\d+)\s+loss:\s*({num})"),
    re.compile(rf"INFO .* step:\s*(\d+)\s+loss:\s*({num})"),
    re.compile(rf"global[_ ]?step\s*[:=]\s*(\d+).*?loss\s*[:=]\s*({num})"),
]

pairs = {}  # step -> loss（最后一次为准）
for f in cands:
    try:
        with open(f, 'r', encoding='utf-8', errors='ignore') as fh:
            for line in fh:
                line = ansi.sub('', line)
                for pat in pats:
                    m = pat.search(line)
                    if m:
                        s = int(m.group(1)); l = float(m.group(2))
                        pairs[s] = l
                        break
    except Exception:
        pass

steps = sorted(pairs.keys())
losses = [pairs[s] for s in steps]
print(f"files scanned: {len(cands)}, parsed steps: {len(steps)}, min/max step: {steps[0] if steps else 'N/A'}/{steps[-1] if steps else 'N/A'}")

if steps:
    plt.figure(figsize=(8,4))
    plt.plot(steps, losses, linewidth=1)
    plt.xlabel("step"); plt.ylabel("loss"); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("train_loss_curve.png", dpi=150)
    print("saved train_loss_curve.png")
PY
```