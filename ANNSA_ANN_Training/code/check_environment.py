"""记录 ANNSA 使用的 Python、PyTorch、CUDA 和依赖库版本。"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import torch


def main() -> None:
    """检查已安装依赖，并把环境信息保存到训练结果目录。"""

    modules = ["torch", "numpy", "pandas", "sklearn", "matplotlib", "joblib"]
    info = {}
    # 动态导入每个依赖，缺少库时可以直接看到具体库名。
    for name in modules:
        module = importlib.import_module(name)
        info[name] = getattr(module, "__version__", "unknown")
    info["cuda_available"] = torch.cuda.is_available()
    info["cuda_version"] = torch.version.cuda
    info["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    # 将环境快照与模型结果放在一起，方便复现实验。
    out = Path(__file__).resolve().parent.parent / "result" / "ANNSA_environment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
