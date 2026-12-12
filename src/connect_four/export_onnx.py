from __future__ import annotations

import json
from pathlib import Path

import torch

from connect_four.nn_torch.models import load_model
from connect_four.paths import MODELS_DIR, WEB_DIR

EXPORTS = {
    "alphazero": ("alphazero.pt", ["policy", "value"]),
    "torch_cnn": ("torch_cnn.pt", ["values"]),
    "torch_mlp": ("torch_mlp.pt", ["values"]),
}


class Wrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, planes: torch.Tensor):
        return self.model(planes)


def export_model(name: str, output_dir: Path = WEB_DIR / "models") -> Path | None:
    filename, outputs = EXPORTS[name]
    source = MODELS_DIR / filename
    if not source.exists():
        return None
    model, _ = load_model(source, torch.device("cpu"))
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{name}.onnx"
    dummy = torch.zeros(1, 2, 6, 7)
    torch.onnx.export(
        Wrapper(model),
        (dummy,),
        str(target),
        input_names=["planes"],
        output_names=outputs,
        dynamic_axes={"planes": {0: "batch"}, **{o: {0: "batch"} for o in outputs}},
        opset_version=17,
        dynamo=False,
    )
    return target


def export_all(output_dir: Path = WEB_DIR / "models") -> list[Path]:
    exported = []
    manifest = []
    for name, (_, outputs) in EXPORTS.items():
        path = export_model(name, output_dir)
        if path is not None:
            exported.append(path)
            manifest.append({"name": name, "file": path.name, "outputs": outputs})
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return exported


def verify_onnx(path: Path, name: str) -> float:
    import numpy as np
    import onnxruntime

    filename, _ = EXPORTS[name]
    model, _ = load_model(MODELS_DIR / filename, torch.device("cpu"))
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).integers(0, 2, size=(4, 2, 6, 7)).astype(np.float32)
    onnx_out = session.run(None, {"planes": x})[0]
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x))
    if isinstance(torch_out, tuple):
        torch_out = torch_out[0]
    return float(np.abs(onnx_out - torch_out.numpy()).max())
