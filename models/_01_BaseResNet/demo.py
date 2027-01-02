"""整网和单个模块共用同一组输入进行前向演示和 ONNX 导出。"""

from pathlib import Path

import torch


@torch.no_grad()
def run_demo(model, *inputs, trial=None, export=True):
    model.eval()
    output = model(*inputs)
    name = f"TrialConfig_{trial}" if trial else type(model).__name__
    if trial is None:
        print(model)
    print("名称", name)
    print("输入形状", *(tuple(x.shape) for x in inputs))
    print("输出形状", tuple(output.shape))
    print("可训练参数量", sum(p.numel() for p in model.parameters() if p.requires_grad))

    if export:
        path = Path(__file__).parent / "onnx" / f"{name}.onnx"
        path.parent.mkdir(exist_ok=True)
        torch.onnx.export(
            model,
            inputs,
            str(path),
            input_names=["image"] if trial else None,
            output_names=["logits"] if trial else None,
            external_data=False,
        )
        print("导出位置", path)
