"""Re-export age_full2.pt with dynamic spatial axes; verify equivalence at 112."""
import sys

import numpy as np
import torch

sys.path.insert(0, "/w/work")
from train_age_full import make_model  # noqa: E402

model = make_model("efficientnet_b0", 3)
model.load_state_dict(torch.load("/w/work/age_full2.pt", map_location="cpu"))
model.cpu().eval()
torch.onnx.export(model, torch.randn(2, 3, 96, 96), "/w/work/age_dyn.onnx",
                  opset_version=17, dynamo=False,
                  input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch", 2: "h", 3: "w"},
                                "logits": {0: "batch"}})
print("saved /w/work/age_dyn.onnx")

import onnxruntime as ort  # noqa: E402

x = np.random.RandomState(0).randn(4, 3, 112, 112).astype(np.float32)
a = ort.InferenceSession("/w/solution/chattylib/models/age.onnx",
                         providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
b = ort.InferenceSession("/w/work/age_dyn.onnx",
                         providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
print("max |diff| at 112:", float(np.abs(a - b).max()))
