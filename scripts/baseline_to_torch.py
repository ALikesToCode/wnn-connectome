"""Load the organizers' baseline.onnx into SeqModel and score it on the full valid split (sanity check)."""
import numpy as np
import onnx
import torch
from onnx import numpy_helper

from connectome.data import Split
from connectome.metric import evaluate
from connectome.model import ModelConfig, SeqModel

init = {t.name: numpy_helper.to_array(t) for t in onnx.load("solutions/baseline/baseline.onnx").graph.initializer}
cfg = ModelConfig(feat_diff=False, d_in=0, rnn="gru", hidden=128, layers=2)
m = SeqModel(cfg)
H = 128


def zrh_to_rzn(a):  # ONNX gate order z,r,h -> torch r,z,n along axis 0
    return np.concatenate([a[H:2 * H], a[0:H], a[2 * H:3 * H]], 0)


for layer, (w, r, b) in enumerate([("onnx::GRU_163", "onnx::GRU_164", "onnx::GRU_165"),
                                   ("onnx::GRU_183", "onnx::GRU_184", "onnx::GRU_185")]):
    g = m.rnns[layer]
    g.weight_ih_l0.data = torch.from_numpy(zrh_to_rzn(init[w][0]))
    g.weight_hh_l0.data = torch.from_numpy(zrh_to_rzn(init[r][0]))
    g.bias_ih_l0.data = torch.from_numpy(zrh_to_rzn(init[b][0, :3 * H]))
    g.bias_hh_l0.data = torch.from_numpy(zrh_to_rzn(init[b][0, 3 * H:]))
m.head.weight.data = torch.from_numpy(init["onnx::MatMul_186"].T.copy())
m.head.bias.data = torch.from_numpy(init["reg_head.bias"])
torch.save({"config": cfg.to_json(), "state_dict": m.state_dict()}, "runs/baseline_onnx.pt")
dev = torch.device("cuda")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
m = m.to(dev)
valid = Split("valid")
print("first 10 seqs", evaluate(m, valid, np.arange(10), dev))
print("full valid", evaluate(m, valid, np.arange(valid.n), dev))
