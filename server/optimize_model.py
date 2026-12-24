"""Build an optional masked-position decoder for the pinned bertboard INT8 model.

Run once with python server/optimize_model.py. The original graph stays intact.
Only the conversion step needs onnx. The scorer still uses ONNX Runtime.
"""
import hashlib
from pathlib import Path

import onnx
from onnx import TensorProto, helper


SOURCE = Path(__file__).resolve().parents[1] / "local/models/bert-base-int8/model_int8.onnx"
SOURCE_SHA256 = "d0d6f3f5b6221428f072c7c9751a385427389567a581132366f32722aecf961f"


def convert(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected model. Run download-models.ps1 to restore the pinned model.")
    model = onnx.load_from_string(raw)
    graph = model.graph
    # Keep attention and dynamic quantization unchanged. Select rows only before
    # the final vocabulary projection, after all tokens have provided context.
    decoder = graph.node[-2]
    if decoder.name != "/cls/predictions/decoder/MatMul":
        raise ValueError("Unexpected BERT decoder")
    graph.input.append(helper.make_tensor_value_info("positions", TensorProto.INT64, ["points", 2]))
    gather = helper.make_node("GatherND", [decoder.input[0], "positions"], ["selected_states"])
    decoder.input[0] = "selected_states"
    projection = decoder.output[0]
    graph.node.insert(len(graph.node) - 2, gather)
    for info in [graph.output[0]] + [v for v in graph.value_info if v.name == projection]:
        info.type.tensor_type.shape.ClearField("dim")
        shape = info.type.tensor_type.shape
        shape.dim.add().dim_param = "points"
        shape.dim.add().dim_value = 21128
    onnx.checker.check_model(model)
    target = source.with_name("masked_int8.onnx")
    temp = target.with_suffix(".onnx.part")
    onnx.save(model, str(temp))
    temp.replace(target)
    return target


if __name__ == "__main__":
    print(convert(SOURCE))
