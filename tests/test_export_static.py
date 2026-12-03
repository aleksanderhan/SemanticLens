"""Shape-freezing regression check; skipped without the export environment."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "export_tipsv2", Path(__file__).parents[1] / "tools" / "export_tipsv2.py"
)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)

try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator
except ImportError:
    onnx = None


@unittest.skipIf(onnx is None, "export dependencies are not installed")
class StaticGraphTests(unittest.TestCase):
    def test_dynamic_batch_graph_keeps_no_shape_arithmetic(self):
        # x[B,2,3] -> reshape(B, 6) via Shape/Gather/Concat, then prepend a
        # per-batch constant token: the two patterns the traced ViT produces.
        token = np.arange(6, dtype=np.float32).reshape(1, 1, 6)
        nodes = [
            helper.make_node("Shape", ["x"], ["shape"]),
            helper.make_node("Gather", ["shape", "zero"], ["batch"]),
            helper.make_node("Unsqueeze", ["batch", "axes"], ["batch1"]),
            helper.make_node("Concat", ["batch1", "tail"], ["target"], axis=0),
            helper.make_node("Reshape", ["x", "target"], ["flat"]),
            helper.make_node("Concat", ["batch1", "ones"], ["expand"], axis=0),
            helper.make_node("Expand", ["token", "expand"], ["tokens"]),
            helper.make_node("Concat", ["tokens", "flat"], ["y"], axis=1),
        ]
        inits = [numpy_helper.from_array(np.array(0, np.int64), "zero"), numpy_helper.from_array(np.array([0], np.int64), "axes"),
                 numpy_helper.from_array(np.array([1, 6], np.int64), "tail"), numpy_helper.from_array(np.array([1, 1], np.int64), "ones"),
                 numpy_helper.from_array(token, "token")]
        graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 2, 3])],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 2, 6])], inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        with self.assertRaises(RuntimeError):
            exporter.check_static(model)
        frozen = exporter.freeze(model, 18, dynamic_batch=True)
        onnx.checker.check_model(frozen, full_check=True)
        exporter.check_static(frozen)
        self.assertEqual(frozen.graph.input[0].type.tensor_type.shape.dim[0].dim_param, "batch")
        for batch in (1, 3):
            x = np.random.rand(batch, 2, 3).astype(np.float32)
            expected = np.concatenate([np.repeat(token, batch, 0), x.reshape(batch, 1, 6)], 1)
            np.testing.assert_array_equal(ReferenceEvaluator(frozen).run(None, {"x": x})[0], expected)


if __name__ == "__main__":
    unittest.main()
