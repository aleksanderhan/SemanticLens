import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from export_radseg import canonicalize, externalize, hoist
except ImportError as error:  # export environment not active
    raise unittest.SkipTest(f"export dependencies unavailable: {error}")


def graph(weight, name):
    constant = helper.make_node("Constant", [], ["w"], value=numpy_helper.from_array(weight, "ignored"))
    node = helper.make_node("MatMul", ["x", "w"], ["y"])
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, weight.shape[0]])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, weight.shape[1]])
    return helper.make_model(helper.make_graph([constant, node], name, [x], [y]), opset_imports=[helper.make_opsetid("", 18)])


class RadsegExport(unittest.TestCase):
    def test_canonical_text_matches_siglip2(self):
        self.assertEqual(canonicalize(" A small_component, on a circuit-board!\n"), "a small component on a circuitboard")
        self.assertEqual(canonicalize("電路板 Café"), "電路板 café")

    def test_shared_weights_are_stored_once_and_still_run(self):
        shared = np.random.default_rng(0).standard_normal((64, 64)).astype(np.float16)
        other = np.random.default_rng(1).standard_normal((64, 64)).astype(np.float16)
        models = [hoist(graph(shared, "a")), hoist(graph(shared, "b")), hoist(graph(other, "c"))]
        self.assertTrue(all(n.op_type != "Constant" for m in models for n in m.graph.node))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            externalize(models, directory, "weights.bin")
            self.assertEqual((directory / "weights.bin").stat().st_size, 2 * shared.nbytes)
            for i, model in enumerate(models):
                onnx.save(model, directory / f"{i}.onnx")
                onnx.checker.check_model(str(directory / f"{i}.onnx"), full_check=True)
                loaded = numpy_helper.to_array(onnx.load(directory / f"{i}.onnx").graph.initializer[0], str(directory))
                np.testing.assert_array_equal(loaded, other if i == 2 else shared)


if __name__ == "__main__":
    unittest.main()
