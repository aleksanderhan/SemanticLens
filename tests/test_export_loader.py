"""Offline regression checks; no model dependencies or downloads required."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "export_tipsv2", Path(__file__).parents[1] / "tools" / "export_tipsv2.py"
)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class SnapshotLoaderTests(unittest.TestCase):
    def test_symlinked_modules_keep_relative_and_dynamic_siblings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blobs, snapshot = root / "blobs", root / "snapshots" / "revision"
            blobs.mkdir()
            snapshot.mkdir(parents=True)
            sources = {
                "configuration_tips.py": "VALUE = 42\n",
                "image_encoder.py": "VALUE = 17\n",
                "modeling_tips.py": (
                    "from .configuration_tips import VALUE\n"
                    "from pathlib import Path\n"
                    "import importlib.util\n"
                    "path = Path(__file__).parent / 'image_encoder.py'\n"
                    "spec = importlib.util.spec_from_file_location('test_sibling', path)\n"
                    "sibling = importlib.util.module_from_spec(spec)\n"
                    "spec.loader.exec_module(sibling)\n"
                    "class TIPSv2Model:\n"
                    "    result = VALUE + sibling.VALUE\n"
                    "    source_path = Path(__file__).parent\n"
                ),
            }
            for i, (name, content) in enumerate(sources.items()):
                blob = blobs / str(i)
                blob.write_text(content)
                (snapshot / name).symlink_to(blob)
            model_class = exporter.load_checkpoint_class(snapshot)
            self.assertEqual(model_class.result, 59)
            self.assertEqual(model_class.source_path, snapshot)
            self.assertFalse((blobs / "configuration_tips.py").exists())
            self.assertIs(exporter.load_checkpoint_class(snapshot), model_class)

    def test_code_only_snapshot_fails_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            for name in ("config.json", "configuration_tips.py", "modeling_tips.py",
                         "image_encoder.py", "text_encoder.py", "tokenizer.model"):
                (source / name).touch()
            with self.assertRaisesRegex(RuntimeError, "no model.safetensors"):
                exporter.check_snapshot(source)
            (source / "model.safetensors").touch()
            exporter.check_snapshot(source)

    def test_missing_source_file_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "Incomplete TIPSv2 snapshot"):
                exporter.check_snapshot(Path(directory))


if __name__ == "__main__":
    unittest.main()
