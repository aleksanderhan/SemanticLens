"""Run with the export environment; trains a tiny offline BPE regression fixture."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from test_export_loader import exporter

DEPENDENCIES = all(importlib.util.find_spec(name) for name in ("sentencepiece", "tokenizers", "transformers"))
PHRASES = [
    "swimming pool", "A RED CAR", " café\tbuilding\n", "電路板", "🐈 cat", "pool " * 100,
    "", "   ", "a  b", "<pad> </s> <unk>", "ﬁ ＡＢＣ ①", "e\u0301 x\u00a0y", "𐍈 🧪🫠\u200d🤖",
]


@unittest.skipUnless(DEPENDENCIES, "Use the Python environment containing tools/requirements.txt")
class TokenizerConversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sentencepiece as spm

        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(cls.directory.name)
        corpus = root / "corpus.txt"
        corpus.write_text(("swimming pool a red car café building circuit board components\n" * 50), encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(root / "fixture"), model_type="bpe", vocab_size=400,
            pad_id=0, eos_id=1, unk_id=2, bos_id=3, byte_fallback=True,
            hard_vocab_limit=False, num_threads=1, minloglevel=2,
        )
        cls.model = root / "fixture.model"

    def assert_parity(self, model):
        import sentencepiece as spm
        from tokenizers import Tokenizer

        official = spm.SentencePieceProcessor(model_file=str(model))
        converted = exporter.convert_tokenizer(model)
        # Exercise the serialized artifact as consumed by the app, too.
        restored = Tokenizer.from_str(converted.to_str())
        for text in PHRASES:
            expected = official.encode(text.lower(), add_bos=False, add_eos=False)
            with self.subTest(text=text):
                self.assertEqual(restored.encode(text.lower(), add_special_tokens=False).ids, expected)
        self.assertEqual(restored.token_to_id("<pad>"), 0)
        self.assertEqual(restored.token_to_id("<unk>"), 2)

    def test_bpe_conversion_preserves_ids_normalization_and_byte_fallback(self):
        self.assert_parity(self.model)

    def test_actual_checkpoint_when_cached(self):
        model = Path.home() / ".cache/huggingface/hub/models--google--tipsv2-b14/snapshots" / exporter.REVISION / "tokenizer.model"
        if not model.exists():
            self.skipTest("Official checkpoint is not cached; no network used by tests")
        self.assert_parity(model)

    def test_unexpected_algorithm_is_rejected_explicitly(self):
        from sentencepiece import sentencepiece_model_pb2

        proto = sentencepiece_model_pb2.ModelProto()
        proto.ParseFromString(self.model.read_bytes())
        proto.trainer_spec.model_type = sentencepiece_model_pb2.TrainerSpec.UNIGRAM
        wrong = Path(self.directory.name) / "wrong.model"
        wrong.write_bytes(proto.SerializeToString())
        with self.assertRaisesRegex(RuntimeError, "SentencePiece BPE"):
            exporter.convert_tokenizer(wrong)
