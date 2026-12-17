"""Run with the installed image or --source-root pointing at patched sources."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

parser = argparse.ArgumentParser()
parser.add_argument("--source-root", type=Path)
args, remaining = parser.parse_known_args()


def _load_modules():
    if args.source_root is None:
        from PIL import Image

        from vllm.multimodal.hasher import MultiModalHasher
        from vllm.multimodal.processing.inputs import ProcessorInputs

        def make_image(tag: str):
            color = (255, 128, 0) if tag == "orange" else (0, 64, 255)
            return Image.new("RGB", (8, 8), color=color)

        return ProcessorInputs, MultiModalHasher, make_image

    class _StubHasher:
        @classmethod
        def hash_kwargs(cls, algorithm: str, /, **kwargs: object) -> str:
            payload = json.dumps(
                [(k, repr(v)) for k, v in sorted(kwargs.items())],
                separators=(",", ":"),
            ).encode("utf-8")
            return hashlib.new(algorithm, payload).hexdigest()

    stub_modules = {
        "vllm": types.ModuleType("vllm"),
        "vllm.config": types.ModuleType("vllm.config"),
        "vllm.config.multimodal": types.ModuleType("vllm.config.multimodal"),
        "vllm.inputs": types.ModuleType("vllm.inputs"),
        "vllm.multimodal": types.ModuleType("vllm.multimodal"),
        "vllm.multimodal.cache": types.ModuleType("vllm.multimodal.cache"),
        "vllm.multimodal.hasher": types.ModuleType("vllm.multimodal.hasher"),
        "vllm.multimodal.parse": types.ModuleType("vllm.multimodal.parse"),
        "vllm.multimodal.processing": types.ModuleType("vllm.multimodal.processing"),
    }
    stub_modules["vllm.config.multimodal"].MMHasherAlgorithm = str
    stub_modules["vllm.inputs"].MultiModalHashes = dict
    stub_modules["vllm.multimodal.cache"].BaseMultiModalProcessorCache = object
    stub_modules["vllm.multimodal.hasher"].MultiModalHasher = _StubHasher
    stub_modules["vllm.multimodal.parse"].MultiModalDataItems = dict
    stub_modules["vllm.multimodal.parse"].MultiModalUUIDItems = dict

    inputs_path = args.source_root / "vllm" / "multimodal" / "processing" / "inputs.py"
    with mock.patch.dict(sys.modules, stub_modules):
        spec = importlib.util.spec_from_file_location(
            "vllm.multimodal.processing.inputs", inputs_path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

    return module.ProcessorInputs, _StubHasher, lambda tag: f"img:{tag}".encode("utf-8")


ProcessorInputs, MultiModalHasher, make_image = _load_modules()


class _FakeDataItems:
    def __init__(self, items: list[object]):
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def get_all_items_for_hash(self) -> list[object]:
        return list(self._items)


class MultimodalHashDomainTests(unittest.TestCase):
    def _raw_digest(self, image: object, **extra: object) -> str:
        return MultiModalHasher.hash_kwargs(
            "sha256", model_id="test-model", image=image, **extra
        )

    def test_content_hash_carries_content_tag(self) -> None:
        orange = make_image("orange")
        raw = self._raw_digest(orange)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TRUST_CALLER_MM_UUID", None)
            hashes = ProcessorInputs(
                prompt=[],
                mm_data_items={"image": _FakeDataItems([orange])},
            ).get_mm_hashes("test-model", "sha256")
        self.assertEqual(hashes, {"image": [f"content:{raw}"]})

    def test_caller_uuid_ignored_by_default(self) -> None:
        orange = make_image("orange")
        blue = make_image("blue")
        orange_raw = self._raw_digest(orange)
        blue_raw = self._raw_digest(blue)
        self.assertNotEqual(orange_raw, blue_raw)

        for env_val in (None, "", "0", "true", "yes"):
            env = {} if env_val is None else {"VLLM_TRUST_CALLER_MM_UUID": env_val}
            with mock.patch.dict(os.environ, env, clear=False):
                if env_val is None:
                    os.environ.pop("VLLM_TRUST_CALLER_MM_UUID", None)
                hashes_raw_uuid = ProcessorInputs(
                    prompt=[],
                    mm_data_items={"image": _FakeDataItems([blue])},
                    mm_uuid_items={"image": [orange_raw]},
                ).get_mm_hashes("test-model", "sha256")
                hashes_tagged_uuid = ProcessorInputs(
                    prompt=[],
                    mm_data_items={"image": _FakeDataItems([blue])},
                    mm_uuid_items={"image": [f"content:{orange_raw}"]},
                ).get_mm_hashes("test-model", "sha256")
                hashes_shared_a = ProcessorInputs(
                    prompt=[],
                    mm_data_items={"image": _FakeDataItems([orange])},
                    mm_uuid_items={"image": ["shared-id"]},
                ).get_mm_hashes("test-model", "sha256")
                hashes_shared_b = ProcessorInputs(
                    prompt=[],
                    mm_data_items={"image": _FakeDataItems([blue])},
                    mm_uuid_items={"image": ["shared-id"]},
                ).get_mm_hashes("test-model", "sha256")

            self.assertEqual(hashes_raw_uuid, {"image": [f"content:{blue_raw}"]})
            self.assertEqual(hashes_tagged_uuid, {"image": [f"content:{blue_raw}"]})
            self.assertEqual(hashes_shared_a, {"image": [f"content:{orange_raw}"]})
            self.assertEqual(hashes_shared_b, {"image": [f"content:{blue_raw}"]})
            self.assertNotEqual(hashes_shared_a, hashes_shared_b)

    def test_caller_uuid_with_hash_factors_uses_media_by_default(self) -> None:
        orange = make_image("orange")
        blue = make_image("blue")
        kwargs = {"images_kwargs": {"size": {"longest_edge": 448}}}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TRUST_CALLER_MM_UUID", None)
            h_orange = ProcessorInputs(
                prompt=[],
                mm_data_items={"image": _FakeDataItems([orange])},
                mm_uuid_items={"image": ["same-uuid"]},
                hf_processor_mm_kwargs=kwargs,
            ).get_mm_hashes("test-model", "sha256")
            h_blue = ProcessorInputs(
                prompt=[],
                mm_data_items={"image": _FakeDataItems([blue])},
                mm_uuid_items={"image": ["same-uuid"]},
                hf_processor_mm_kwargs=kwargs,
            ).get_mm_hashes("test-model", "sha256")
        self.assertTrue(h_orange["image"][0].startswith("content:"))
        self.assertTrue(h_blue["image"][0].startswith("content:"))
        self.assertNotEqual(h_orange, h_blue)

    def test_caller_uuid_without_media_rejected_by_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TRUST_CALLER_MM_UUID", None)
            with self.assertRaisesRegex(ValueError, "VLLM_TRUST_CALLER_MM_UUID=1"):
                ProcessorInputs(
                    prompt=[],
                    mm_data_items={"image": _FakeDataItems([None])},
                    mm_uuid_items={"image": ["cached-id"]},
                ).get_mm_hashes("test-model", "sha256")

    def test_opt_in_separates_content_and_uuid_domains(self) -> None:
        orange = make_image("orange")
        blue = make_image("blue")
        raw = self._raw_digest(orange)
        content_key = f"content:{raw}"

        with mock.patch.dict(os.environ, {"VLLM_TRUST_CALLER_MM_UUID": "1"}):
            plain = ProcessorInputs(
                prompt=[],
                mm_data_items={"image": _FakeDataItems([orange])},
            ).get_mm_hashes("test-model", "sha256")["image"][0]
            with_raw_uuid = ProcessorInputs(
                prompt=[],
                mm_data_items={"image": _FakeDataItems([blue])},
                mm_uuid_items={"image": [raw]},
            ).get_mm_hashes("test-model", "sha256")["image"][0]
            with_content_prefixed_uuid = ProcessorInputs(
                prompt=[],
                mm_data_items={"image": _FakeDataItems([blue])},
                mm_uuid_items={"image": [content_key]},
            ).get_mm_hashes("test-model", "sha256")["image"][0]
            none_item_uuid = ProcessorInputs(
                prompt=[],
                mm_data_items={"image": _FakeDataItems([None])},
                mm_uuid_items={"image": ["cached-id"]},
            ).get_mm_hashes("test-model", "sha256")["image"][0]

        self.assertEqual(plain, content_key)
        self.assertEqual(with_raw_uuid, f"uuid:{raw}")
        self.assertNotEqual(with_raw_uuid, content_key)
        self.assertEqual(with_content_prefixed_uuid, f"uuid:{content_key}")
        self.assertNotEqual(with_content_prefixed_uuid, content_key)
        self.assertEqual(none_item_uuid, "uuid:cached-id")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *remaining])
