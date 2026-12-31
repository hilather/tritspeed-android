#!/usr/bin/env python3
"""Host test: the Zig copies of the pipeline ids match the C enum in vk_layer0.h.

vk_engine.zig declares the ids by hand, so an id added only to the header breaks every engine build,
and an id with the wrong value would silently dispatch another pipeline. Needs no Zig and no shaders.
"""
import re
import unittest
from pathlib import Path

VK = Path(__file__).resolve().parent.parent / "engine" / "vulkan_m1"
HEADER_ID = re.compile(r"^\s*(VK_PIPE_\w+)\s*=\s*(\d+)\s*,?", re.M)
ZIG_ID = re.compile(r"^\s*pub const (VK_PIPE_\w+)\s*:\s*u32\s*=\s*(\d+)\s*;", re.M)


def ids(pattern: re.Pattern, path: Path) -> dict:
    pairs = [(name, int(value)) for name, value in pattern.findall(path.read_text(encoding="utf-8"))]
    assert len(pairs) == len(dict(pairs)), f"duplicate pipeline id name in {path.name}"
    return dict(pairs)


class TestVkPipeIds(unittest.TestCase):
    def setUp(self) -> None:
        self.header = ids(HEADER_ID, VK / "vk_layer0.h")
        self.count = self.header.pop("VK_PIPE_COUNT")

    def test_header_ids_are_dense(self) -> None:
        self.assertEqual(sorted(self.header.values()), list(range(self.count)))

    def test_engine_declares_every_header_id(self) -> None:
        zig = ids(ZIG_ID, VK / "vk_engine.zig")
        zig.pop("VK_PIPE_COUNT", None)
        self.assertEqual(zig, self.header)

    def test_other_zig_copies_match_header(self) -> None:
        for path in sorted(VK.glob("*.zig")):
            for name, value in ids(ZIG_ID, path).items():
                want = self.count if name == "VK_PIPE_COUNT" else self.header.get(name)
                self.assertEqual(value, want, f"{path.name}: {name}")


if __name__ == "__main__":
    unittest.main()
