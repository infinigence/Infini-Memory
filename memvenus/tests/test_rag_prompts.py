"""The RAG host's prompt construction (tools/build_rag_prompts.py), without the embedding model."""
import importlib.util
import os
import unittest
from pathlib import Path

from memvenus.locomo import load_locomo

ROOT = Path(__file__).resolve().parents[1]
LOCOMO = Path(os.environ.get("LOCOMO10_PATH") or ROOT / "data" / "locomo10.json")
spec = importlib.util.spec_from_file_location("build_rag_prompts", ROOT / "tools" / "build_rag_prompts.py")
rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag)

LIGHTMEM = ("\nYou are an intelligent memory assistant ...\n\nMemories for user A:\n\n[Memory recorded on: 08 May 2023, "
            "Mon]\nA went home.\n\nMemories for user B:\n\nNo memories available.\n\nQuestion: Where did A go?\n\nAnswer:\n")


@unittest.skipUnless(LOCOMO.exists(), "LoCoMo10 file not found")
class RagPrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conv = next(c for c in load_locomo(LOCOMO) if c.sample_id == "conv-26")

    def test_block_layout(self):
        conv = self.conv
        turns = [t for s in conv.sessions for t in s.turns]
        a = [t.dia_id for t in turns if t.speaker == conv.speaker_a]
        b = [t.dia_id for t in turns if t.speaker == conv.speaker_b]
        chosen = [b[5], a[9], a[2], b[0]]  # retrieval order, mixed speakers
        block = rag.memory_block(conv, chosen)
        first, second = block.split(f"\n\nMemories for user {conv.speaker_b}:\n\n")
        self.assertTrue(first.startswith(f"Memories for user {conv.speaker_a}:\n\n"))
        # each speaker's turns in conversation order, LightMem's date line, the turn with its speaker
        self.assertLess(first.index(conv.turn_index[a[2]][0].render()), first.index(conv.turn_index[a[9]][0].render()))
        self.assertLess(second.index(conv.turn_index[b[0]][0].render()), second.index(conv.turn_index[b[5]][0].render()))
        t, s = conv.turn_index[a[2]]
        self.assertIn(f"[Memory recorded on: {s.dt.strftime('%d %B %Y')}, {s.dt.strftime('%a')}]\n{t.speaker}: {t.render()}",
                      first)
        self.assertEqual(block.count("[Memory recorded on: "), 4)
        only_a = rag.memory_block(conv, [a[0]])
        self.assertTrue(only_a.endswith(f"Memories for user {conv.speaker_b}:\n\n{rag.NONE}"))

    def test_template_kept(self):
        block = rag.memory_block(self.conv, [self.conv.sessions[0].turns[0].dia_id])
        p = rag.rag_prompt(LIGHTMEM, block)
        self.assertTrue(p.startswith("\nYou are an intelligent memory assistant ...\n\n" + block))
        self.assertTrue(p.endswith("\n\nQuestion: Where did A go?\n\nAnswer:\n"))
        self.assertNotIn("A went home.", p)
        with self.assertRaises(ValueError):
            rag.rag_prompt("no layout\n\nQuestion: x", block)

    def test_turn_ids_normalised_like_evidence(self):
        self.assertEqual(rag.norm_id("D1:3"), "D1:3")
        self.assertEqual(rag.norm_id("D01:03"), "D1:3")


if __name__ == "__main__":
    unittest.main()
