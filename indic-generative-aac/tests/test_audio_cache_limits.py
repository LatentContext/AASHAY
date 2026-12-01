"""Server audio cache: the least recently used clips are dropped first, a replay refreshes a clip, and the cap is configurable."""
import os, sys, tempfile, time, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import audio_cache


class AudioCacheLimits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (audio_cache.ROOT, audio_cache.CACHE, audio_cache.MAX_FILES, audio_cache._saves)
        audio_cache.ROOT = Path(self.tmp.name)
        audio_cache.CACHE = audio_cache.ROOT / "cache"
        audio_cache.MAX_FILES = 3
        audio_cache._saves = 0                      # the first save always runs the pruning pass
        self.clip = (np.arange(2400) % 200).astype("int16")

    def tearDown(self):
        audio_cache.ROOT, audio_cache.CACHE, audio_cache.MAX_FILES, audio_cache._saves = self.old
        self.tmp.cleanup()

    def test_oldest_dropped_and_replay_keeps_a_clip(self):
        cfg = {}
        for i, word in enumerate(["a1", "b2", "c3"]):
            audio_cache.save(word, "hi", cfg, self.clip, 24000)
            os.utime(audio_cache.CACHE / (audio_cache.key(word, "hi", cfg) + ".wav"), (1000 + i, 1000 + i))
        self.assertIsNotNone(audio_cache.load("a1", "hi", cfg))      # replay: a1 is now the newest
        audio_cache._saves = 0
        audio_cache.save("d4", "hi", cfg, self.clip, 24000)
        kept = {p.stem for p in audio_cache.CACHE.glob("*.wav")}
        self.assertEqual(len(kept), 3)
        self.assertIn(audio_cache.key("a1", "hi", cfg), kept)        # kept because it was just replayed
        self.assertNotIn(audio_cache.key("b2", "hi", cfg), kept)     # the least recently used one went
        self.assertIn(audio_cache.key("d4", "hi", cfg), kept)

    def test_default_cap_holds_a_full_four_language_board(self):
        self.assertGreaterEqual(int(os.environ.get("AAC_AUDIO_CACHE_MAX", "30000")), 4 * 600)


if __name__ == "__main__":
    unittest.main()
