"""Targeted frame-identity checks using test RGB only.

Neither a manufactured RGB slot nor the OpenCV recipe fixture authorizes a
real prepared NPZ, a trained parent, or any visual-model trace.
"""

from importlib.util import find_spec
import unittest

from analysis.interpretability import f007_prepared_rgb_identity as identity


FRAME_BYTES = 224 * 224 * 3
RED, GREEN, BLUE = (bytes(value) * (FRAME_BYTES // 3) for value in ((250, 0, 0), (0, 245, 0), (0, 0, 240)))


def inspect(indices, mask=None):
    return dict(frame_count=len(indices), frame_indices=indices,
                frame_mask=[True] * len(indices) if mask is None else mask)


class PreparedRGBIdentity(unittest.TestCase):
    def test_exact_prepared_bytes_select_recovered_ordinals_and_retain_repeats(self):
        # Prepared indexes deliberately differ from recovered picture ordinals.
        original = inspect([1394, 1394, 1397], [True, False, True])
        candidates = ((1393, RED), (1394, BLUE), (1396, GREEN))
        self.assertEqual(list(identity._slot_matches(original, RED + RED + GREEN, iter(candidates))),
                         [1393, 1393, 1396])

    def test_no_or_ambiguous_exact_native_picture_is_refused(self):
        variants = [
            ('one changed RGB byte', ((1357, bytes((RED[0] ^ 1,)) + RED[1:]),)),
            ('two native pictures yield one crop', ((1357, RED), (1358, RED))),
            ('duplicate candidate ordinal', ((1357, RED), (1357, GREEN))),
            ('descending candidate ordinals', ((1358, BLUE), (1357, RED))),
            ('short candidate crop', ((1357, RED[:-1]),)),
        ]
        for name, candidates in variants:
            with self.subTest(name=name), self.assertRaises(ValueError):
                identity._slot_matches(inspect([1358]), RED, iter(candidates))

    def test_slot_count_mask_and_source_order_fail_closed(self):
        candidates = ((1357, RED), (1358, GREEN), (1359, BLUE))
        variants = [
            ('truncated prepared payload', inspect([1358]), RED[:-1]),
            ('repeat must match the same picture even if masked', inspect([1358, 1358], [True, False]), RED + GREEN),
            ('distinct prepared indexes cannot share a picture', inspect([1358, 1359]), RED + RED),
            ('prepared indexes descend', inspect([1359, 1358]), RED + GREEN),
            ('native display order reversed', inspect([1358, 1359]), GREEN + RED),
        ]
        for name, original, rgb in variants:
            with self.subTest(name=name), self.assertRaises(ValueError):
                identity._slot_matches(original, rgb, iter(candidates))

    @unittest.skipUnless(find_spec('cv2') and find_spec('numpy'), 'OpenCV/NumPy CPU runtime unavailable')
    def test_rgb224_uses_rgb_order_saved_crop_replicate_padding_and_cubic(self):
        import cv2
        import numpy as np

        y, x = np.indices((15, 20))
        bgr = np.stack(((x * 31 + y * 5) % 251, (x * 3 + y * 19) % 253, (x * 11 + y * 13) % 255), axis=-1).astype('uint8')
        # 11 columns, 8 rows -> one copied row above and two below.
        cropped = bgr[3:11, 4:15, ::-1]
        square = np.concatenate((cropped[:1], cropped, cropped[-1:], cropped[-1:]))
        expected = cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC)
        actual = identity.rgb224(bgr, (4, 3, 15, 11))
        payload = actual if isinstance(actual, bytes) else actual.tobytes()
        self.assertEqual(len(payload), FRAME_BYTES)
        self.assertEqual(payload, expected.tobytes())


if __name__ == '__main__':
    unittest.main()
