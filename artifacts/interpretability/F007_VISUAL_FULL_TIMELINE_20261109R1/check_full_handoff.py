"""Test the full replay projection on the sealed F007 clocks.

The prepared inspection and frame crosswalk are metadata fixtures. They
certify no original prepared input, trained parent or visual trace.
"""

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import struct
import unittest

from analysis.interpretability import f007_visual_full_timeline as full
from analysis.interpretability import f007_visual_timeline_handoff as legacy


class F007FullHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recovered = legacy._recovered_frames()

    def fixture(self, ordinals, mask, start=45.0, duration=6.0):
        # Deliberately use a different preparation index for each physical
        # picture. The mapper may only join through the explicit crosswalk.
        indices = [ordinal + 1 for ordinal in ordinals]
        fps = 29.97
        times = [struct.unpack('<f', struct.pack('<f', index / fps - start))[0] for index in indices]
        inspection = dict(header_and_small_provenance_verified=True, observed_file_sha256='a' * 64,
            metadata=dict(sample_id=legacy.SAMPLE, video_source_start_s=start, crop_duration_s=duration, video_fps=fps),
            frame_indices=indices, frame_mask=mask, frame_times_s=times, frame_count=len(indices))
        crosswalk = dict(schema_version=1, case_id=legacy.CASE, sample_id=legacy.SAMPLE,
            fold=0, split='train', target_class='hap', source_avi_sha256=legacy.AVI_SHA,
            recovered_timeline_sha256=legacy.TIMELINE_SHA, prepared_npz_sha256='a' * 64,
            frame_identity_evidence_sha256='b' * 64, frames=[])
        for slot, (index, ordinal) in enumerate(zip(indices, ordinals)):
            row = self.recovered[ordinal]
            crosswalk['frames'].append(dict(prepared_slot=slot, prepared_frame_index=index,
                recovered_display_ordinal=ordinal, coded_VOP_clock=row['coded_VOP_clock'],
                source_time_rational_seconds=str(legacy._source_time(row))))
        return inspection, crosswalk

    @staticmethod
    def map_with(mapper, inspection, crosswalk):
        raw = json.dumps(crosswalk).encode()
        return mapper(inspection, raw, expected_crosswalk_sha256=hashlib.sha256(raw).hexdigest())

    def test_plan_pins_the_full_and_audio_model_clocks_separately(self):
        plan = full.pending_full_plan()
        self.assertEqual(plan['replay_source_interval_seconds'], ['18121/400', '1269/25'])
        self.assertEqual(Fraction(plan['replay_duration_rational_seconds']), Fraction(2183, 400))
        self.assertEqual(plan['frame_count'], 165)
        self.assertEqual(Fraction(plan['track_time_base']), Fraction(1, 1198800))
        self.assertEqual(list(map(Fraction, plan['audio_model_utterance_interval_seconds'])),
            [Fraction(983, 800), Fraction(3383, 800)])
        self.assertFalse(plan['trained_visual_parent_admitted'])
        self.assertFalse(plan['visual_trace_admitted'])

    def test_full_projection_preserves_real_display_edges_masks_and_repeats(self):
        ordinals = [1357, 1358, 1395, 1395, 1400, 1485, 1521, 1522]
        inspection, crosswalk = self.fixture(ordinals, [True, True, True, True, False, True, True, True])
        result = self.map_with(full.map_prepared_frames_to_full_replay, inspection, crosswalk)
        rows = result['frames']
        self.assertEqual(result['shared_source_interval_seconds'], ['18121/400', '1269/25'])
        self.assertEqual(result['replay_anchor_slots'], 5)
        self.assertEqual(result['unique_replay_frame_anchors'], 4)
        self.assertEqual([row['recovered_display_ordinal'] for row in rows], ordinals)
        self.assertEqual([row['prepared_crop_relative_seconds'] for row in rows], inspection['frame_times_s'])
        self.assertEqual([row['replay_time_rational_seconds'] for row in rows],
            [None, '11363/1198800', '165707/133200', '165707/133200', None, '188569/44400', '725707/133200', None])
        self.assertEqual([row.get('preview_pts_ticks') for row in rows],
            [None, 11363, 1491363, 1491363, None, 5091363, 6531363, None])
        self.assertFalse(result['trained_visual_parent_admitted'])
        self.assertFalse(result['visual_trace_admitted'])

    def test_recovered_ordinal_is_not_decoder_pts_and_legacy_is_unchanged(self):
        inspection, crosswalk = self.fixture([1358, 1395, 1521], [True, True, True])
        old = self.map_with(legacy.map_prepared_frames, inspection, crosswalk)
        new = self.map_with(full.map_prepared_frames_to_full_replay, inspection, crosswalk)
        self.assertEqual(old['shared_source_interval_seconds'], ['1489/32', '1585/32'])
        self.assertEqual(old['replay_anchor_slots'], 1)
        self.assertEqual(old['frames'][1]['replay_time_rational_seconds'], '163/10656')
        self.assertEqual(Fraction(new['frames'][1]['replay_time_rational_seconds']) -
            Fraction(old['frames'][1]['replay_time_rational_seconds']), Fraction(983, 800))
        self.assertEqual(self.map_with(legacy.map_prepared_frames, inspection, crosswalk), old)

        wrong = deepcopy(crosswalk)
        wrong['frames'][1]['recovered_display_ordinal'] = self.recovered[1395]['decoder_original_pts']
        with self.assertRaises(ValueError):
            self.map_with(full.map_prepared_frames_to_full_replay, inspection, wrong)

    def test_no_preparation_overlap_has_no_anchors(self):
        inspection, crosswalk = self.fixture([1531], [True], start=51.0, duration=1.0)
        result = self.map_with(full.map_prepared_frames_to_full_replay, inspection, crosswalk)
        self.assertIsNone(result['shared_source_interval_seconds'])
        self.assertEqual(result['replay_anchor_slots'], 0)
        self.assertIsNone(result['frames'][0]['replay_time_rational_seconds'])


if __name__ == '__main__':
    unittest.main()
