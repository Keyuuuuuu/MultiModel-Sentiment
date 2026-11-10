"""Exercise the metadata handoff against the real F007 recovered timeline.

The prepared-file inspection and crosswalk below are test fixtures, not a
claim that the visual preparation or a trained parent has been admitted.
"""

import copy
from fractions import Fraction
import hashlib
import json
import unittest

from analysis.interpretability import f007_visual_timeline_handoff as handoff


class F007Handoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.timeline = handoff._recovered_frames()

    def setUp(self):
        self.inspection = dict(header_and_small_provenance_verified=True, observed_file_sha256='a' * 64,
            metadata=dict(sample_id=handoff.SAMPLE, video_source_start_s=46.5, crop_duration_s=3.1),
            frame_indices=[1394, 1395, 1395, 1484], frame_mask=[True, True, True, False],
            frame_times_s=[0.01318, 0.04655, 0.04655, 3.01618], frame_count=4)
        self.crosswalk = dict(schema_version=1, case_id=handoff.CASE, sample_id=handoff.SAMPLE,
            fold=0, split='train', target_class='hap', source_avi_sha256=handoff.AVI_SHA,
            recovered_timeline_sha256=handoff.TIMELINE_SHA, prepared_npz_sha256='a' * 64,
            frame_identity_evidence_sha256='b' * 64, frames=[])
        for slot, index in enumerate(self.inspection['frame_indices']):
            source = self.timeline[index]
            self.crosswalk['frames'].append(dict(prepared_slot=slot, prepared_frame_index=index,
                recovered_display_ordinal=index, coded_VOP_clock=source['coded_VOP_clock'],
                source_time_rational_seconds=str(handoff._source_time(source))))

    def mapped(self, crosswalk=None, pin=None):
        raw = json.dumps(self.crosswalk if crosswalk is None else crosswalk).encode()
        return handoff.map_prepared_frames(self.inspection, raw,
            expected_crosswalk_sha256=pin or hashlib.sha256(raw).hexdigest())

    def test_valid_frame_coverage_preserves_repeats_without_carry_in(self):
        mapped = self.mapped()
        self.assertEqual(mapped['shared_source_interval_seconds'], ['1489/32', '1585/32'])
        self.assertEqual((mapped['valid_prepared_slots'], mapped['replay_anchor_slots'],
            mapped['unique_replay_frame_anchors']), (3, 2, 1))
        time = str(Fraction(1467, 95904))
        self.assertEqual([frame['replay_time_rational_seconds'] for frame in mapped['frames']], [None, time, time, None])
        self.assertFalse(mapped['trained_visual_parent_admitted'])
        self.assertFalse(mapped['visual_trace_admitted'])

    def test_no_overlap_produces_no_display_anchors(self):
        self.inspection['metadata'].update(video_source_start_s=50.0, crop_duration_s=3.0)
        mapped = self.mapped()
        self.assertIsNone(mapped['shared_source_interval_seconds'])
        self.assertEqual(mapped['replay_anchor_slots'], 0)

    def test_crosswalk_refuses_mismatches(self):
        pts_as_ordinal = copy.deepcopy(self.crosswalk)
        pts_as_ordinal['frames'][0]['recovered_display_ordinal'] = self.timeline[1394]['decoder_original_pts']
        bad = [
            (dict(self.crosswalk, fold=1), None, 'case, fold'),
            (dict(self.crosswalk, source_avi_sha256='c' * 64), None, 'original video identity'),
            (self.crosswalk, 'd' * 64, 'Pinned metadata SHA-256 differs'),
            (pts_as_ordinal, None, 'recovered source presentation frame'),
            (dict(self.crosswalk, frames=self.crosswalk['frames'][:-1]), None, 'complete inspected prepared frame mask'),
        ]
        for crosswalk, pin, message in bad:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.mapped(crosswalk, pin)


if __name__ == '__main__':
    unittest.main()
