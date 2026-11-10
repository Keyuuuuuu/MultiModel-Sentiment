"""Targeted tests of the byte-level patch audit, with no Torch dependency."""

from fractions import Fraction
import struct
import unittest

from exact_patch import audit_patch_points


def _f32_array(shape):
    byte_count = 4
    for dimension in shape:
        byte_count *= dimension
    return bytearray(byte_count)


def _index(shape, axes):
    index = 0
    for length, axis in zip(shape, axes):
        index = index * length + axis
    return 4 * index


def _set_f32(raw, shape, axes, value):
    struct.pack_into('<f', raw, _index(shape, axes), value)


def _get_exact(raw, shape, axes):
    value, = struct.unpack_from('<f', raw, _index(shape, axes))
    return Fraction.from_float(value)


def _dyadic_value(record):
    return int(record['coefficient']) * Fraction(2) ** record['power_of_two_exponent']


class ExactPatchTest(unittest.TestCase):
    frame_shape = (2, 3, 224, 224)
    weight_shape = (768, 3, 16, 16)
    output_shape = (2, 768, 14, 14)

    def setUp(self):
        self.frames = _f32_array(self.frame_shape)
        self.weights = _f32_array(self.weight_shape)
        self.outputs = _f32_array(self.output_shape)

    def audit(self, coordinates, words=None):
        if words is None:
            observation = {'outputs_raw': bytes(self.outputs)}
        else:
            observation = {'observed_words': words}
        return audit_patch_points(frames_raw=bytes(self.frames), weights_raw=bytes(self.weights),
                                  coordinates=coordinates, **observation)

    def test_two_dense_points_match_fraction_reference_and_capture_formats(self):
        points = [(1, 767, 13, 13), (0, 383, 7, 0)]
        observations = [0.25, -0.125]
        expected = []
        for (frame, output_channel, py, px), observation in zip(points, observations):
            products = []
            for channel in range(3):
                for y in range(16):
                    for x in range(16):
                        pixel_axis = (frame, channel, 16 * py + y, 16 * px + x)
                        coefficient_axis = (output_channel, channel, y, x)
                        _set_f32(self.frames, self.frame_shape, pixel_axis, (channel * 7 - y + x) / 11)
                        _set_f32(self.weights, self.weight_shape, coefficient_axis, (2 * y - x - 3) / 19)
                        pixel = _get_exact(self.frames, self.frame_shape, pixel_axis)
                        coefficient = _get_exact(self.weights, self.weight_shape, coefficient_axis)
                        products.append(pixel * coefficient)
            _set_f32(self.outputs, self.output_shape, (frame, output_channel, py, px), observation)
            expected.append((sum(products), sum(map(abs, products))))

        rows = self.audit(points)
        self.assertEqual(rows, self.audit(points, [0x3e800000, 0xbe000000]))
        for point, observation, (dot, absolute_sum), row in zip(points, observations, expected, rows):
            difference = Fraction.from_float(observation) - dot
            self.assertEqual(row['coordinate'], list(point))
            self.assertEqual(_dyadic_value(row['observed']), observation)
            self.assertEqual(_dyadic_value(row['exact_dot']), dot)
            self.assertEqual(_dyadic_value(row['signed_error_observed_minus_ideal']), difference)
            self.assertEqual(_dyadic_value(row['absolute_error']), abs(difference))
            self.assertEqual(_dyadic_value(row['sum_absolute_products']), absolute_sum)

    def test_cancellation_and_neighbor_is_outside_selected_patch(self):
        coordinate = (0, 0, 0, 0)
        for channel, y, x, pixel, weight in [(0, 0, 0, 1.5, 2), (2, 15, 15, -3, 1)]:
            _set_f32(self.frames, self.frame_shape, (0, channel, y, x), pixel)
            _set_f32(self.weights, self.weight_shape, (0, channel, y, x), weight)
        _set_f32(self.frames, self.frame_shape, (0, 0, 0, 16), 100.0)
        _set_f32(self.frames, self.frame_shape, (0, 2, 16, 15), 100.0)
        row, = self.audit([coordinate], [0])
        self.assertEqual(_dyadic_value(row['exact_dot']), 0)
        self.assertEqual(_dyadic_value(row['sum_absolute_products']), 6)
        self.assertEqual(_dyadic_value(row['absolute_error']), 0)

    def test_subnormal_product_below_f32_and_observed_negative_zero(self):
        struct.pack_into('<I', self.frames, 0, 1)
        struct.pack_into('<I', self.weights, 0, 1)
        row, = self.audit([(0, 0, 0, 0)], [0x80000000])
        self.assertEqual(row['observed_word_hex'], '0x80000000')
        self.assertEqual(_dyadic_value(row['observed']), 0)
        self.assertEqual(_dyadic_value(row['exact_dot']), Fraction(1, 2 ** 298))
        self.assertEqual(_dyadic_value(row['signed_error_observed_minus_ideal']), Fraction(-1, 2 ** 298))

    def test_nonfinite_and_invalid_capture_fail_closed(self):
        point = (0, 0, 0, 0)
        for coordinates, words in [([point, point], [0, 0]), ([(0, 768, 0, 0)], [0]),
                                   ([(False, 0, 0, 0)], [0]), ([point], [0x7f800000]),
                                   ([point], [True]), ([point], []), ([], [])]:
            with self.subTest(coordinates=coordinates, words=words):
                with self.assertRaises(ValueError):
                    self.audit(coordinates, words)
        with self.assertRaises(ValueError):
            audit_patch_points(frames_raw=bytes(self.frames), weights_raw=bytes(self.weights),
                               coordinates=[point], outputs_raw=bytes(self.outputs), observed_words=[0])
        with self.assertRaises(ValueError):
            audit_patch_points(frames_raw=bytes(self.frames[:-1]), weights_raw=bytes(self.weights),
                               coordinates=[point], observed_words=[0])
        struct.pack_into('<I', self.frames, len(self.frames) - 4, 0x7fc00000)
        with self.assertRaisesRegex(ValueError, 'frames_raw.*nonfinite'):
            self.audit([point], [0])


if __name__ == '__main__':
    unittest.main()
