"""CPU-only HHG regression checks: PYTHONPATH=src python -m unittest discover -s validation -p test_hhg_vector.py."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from gpu_tdse.cli.hhg import run_hhg_spectrum


class VectorHHGTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.t = np.arange(256) * (2 * np.pi / 256)
        (self.root / 'run_config.json').write_text(json.dumps(
            {'omega0_au': 1., 'pulse_end_au': 3.}))

    def record(self, x, y, z=None):
        data = dict(t_au=self.t, accel_x=x, accel_y=y)
        if z is not None:
            data['accel_z'] = z
        np.savez(self.root / 'hhg_record_elliptical.npz', **data)

    def spectrum(self, **kwargs):
        with np.load(run_hhg_spectrum(self.root, **kwargs)) as result:
            return dict(result)

    def test_circular_phase_and_power(self):
        self.record(np.cos(5*self.t), np.sin(5*self.t))
        s = self.spectrum()
        assert_allclose(s['amplitude_x'][5], np.pi, atol=1e-13)
        assert_allclose(s['amplitude_y'][5], -1j*np.pi, atol=1e-13)
        assert_allclose(s['S_plus'][5], 2*np.pi**2)
        self.assertLess(s['S_minus'][5], 1e-25)
        assert_allclose(s['S'], s['S_plus'] + s['S_minus'], atol=1e-25)
        assert_allclose(s['S_z'], 0)
        self.assertEqual(s['time_range'], 'full')

    def test_rotation_and_three_components(self):
        x, y, z = np.cos(3*self.t), .4*np.sin(5*self.t), .2*np.cos(7*self.t)
        self.record(x, y, z)
        original = self.spectrum()
        angle = .73
        self.record(np.cos(angle)*x - np.sin(angle)*y,
                    np.sin(angle)*x + np.cos(angle)*y, z)
        rotated = self.spectrum()
        assert_allclose(original['S'], rotated['S'], atol=1e-25)
        assert_allclose(original['S_z'][7], (.2*np.pi)**2)

    def test_pulse_and_window_match_direct_sum(self):
        x = np.cos(3*self.t)
        self.record(x, x*0)
        for window in ('none', 'hann', 'blackman-harris'):
            s = self.spectrum(time_range='pulse', window=window)
            n = np.arange(len(x))
            w = {'none': np.ones_like(x), 'hann': np.hanning(len(x)),
                 'blackman-harris': .35875-.48829*np.cos(2*np.pi*n/255)
                 +.14128*np.cos(4*np.pi*n/255)-.01168*np.cos(6*np.pi*n/255)}[window]
            expected = np.sum(x*w*(self.t <= 3)*np.exp(-3j*self.t))*(self.t[1]-self.t[0])
            assert_allclose(s['amplitude_x'][3], expected, atol=1e-13)

    def test_scalar_matches_vector_full(self):
        x = np.cos(5*self.t)
        self.record(x, x*0)
        vector = self.spectrum()
        (self.root / 'hhg_record_elliptical.npz').unlink()
        np.savez(self.root / 'hhg_record.npz', t_au=self.t, accel=x,
                 velocity_fd=np.zeros_like(x), dt_au=self.t[1]-self.t[0])
        scalar = self.spectrum(time_range='full')
        assert_allclose(scalar['S'], vector['S'], atol=0)

    def test_reject_scalar_truncation_and_bad_records(self):
        self.record(self.t, self.t)
        with self.assertRaisesRegex(ValueError, 'simultaneous'):
            self.spectrum(time_range='infinite-time')
        self.record(self.t[:-1], self.t)
        with self.assertRaisesRegex(ValueError, 'accel_x'):
            self.spectrum()
        self.t[10] += .001
        self.record(self.t, self.t)
        with self.assertRaisesRegex(ValueError, 'uniformly'):
            self.spectrum()


if __name__ == '__main__':
    unittest.main()
