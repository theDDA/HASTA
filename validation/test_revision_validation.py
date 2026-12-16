import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

import accuracy_compare as accuracy
from gpu_tdse.postpass._postpass_common import trapezoid_time_weights


class LaserMetadataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = [Path(tmp.name) / name for name in ('surface', 'coulomb')]
        self.config = dict.fromkeys(
            (*accuracy.LASER_KEYS, *accuracy.TARGET_KEYS,
             *accuracy.HAMILTONIAN_KEYS, *accuracy.NUMERICS_KEYS), 0)
        self.config.update(
            polarisation='elliptical', initial_state='3p',
            envelope='flat-top-sin2', ramp_cycles=2,
            laser2=[650, 1e14, 24, 0],
            laser2_envelope='flat-top-sin2', laser2_ramp_cycles=4)

    def compare(self, second):
        for run, config in zip(self.runs, (self.config, second)):
            (run / 'propagation').mkdir(exist_ok=True, parents=True)
            (run / 'propagation/run_config.json').write_text(json.dumps(config))
        return accuracy.compare_metadata(*self.runs)

    def test_matching_ramps(self):
        result = self.compare(self.config)
        self.assertEqual(result['laser']['ramp_cycles'], 2)
        self.assertEqual(result['laser']['laser2_ramp_cycles'], 4)

    def test_different_ramps_rejected(self):
        for key in ('ramp_cycles', 'laser2_ramp_cycles'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.compare(dict(self.config, **{key: 1}))

    def test_missing_active_ramp_rejected(self):
        second = dict(self.config)
        del second['laser2_ramp_cycles']
        with self.assertRaisesRegex(KeyError, 'laser2_ramp_cycles'):
            self.compare(second)

    def test_inactive_ramps_do_not_change_field(self):
        self.config.update(envelope='sin2', laser2_envelope='sin2')
        result = self.compare(dict(self.config, ramp_cycles=1, laser2_ramp_cycles=1))
        self.assertNotIn('ramp_cycles', result['laser'])
        self.assertNotIn('laser2_ramp_cycles', result['laser'])


class TimeQuadratureTests(unittest.TestCase):
    def test_constant_and_linear_integrals(self):
        for count in (2, 3, 101):
            t = np.linspace(0, 3, count)
            w = trapezoid_time_weights(t)
            assert_allclose(w.sum(), 3)
            assert_allclose(w @ t, 4.5)

    def test_complex_windowed_integral(self):
        t = np.linspace(0, 4, 101)
        signal = (1 + t) * np.exp(2j * t)
        for window in (np.ones_like(t), np.hanning(len(t))):
            actual = np.sum(trapezoid_time_weights(t) * window * signal)
            expected = np.sum(np.diff(t) * (
                (window * signal)[:-1] + (window * signal)[1:]) / 2)
            assert_allclose(actual, expected, atol=1e-14)

    def test_selected_interval_endpoints(self):
        t = np.linspace(0, 4, 101)[:61]
        signal = np.zeros_like(t)
        signal[[0, -1]] = [2, 3]
        assert_allclose(trapezoid_time_weights(t) @ signal, .1)


if __name__ == '__main__':
    unittest.main()
