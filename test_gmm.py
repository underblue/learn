from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from cavi_nd import initialize
from gmm import GaussionMixtureModel


class TestSampleDimensions(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'samples.npz'
        self.model = GaussionMixtureModel()

    def test_one_dimensional_samples(self):
        column = np.arange(6, dtype=float)[:, None]
        for data in (column, column.ravel()):
            with self.subTest(shape=data.shape):
                np.savez(self.path, data=data, mu=[0, 4], sigma=[1, 1], choice=[0, 0, 0, 1, 1, 1])
                samples = self.model.load(self.path, keepdims=True)
                np.testing.assert_array_equal(samples, column)
                means, scales, assignments = initialize(samples, 2, rng=np.random.default_rng(1))
                self.assertEqual(means.shape, (2, 1))
                self.assertEqual(scales.shape, (2, 1))
                self.assertEqual(assignments.shape, (6, 2))
                # em.py expects a vector when loading the same file.
                np.testing.assert_array_equal(self.model.load(self.path), column.ravel())

    def test_multidimensional_samples(self):
        for d in (2, 3):
            with self.subTest(d=d):
                data = np.arange(6 * d, dtype=float).reshape(6, d)
                np.savez(self.path, data=data, mu=data[:2], sigma=np.ones((2, d)), choice=[0, 0, 0, 1, 1, 1])
                np.testing.assert_array_equal(self.model.load(self.path, keepdims=True), data)
                np.testing.assert_array_equal(self.model.load(self.path), data)
