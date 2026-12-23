import os
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np


class TestClassWeights(unittest.TestCase):

    def test_extract_class_weights(self):
        from patho_sam.evaluation import class_weights

        instances = np.zeros((2, 16, 16), dtype="uint32")
        semantic = np.zeros((2, 16, 16), dtype="uint8")
        for z, instance_id, class_id in ((0, 1, 1), (0, 2, 1), (1, 1, 2), (1, 2, 5)):
            instances[z, 4 * instance_id] = instance_id
            semantic[z, 4 * instance_id] = class_id

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.h5")
            with h5py.File(path, "w") as f:
                f["labels/instances"] = instances
                f["labels/semantic"] = semantic

            with mock.patch.object(class_weights.histopathology.pannuke, "get_pannuke_paths", return_value=[path]):
                weights = class_weights.extract_class_weights(tmp, dataset="pannuke")
                self.assertEqual(os.listdir(tmp), ["data.h5"])
                class_weights.extract_class_weights(tmp, dataset="pannuke", output_path=tmp)
                self.assertIn("pannuke_class_weights.csv", os.listdir(tmp))

        self.assertEqual(weights, [0.5, 0.25, 0.0, 0.0, 0.25])


if __name__ == "__main__":
    unittest.main()
