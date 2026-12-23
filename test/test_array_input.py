import sys
import unittest
from unittest import mock

import numpy as np
from skimage.data import immunohistochemistry


class TestArrayInput(unittest.TestCase):
    model_type = "vit_b_histopathology"

    def test_segmentation_without_tiling(self):
        from patho_sam.automatic_segmentation import automatic_segmentation_wsi

        image = immunohistochemistry()[:256, :256]
        result = automatic_segmentation_wsi(
            image, model_type=self.model_type, tile_shape=None, halo=None, output_choice="all"
        )
        self.assertEqual(result.shape, (2, 256, 256))
        self.assertGreater(result[0].max(), 0)
        self.assertGreater(result[1].max(), 0)
        self.assertLessEqual(result[1].max(), 5)

    def test_view(self):
        from patho_sam import automatic_segmentation

        image = np.zeros((64, 48, 3), dtype="uint8")
        segmentation = np.zeros((64, 48), dtype="uint32")
        napari = mock.MagicMock()
        with (
            mock.patch.dict(sys.modules, {"napari": napari}),
            mock.patch.object(automatic_segmentation, "get_predictor_and_segmenter", return_value=(None, None)),
            mock.patch.object(
                automatic_segmentation, "automatic_instance_segmentation", return_value=(segmentation, None)
            ),
        ):
            automatic_segmentation.automatic_segmentation_wsi(image, model_type=self.model_type, view=True)

        viewer = napari.Viewer.return_value
        expected = [(64, 48), (32, 24), (16, 12), (8, 6)]
        self.assertEqual([im.shape[:2] for im in viewer.add_image.call_args.args[0]], expected)
        self.assertEqual([labels.shape for labels in viewer.add_labels.call_args.args[0]], expected)

    def test_failed_download(self):
        from patho_sam import semantic_segmentation

        error = ConnectionError("The download failed.")
        with mock.patch.object(semantic_segmentation.util, "get_sam_model", side_effect=error):
            with self.assertRaises(ConnectionError):
                semantic_segmentation.get_semantic_predictor_and_segmenter(self.model_type, device="cpu")


if __name__ == "__main__":
    unittest.main()
