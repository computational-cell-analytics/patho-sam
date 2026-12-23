import os

from torch_em.util.image import load_data
from torch_em.data.datasets.histopathology.tnbc import get_tnbc_paths

from patho_sam.automatic_segmentation import automatic_segmentation_wsi


DATA_FOLDER = "data"


def tnbc_automatic_segmentation(model_type, output_choice):
    """Run the automatic segmentation for an example image from the TNBC dataset.

    See https://doi.org/10.5281/zenodo.1175282 for details on the data.
    """
    image_paths = get_tnbc_paths(os.path.join(DATA_FOLDER, "tnbc"), split="test", download=True)
    image = load_data(image_paths[0], key="raw")[:].transpose(1, 2, 0)  # The model expects channels last.

    automatic_segmentation_wsi(
        input_image=image,
        model_type=model_type,
        output_choice=output_choice,
        tile_shape=None,  # Set a tile shape and a halo for large images, e.g. (384, 384) and (64, 64).
        halo=None,
        view=True,  # Opens the image and the segmentation in napari.
    )


def main():
    # The PathoSAM model. Semantic segmentation is only available for 'vit_b_histopathology'.
    model_type = "vit_b_histopathology"

    # Whether to segment nucleus instances ('instances'), nucleus classes ('semantic') or both ('all').
    output_choice = "all"

    tnbc_automatic_segmentation(model_type, output_choice)


if __name__ == "__main__":
    main()
