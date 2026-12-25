import os

import pooch

from micro_sam.util import get_cache_directory


def fetch_slide_crop():
    """Download a small crop of the whole-slide image CMU-1, which is under the CC0 1.0 license.

    Returns:
        The path of the downloaded image.
    """
    fname = "histopathology-example-image.tif"
    return pooch.retrieve(
        url="https://huggingface.co/datasets/computational-cell-analytics/micro-samples/resolve/2026.12.1/"
        f"histopathology/{fname}",
        known_hash="edcc96e697bf3eb11cc907b440bd3cbe2d6dc889fbf009ca4c1c584d566041bd",
        fname=fname,
        path=os.path.join(get_cache_directory(), "sample_data"),
    )
