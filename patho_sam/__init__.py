import micro_sam


# The PathoSAM models need the SAM1 functionality of micro_sam 1.x.
if int(micro_sam.__version__.split(".")[0]) >= 2:
    raise ImportError(
        f"patho_sam does not support micro_sam {micro_sam.__version__}. "
        "Install a compatible version: 'conda install -c conda-forge \"micro_sam>=1.8.1,<2\"'."
    )
