import importlib
import unittest
from unittest import mock

import patho_sam


class TestCompatibility(unittest.TestCase):

    def test_micro_sam_version(self):
        for version in ("1.9.2", "1.10.0"):
            with mock.patch("micro_sam.__version__", version):
                importlib.reload(patho_sam)

        for version in ("2.0.0.dev0", "2.0.0a1", "2.0.2", "10.0.0"):
            with mock.patch("micro_sam.__version__", version):
                with self.assertRaisesRegex(ImportError, "does not support micro_sam"):
                    importlib.reload(patho_sam)


if __name__ == "__main__":
    unittest.main()
