import tempfile
import unittest
from pathlib import Path

import numpy as np

from andes.plot import TDSData


class TestTDSData(unittest.TestCase):
    def test_single_row_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'case.lst').write_text('0,Time,t\n1,Speed,w\n')
            Path(folder, 'case.csv').write_text('Time,Speed\n0,1.02\n')
            data = TDSData('case.csv', path=folder)
            np.testing.assert_array_equal(data.get_values([0, 1]), [[0, 1.02]])
