"""
Tests for the xlsx reader and writer.
"""

import io
import os
import tempfile
import unittest
import warnings

import andes
from andes.io import xlsx
from andes.shared import pd
from andes.system import System


def _case_with_empty_row(case, sheet):
    """
    Return an in-memory copy of an xlsx case with an empty row inserted
    after the first row of ``sheet``.
    """
    sheets = pd.read_excel(case, sheet_name=None, index_col=None, engine='openpyxl')

    # reindexing with a label that does not exist inserts a row of NaN
    df = sheets[sheet]
    sheets[sheet] = df.reindex([df.index[0], -1, *df.index[1:]])

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    buffer.seek(0)

    return buffer


class TestXlsxRead(unittest.TestCase):
    """
    Test reading xlsx files.
    """

    def setUp(self) -> None:
        self.buffer = _case_with_empty_row(andes.get_case('5bus/pjm5bus.xlsx'), 'PQ')

    def test_empty_rows_skipped(self):
        """
        Rows with all cells empty do not add devices.
        """
        ss = System(default_config=True, no_output=True)
        xlsx.read(ss, self.buffer)

        self.assertEqual(ss.PQ.n, 3)
        self.assertEqual(len(ss.df_in['PQ']), 3)
        self.assertFalse(ss.df_in['PQ'].isna().all(axis=1).any())

    def test_no_deprecation_warning(self):
        """
        Reading does not trigger deprecation warnings in ANDES code, such as
        the one for the ``inplace`` keyword of ``DataFrame.dropna`` in pandas 3.1.
        """
        ss = System(default_config=True, no_output=True)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', category=DeprecationWarning, module='andes')
            warnings.filterwarnings('error', category=FutureWarning, module='andes')
            xlsx.read(ss, self.buffer)

        self.assertEqual(ss.PQ.n, 3)


class TestXlsxWrite(unittest.TestCase):
    """
    Test writing xlsx files.
    """

    def test_equals_sign_kept(self):
        """
        The ``=`` method of ``Alter`` is written as text, not as a formula.
        """
        ss = andes.load(andes.get_case('ieee14/ieee14_alter.xlsx'),
                        default_config=True, no_output=True)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'ieee14_alter.xlsx')
            xlsx.write(ss, path)
            written = pd.read_excel(path, sheet_name='Alter', engine='openpyxl')

        self.assertEqual(list(written['method']), ['+', '='])
