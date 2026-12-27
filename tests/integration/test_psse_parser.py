"""
Tests for PSS/E parser.
"""

import io
import os
import unittest

import numpy as np
import yaml

import andes
from andes.io import psse
from andes.system import System


class TestPSSEParser(unittest.TestCase):
    """
    Test PSSE parsers.
    """

    def test_sort_models(self):
        """
        Test sort_models.
        """

        system = System()

        dirname = os.path.dirname(os.path.dirname(__file__))
        with open(f"{dirname}/../andes/io/psse-dyr.yaml", "r") as f:
            dyr_yaml = yaml.full_load(f)
        psse.sort_psse_models(dyr_yaml, system)

    def test_3wxfr(self):
        """
        Test three winding transformer parsing.
        """

        ss = andes.load(andes.get_case("wscc9/wscc9_3wxfr.raw"), setup=True)

        hv_bus = 4  # high voltage bus
        area_hv = ss.Bus.get(src="area", attr="v", idx=hv_bus)
        zone_hv = ss.Bus.get(src="zone", attr="v", idx=hv_bus)
        owner_hv = ss.Bus.get(src="owner", attr="v", idx=hv_bus)

        star_bus = 10  # created star bus
        area_star = ss.Bus.get(src="area", attr="v", idx=star_bus)
        zone_hv = ss.Bus.get(src="zone", attr="v", idx=star_bus)
        owner_hv = ss.Bus.get(src="owner", attr="v", idx=star_bus)

        self.assertEqual(area_hv, area_star)
        self.assertEqual(zone_hv, zone_hv)
        self.assertEqual(owner_hv, owner_hv)

    def test_xfmr_winding_voltage(self):
        """
        Test that the same winding voltages can be given with any CW code.
        """

        with open(andes.get_case("wscc9/wscc9_3wxfr.raw")) as f:
            raw = f.read()

        def read_tap(record, cw, windings):
            """Set CW, WINDV and NOMV of a transformer and return the tap ratios."""
            lines = raw.splitlines()
            pos = next(i for i, line in enumerate(lines) if line.startswith(record))
            lines[pos] = lines[pos].replace("'1 ',1,1,1", f"'1 ',{cw},1,1")
            for i, (windv, nomv) in enumerate(windings, start=pos + 2):
                lines[i] = ",".join([str(windv), str(nomv)] + lines[i].split(",")[2:])

            ss = System()
            psse.read(ss, io.StringIO("\n".join(lines)))
            return ss.Line.tap.v

        # buses 4, 5 and 6 are 230 kV, and bus 1 is 16.5 kV
        two_winding = {
            1: [(1.02, 230), (0.96, 16.5)],
            2: [(234.6, 230), (15.84, 16.5)],
            3: [(1.173, 200), (0.99, 16)],
        }
        three_winding = {
            1: [(1.05, 230), (0, 230), (0.98, 230)],
            2: [(241.5, 230), (0, 230), (225.4, 230)],
            3: [(1.05, 0), (0, 230), (1.127, 200)],
        }

        for cw in (1, 2, 3):
            with self.subTest(cw=cw):
                tap = read_tap("    4,    1,", cw, two_winding[cw])
                np.testing.assert_allclose(tap[-6], 1.02 / 0.96)

                tap = read_tap("    4,    5,    6,", cw, three_winding[cw])
                np.testing.assert_allclose(tap[-3:], [1.05, 1.0, 0.98])
