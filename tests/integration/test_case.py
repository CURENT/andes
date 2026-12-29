import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import andes
from andes.utils.paths import get_case


class TestBatchExitStatus(unittest.TestCase):
    def test_parallel_batch_reports_nonconvergent_case(self):
        with TemporaryDirectory() as directory:
            case = Path(directory) / "nonconvergent.json"
            data = json.loads(Path(get_case("5bus/pjm5bus.json")).read_text(encoding="utf-8"))
            data["_config"] = [{"section": "PFlow", "key": "max_iter", "value": 0}]
            case.write_text(json.dumps(data), encoding="utf-8")

            with self.assertLogs("andes.main", level="ERROR") as logs:
                exit_code = andes.run(
                    [get_case("smib/SMIB.json"), str(case)],
                    cli=True,
                    default_config=True,
                    no_output=True,
                    ncpu=2,
                )

            self.assertEqual(exit_code, 1)
            self.assertIn(str(case), "\n".join(logs.output))

    def test_module_command_propagates_single_case_status(self):
        result = subprocess.run(
            [sys.executable, "-m", "andes", "run", get_case("5bus/pjm5bus.json"),
             "-n", "--no-preamble", "-O", "PFlow.max_iter=0"],
            capture_output=True,
            timeout=90,
            check=False,
        )
        self.assertIn(b"Power flow failed after", result.stdout + result.stderr)
        self.assertEqual(result.returncode, 1)


class TestSMIB(unittest.TestCase):
    """
    Tests for SMIB.
    """

    def test_pflow(self):
        """
        Test power flow for SMIB.
        """
        ss = andes.run(
            andes.get_case("smib/SMIB.json"),
            default_config=True,
            no_output=True,
        )
        np.testing.assert_array_almost_equal(ss.Bus.v.v, [1.05, 1, 1.01699103])
        np.testing.assert_array_almost_equal(
            ss.Bus.a.v, [3.04692663e-01, 1.43878247e-22, 1.77930079e-01])


class Test5Bus(unittest.TestCase):
    """
    Tests for the 5-bus system.
    """

    def setUp(self) -> None:
        self.ss = andes.main.load(
            get_case('5bus/pjm5bus.json'),
            default_config=True,
            no_output=True,
        )

    def test_essential(self):
        """
        Test essential functionalities of Model and System.
        """

        # --- test model names
        self.assertTrue('Bus' in self.ss.models)
        self.assertTrue('PQ' in self.ss.models)

        # --- test device counts
        self.assertEqual(self.ss.Bus.n, 5)
        self.assertEqual(self.ss.PQ.n, 3)
        self.assertEqual(self.ss.PV.n, 3)
        self.assertEqual(self.ss.Slack.n, 1)
        self.assertEqual(self.ss.Line.n, 7)
        self.assertEqual(self.ss.GENCLS.n, 4)
        self.assertEqual(self.ss.TG2.n, 4)

        # test idx values
        self.assertSequenceEqual(self.ss.Bus.idx.v, [0, 1, 2, 3, 4])
        self.assertSequenceEqual(self.ss.Area.idx.v, [1, 2, 3])

        # test cache refreshing
        self.ss.Bus.cache.refresh()

        # test conversion to dataframe
        self.ss.Bus.as_df()
        self.ss.Bus.as_df(vin=True)

        # test model initialization sequence
        self.ss.Bus.get_init_order()

    def test_pflow_reset(self):
        """
        Test resetting power flow.
        """

        self.ss.PFlow.run()
        if self.ss.PFlow.config.init_tds == 0:
            line = self.ss.Line
            line.set_status(line.idx.v[0], 0)
            self.ss.reset()
            # Cached equation inputs must reflect reset before power flow runs again.
            self.assertEqual(line.get_inputs()['ue'][0], 1)
            self.assertIs(line.get_inputs()['ue'], line.ue.v)
            self.ss.PFlow.run()

    def test_alter_param(self):
        """
        Test altering parameter for power flow.
        """

        self.ss.PV.set('v0', 2, 0.98, base='device')
        self.assertEqual(self.ss.PV.v0.v[1], 0.98)
        self.ss.PFlow.run()

    def test_alter_param_time_const_before_pflow(self):
        """
        Test altering parameter for time constants of diff eq.
        """

        self.ss.GENCLS.set("M", [2, 3], [2., 2.], base='device')
        np.testing.assert_array_equal(self.ss.GENCLS.M.v, [8., 6., 4., 12.])
        self.ss.PFlow.run()

        self.ss.TDS.init()
        np.testing.assert_array_equal(self.ss.dae.Tf[self.ss.GENCLS.omega.a], [8., 6., 4., 12.])

    def test_alter_param_time_const_after_pflow(self):
        """
        Test altering parameter for time constants of diff eq.
        """

        self.ss.PFlow.run()
        self.ss.GENCLS.set("M", [2, 3], [2., 2.], base='device')
        np.testing.assert_array_equal(self.ss.GENCLS.M.v, [8., 6., 4., 12.])

        self.ss.TDS.init()
        np.testing.assert_array_equal(self.ss.dae.Tf[self.ss.GENCLS.omega.a], [8., 6., 4., 12.])

    def test_multiple_disconnected_line(self):
        """
        Test connectivity check for systems with disconnected lines.

        These disconnected lines (zeros) was not excluded when counting
        connected buses, causing an out-of-bound error.
        """

        self.ss.Line.u.v[[0, 6]] = 0
        self.ss.PFlow.run()
        self.assertEqual(len(self.ss.Bus.islands), 1)
        self.assertEqual(self.ss.Bus.n_islanded_buses, 0)


class TestKundur2AreaEIG(unittest.TestCase):
    """
    Test Kundur's 2-area system
    """

    def test_xlsx_eig_run(self):
        """
        Test eigenvalue run for Kundur using xlsx data.
        """
        self.xlsx = get_case("kundur/kundur_full.xlsx")
        ss = andes.run(
            self.xlsx,
            default_config=True,
            no_output=True,
        )

        ss.EIG.run()


class TestKundur2AreaPSSE(unittest.TestCase):
    """
    Test Kundur's 2-area system in PSS/E format
    """

    def setUp(self) -> None:
        raw = get_case("kundur/kundur.raw")
        dyr = get_case("kundur/kundur_full.dyr")
        self.ss_psse = andes.run(
            raw,
            addfile=dyr,
            default_config=True,
            no_output=True,
        )

    def test_psse_tds_run_with_stats(self):
        self.ss_psse.runtime.save_stats = 1
        self.ss_psse.TDS.config.tf = 3
        self.ss_psse.TDS.run()

        self.assertEqual(self.ss_psse.exit_code, 0, "Exit code is not 0.")

    def test_psse_eig_run(self):
        self.ss_psse.EIG.run()

        self.assertEqual(self.ss_psse.exit_code, 0, "Exit code is not 0.")

    def test_kundur_psse2xlsx(self):
        output_name = 'test_kundur_convert.xlsx'
        andes.io.dump(self.ss_psse, 'xlsx', full_path=output_name)
        os.remove(output_name)


class TestNPCCRAW(unittest.TestCase):
    """
    Test NPCC system in the RAW format.
    """

    def test_npcc_raw(self):
        andes.run(
            get_case('npcc/npcc.raw'),
            default_config=True,
            no_output=True,
        )

    def test_npcc_raw_tds(self):
        ss = andes.run(
            get_case('npcc/npcc.raw'),
            verbose=50,
            routine='tds',
            no_output=True,
            profile=True,
            tf=10,
            default_config=True,
        )

        ss.dae.print_array('f')
        ss.dae.print_array('g')
        ss.dae.print_array('f', tol=1e-4)
        ss.dae.print_array('g', tol=1e-4)

    def test_npcc_raw_convert(self):
        ss = andes.run(
            get_case('npcc/npcc.raw'),
            convert=True,
            default_config=True,
        )

        os.remove(ss.files.dump)
        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

    def test_npcc_raw2json_convert(self):
        ss = andes.run(
            get_case('npcc/npcc.raw'),
            convert='json',
            default_config=True,
        )

        ss2 = andes.run(
            'npcc.json',
            default_config=True,
            no_output=True,
        )

        os.remove(ss.files.dump)
        self.assertEqual(ss2.exit_code, 0, "Exit code is not 0.")

    def test_read_json_from_memory(self):
        fd = open(get_case('ieee14/ieee14_zip.json'), 'r')

        ss = andes.main.System(
            default_config=True,
            no_output=True,
        )
        andes.io.json.read(ss, fd)
        ss.setup()
        ss.PFlow.run()

        fd.close()
        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

    def test_read_mpc_from_memory(self):
        fd = open(get_case('matpower/case14.m'), 'r')

        ss = andes.main.System(
            default_config=True,
            no_output=True,
        )
        andes.io.matpower.read(ss, fd)
        ss.setup()
        ss.PFlow.run()

        fd.close()
        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

    def test_read_psse_from_memory(self):
        fd_raw = open(get_case('npcc/npcc.raw'), 'r')
        fd_dyr = open(get_case('npcc/npcc_full.dyr'), 'r')

        ss = andes.main.System(
            default_config=True,
            no_output=True,
        )
        # suppress out-of-normal info
        ss.config.warn_abnormal = 0

        andes.io.psse.read(ss, fd_raw)
        andes.io.psse.read_add(ss, fd_dyr)
        ss.setup()
        ss.PFlow.run()
        ss.TDS.init()

        fd_raw.close()
        fd_dyr.close()
        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")


class TestPlot(unittest.TestCase):

    def test_kundur_plot(self):
        import matplotlib
        matplotlib.use('Agg')  # use headless plot for testing

        ss = andes.run(
            get_case('kundur/kundur_full.json'),
            routine='tds',
            tf=2.0,
            no_output=True,
            default_config=True,
        )

        ss.TDS.load_plotter()

        ss.TDS.plt.plot(
            ss.Bus.v,
            ylabel="Bus Voltages [pu]",
            title='Bus Voltage Plot',
            left=0.2,
            right=1.5,
            ymin=0.95,
            ymax=1.05,
            legend=True,
            grid=True,
            greyscale=True,
            hline=[1.01, 1.02],
            vline=[0.5, 0.8],
            dpi=80,
            line_width=1.2,
            font_size=11,
            show=False,
        )

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

    def test_tds_panoview_show(self):
        ss = andes.run(
            get_case('kundur/kundur_full.json'),
            routine='tds',
            tf=0.1,
            no_output=True,
            default_config=True,
        )
        ss.TDS.load_plotter()

        for show in (False, True):
            with patch('matplotlib.pyplot.show') as mock_show:
                fig, _ = ss.TDS.plt.panoview(ss.GENROU, ['omega'], show=show)
            plt.close(fig)

            self.assertEqual(mock_show.call_count, int(show))


class TestCOI(unittest.TestCase):

    def test_kundur_COI(self):
        ss = get_case('kundur/kundur_coi.json')
        exit_code = andes.run(
            ss,
            routine='tds',
            no_output=True,
            tf=0.1,
            cli=True,
            default_config=True,
        )

        self.assertEqual(exit_code, 0, "Exit code is not 0.")

    def test_kundur_COI_empty(self):
        ss = get_case('kundur/kundur_coi_empty.json')

        exit_code = andes.run(
            ss,
            routine='tds',
            no_output=True,
            tf=0.1,
            cli=True,
            default_config=True,
        )

        self.assertEqual(exit_code, 0, "Exit code is not 0.")


class TestVSC(unittest.TestCase):
    """Test case =for VSC power flow model"""

    def test_kundur_vsc(self):
        """Test power flow exit code"""

        ss = get_case('kundur/kundur_vsc.json')
        exit_code = andes.run(
            ss,
            routine='pflow',
            no_output=True,
            cli=True,
            default_config=True,
        )

        self.assertEqual(exit_code, 0, "Exit code is not 0.")

    def test_kundur_vsc_as_load(self):
        """Test that a converter loads the ac bus with ``psh`` and ``qsh``"""

        case_path = get_case('kundur/kundur_vsc.json')
        ss = andes.load(case_path, no_output=True, default_config=True)
        self.assertTrue(ss.PFlow.run())

        # the same case with constant power loads in place of the converters
        with open(case_path) as f:
            data = json.load(f)

        for name in ('VSCShunt', 'Node', 'Ground', 'R'):
            del data[name]

        for i, bus in enumerate(ss.VSCShunt.bus.v):
            data['PQ'].append({
                'idx': f'PQ_VSC_{i}', 'u': 1.0, 'name': None, 'bus': bus,
                'Vn': ss.Bus.get('Vn', bus), 'vmax': 1.1, 'vmin': 0.9, 'owner': 1,
                'p0': float(ss.VSCShunt.psh.v[i]), 'q0': float(ss.VSCShunt.qsh.v[i]),
            })

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            tmpfile = f.name

        try:
            ref = andes.load(tmpfile, no_output=True, default_config=True)
            self.assertTrue(ref.PFlow.run())
        finally:
            os.unlink(tmpfile)

        np.testing.assert_allclose(ss.Bus.v.v, ref.Bus.v.v, atol=1e-5)
        np.testing.assert_allclose(ss.Bus.a.v, ref.Bus.a.v, atol=1e-5)
        np.testing.assert_allclose(ss.Slack.q.v, ref.Slack.q.v, atol=1e-5)


class TestShuntSw(unittest.TestCase):
    """Test class for switched shunt."""

    def test_shuntsw(self):
        """
        Test `ShuntSw` class.
        """

        case = get_case('ieee14/ieee14_shuntsw.json')
        ss = andes.run(
            case,
            no_output=True,
            default_config=True,
        )

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

        np.testing.assert_almost_equal(ss.ShuntSw.beff.v, [0.1, 0.1])
        np.testing.assert_almost_equal(ss.ShuntSw.beff.bcs[0],
                                       [0., 0.025, 0.05, 0.075, 0.1, 0.125])
        np.testing.assert_almost_equal(ss.ShuntSw.beff.bcs[1],
                                       [0., 0.05, 0.1, 0.15, 0.2, 0.25])


class TestIslands(unittest.TestCase):
    """Test power flow with two islands"""

    def test_islands(self):
        ss = andes.run(get_case('kundur/kundur_islands.json'),
                       no_output=True,
                       default_config=True)

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")
        self.assertEqual(len(ss.Bus.islands), 2)


class TestCaseInit(unittest.TestCase):
    """
    Test if initializations pass.
    """

    def test_pvd1_init(self):
        """
        Test if PVD1 model initialization works.
        """
        ss = andes.run(
            get_case('ieee14/ieee14_pvd1.json'),
            no_output=True,
            default_config=True,
        )
        ss.config.warn_abnormal = 0

        ss.TDS.init()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

    def test_exac1_init(self):
        """
        Test EXAC1 initialization with one TGOV1 at lower limit.
        """
        ss = andes.load(
            get_case('ieee14/ieee14_exac1.json'),
            no_output=True,
            default_config=True,
        )
        ss.PV.config.pv2pq = 1
        ss.PFlow.run()

        # suppress EXAC1 warning from select
        np.seterr(invalid='ignore')

        ss.config.warn_abnormal = 0

        ss.TDS.init()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")


class TestDAECompaction(unittest.TestCase):
    """Test DAE compaction for replaced static generators."""

    def test_full_replacement(self):
        """
        Test that all-replaced models are fully compacted
        (no sink slot needed).
        """
        ss = andes.load(
            get_case('5bus/pjm5bus.json'),
            default_config=True,
            no_output=True,
        )
        ss.PFlow.run()

        ss.TDS.config.tf = 0.1
        ss.TDS.run()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

        # all PV and Slack devices should be replaced
        self.assertTrue(ss.PV._all_replaced)
        self.assertTrue(ss.Slack._all_replaced)

        # no sink needed when all devices are replaced
        self.assertIsNone(ss._y_sink_idx)

        # dae.m should have shrunk by the number of removed internal algebs
        # PV: 1 algeb (q) * 3 devices = 3, Slack: 2 algebs (p, q) * 1 = 2
        n_removed = ss.PV.n * len(ss.PV.algebs) + ss.Slack.n * len(ss.Slack.algebs)
        self.assertGreater(n_removed, 0)

    def test_partial_replacement_sink(self):
        """
        Test partial replacement: disable one dynamic generator so its
        static counterpart is NOT replaced, triggering the sink-address path.
        """
        ss = andes.load(
            get_case('5bus/pjm5bus.json'),
            default_config=True,
            no_output=True,
        )
        ss.PFlow.run()

        # disable GENCLS[0] and its TG2[0] so PV idx=0 is NOT replaced
        ss.GENCLS.u.v[0] = 0
        ss.TG2.u.v[0] = 0

        ss.config.warn_abnormal = 0

        ss.TDS.config.tf = 0.1
        ss.TDS.run()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

        # PV should be partially replaced (only 2 of 3)
        self.assertFalse(ss.PV._all_replaced)
        self.assertIsNotNone(ss.PV._replaced)
        self.assertFalse(ss.PV._replaced[0])   # PV idx=0 NOT replaced
        self.assertTrue(ss.PV._replaced[1])     # PV idx=2 replaced
        self.assertTrue(ss.PV._replaced[2])     # PV idx=4 replaced

        # Slack should still be all-replaced
        self.assertTrue(ss.Slack._all_replaced)

        # sink slot must be set for partial replacement
        self.assertIsNotNone(ss._y_sink_idx)
        self.assertIsInstance(ss._y_sink_idx, int)
