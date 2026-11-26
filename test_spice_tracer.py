import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from spice_tracer import (
    analyze, clock_inverters, read_cell, resolve_inputs, settle, stable_states,
    target_suggestions, transitions,
)


ROOT = Path(__file__).resolve().parent
NETLIST = ROOT / "examples" / "sky130_fd_sc_hd__dfxtp_1.spice"
RAILS = {"VGND": 0, "VNB": 0, "VPB": 1, "VPWR": 1}


class Sky130DffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.pins, cls.devices = read_cell(NETLIST)

    def phases(self, edge, d, old_q):
        cases = analyze(self.pins, self.devices, RAILS, "CLK", "D", "Q",
                        edge, d, old_q)
        return transitions(cases[0][0], cases)

    def test_output_for_both_edges_and_all_data_and_prior_states(self):
        labels = {(0, 0): "HOLD_0", (0, 1): "RISE",
                  (1, 0): "FALL", (1, 1): "HOLD_1"}
        for edge in ("rise", "fall"):
            for d in (0, 1):
                for old_q in (0, 1):
                    with self.subTest(edge=edge, d=d, old_q=old_q):
                        next_q = d if edge == "rise" else old_q
                        self.assertEqual(
                            self.phases(edge, d, old_q)["Q"],
                            f"{old_q}->{next_q} {labels[old_q, next_q]}",
                        )

    def test_internal_nodes_and_unknown_storage(self):
        rows = self.phases("rise", 0, 1)
        self.assertEqual(len(rows), 18)
        self.assertEqual(rows["A_27_47#"], "1->0 FALL")
        self.assertEqual(rows["A_193_47#"], "0->1 RISE")
        self.assertEqual(rows["A_891_413#"], "1->0 FALL")
        self.assertEqual(rows["A_1059_315#"], "0->1 RISE")
        self.assertEqual(rows["A_592_47#"], "X->1 UNKNOWN")

    def test_unspecified_old_q_preserves_both_transitions(self):
        self.assertEqual(self.phases("rise", 0, None)["Q"],
                         "0->0 HOLD_0 | 1->0 FALL")

    def test_cli_lists_all_mos_terminals(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "spice_tracer.py"), str(NETLIST),
             "--d", "0", "--old-q", "1", "--mos"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(len(self.devices), 24)
        lines = result.stdout.splitlines()
        self.assertEqual(sum(line.startswith(("  D ", "  G ", "  S ", "  B "))
                             for line in lines), 96)
        self.assertIn("  G A_1059_315#      0->1 RISE", lines)

    def test_unknown_dff_state_is_not_assumed(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "spice_tracer.py"), str(NETLIST),
             "--set", "clk=1", "--set", "d=0"],
            check=True, capture_output=True, text=True,
        )
        rows = dict(line.split(maxsplit=1) for line in result.stdout.splitlines()[1:])
        self.assertEqual(rows["CLK"], "X->1 UNKNOWN")
        self.assertEqual(rows["A_27_47#"], "X->0 UNKNOWN")
        self.assertEqual(rows["Q"], "X->X UNKNOWN")

    def test_explicit_rising_edge_captures_data_from_unknown_old_q(self):
        for data in ("0", "1"):
            with self.subTest(data=data):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "spice_tracer.py"), str(NETLIST),
                     "--set", "CLK=RISE", "--set", f"D={data}"],
                    check=True, capture_output=True, text=True,
                )
                rows = dict(line.split(maxsplit=1) for line in result.stdout.splitlines()[1:])
                self.assertEqual(rows["CLK"], "0->1 RISE")
                self.assertEqual(rows["A_27_47#"], "1->0 FALL")
                self.assertEqual(rows["Q"], f"X->{data} UNKNOWN")

    def test_custom_models_and_supply_names(self):
        with tempfile.TemporaryDirectory() as directory:
            netlist = Path(directory) / "inverter.spice"
            netlist.write_text(
                ".subckt inv A Y UNUSED HI LO\n"
                "M0 Y A LO LO my_n\n"
                "M1 Y A HI HI my_p\n"
                ".ends\n"
            )
            result = subprocess.run(
                [sys.executable, str(ROOT / "spice_tracer.py"), str(netlist),
                 "--set", "A=0", "--rail", "HI=1", "--rail", "LO=0",
                 "--model", "MY_N=NMOS", "--model", "my_p=PMOS"],
                check=True, capture_output=True, text=True,
            )
        rows = dict(line.split(maxsplit=1) for line in result.stdout.splitlines()[1:])
        self.assertEqual(rows["Y"], "X->1 UNKNOWN")
        self.assertEqual(rows["UNUSED"], "X->X UNKNOWN")

    def test_target_suggests_data_only_when_clock_edge_captures_it(self):
        for clock, expected in (
            ("RISE", ["  D=0 => Q=0", "  D=1 => Q=1"]),
            ("FALL", ["  No binary assignment of the candidate inputs resolves this node."]),
        ):
            with self.subTest(clock=clock):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "spice_tracer.py"), str(NETLIST),
                     "--set", f"CLK={clock}", "--target", "Q", "--input", "D"],
                    check=True, capture_output=True, text=True,
                )
                self.assertEqual(result.stdout.split("Target Q\n")[1].splitlines(), expected)


class MultiFlopTest(unittest.TestCase):
    def load(self, filename, mos_count):
        _, pins, devices = read_cell(ROOT / "examples" / filename)
        self.assertEqual(len(devices), mos_count)
        return pins, devices

    def test_synchronizer_samples_old_first_stage_on_same_edge(self):
        pins, devices = self.load("sky130_sync2.spice", 48)
        nodes = sorted(set(pins) | {node for mos in devices for node in mos.terminals})
        clocks = clock_inverters(devices, RAILS, "CLK")

        def drives(clock, data):
            values = RAILS | {"CLK": clock, "D": data}
            for node, gate in clocks:
                values[node] = 1 - values[gate]
            return values

        for data in (0, 1):
            initial = list(stable_states(nodes, devices, drives(0, data), {}))
            self.assertEqual({(case["META"], case["Q"]) for case in initial},
                             {(0, 0), (0, 1), (1, 0), (1, 1)})
            for before in initial:
                first = settle(nodes, devices, drives(1, data), before)
                self.assertEqual((first["META"], first["Q"]), (data, before["META"]))
                falling = settle(nodes, devices, drives(0, data), first)
                self.assertEqual(falling["Q"], first["Q"])
                second = settle(nodes, devices, drives(1, data), falling)
                self.assertEqual(second["Q"], data)

    def test_two_bit_flop_captures_each_input_and_shares_clock(self):
        pins, devices = self.load("sky130_mbff2.spice", 44)
        self.assertEqual(clock_inverters(devices, RAILS, "CLK"),
                         [("CLKB", "CLK"), ("CLKBUF", "CLKB")])

        def solve(inputs):
            return resolve_inputs(pins, devices, RAILS, inputs)

        for d0 in (0, 1):
            for d1 in (0, 1):
                for edge in ("RISE", "FALL"):
                    _, after = solve({"CLK": edge, "D0": d0, "D1": d1})[0]
                    expected = (d0, d1) if edge == "RISE" else ("X", "X")
                    self.assertEqual((after["Q0"], after["Q1"]), expected)
        inputs = {"CLK": "RISE", "D0": 0}
        self.assertEqual(target_suggestions("Q1", {"D0", "D1"}, inputs, solve(inputs), solve),
                         [((("D1", 0),), 0), ((("D1", 1),), 1)])


if __name__ == "__main__":
    unittest.main()
