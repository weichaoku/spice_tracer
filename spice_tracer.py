"""Two-snapshot logic analysis of small, flat CMOS cells."""

import argparse
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path


SKY130_MODELS = {
    "sky130_fd_pr__nfet_01v8": 1,
    "sky130_fd_pr__pfet_01v8_hvt": 0,
}


@dataclass(frozen=True)
class Mos:
    name: str
    drain: str
    gate: str
    source: str
    bulk: str
    on_gate: int

    @property
    def terminals(self):
        return self.drain, self.gate, self.source, self.bulk


def read_cell(path, model_types=None):
    models = SKY130_MODELS | (model_types or {})
    lines = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+"):
            if not lines:
                raise ValueError("Continuation without a preceding line")
            lines[-1] += " " + line[1:]
        else:
            lines.append(line)
    if (len(lines) < 2 or lines[0].split()[0].lower() != ".subckt"
            or lines[-1].split()[0].lower() != ".ends"):
        raise ValueError("Expected a single flat .subckt")
    _, name, *pins = lines[0].split()
    devices = []
    for line in lines[1:-1]:
        fields = line.split()
        if len(fields) < 6 or fields[0][0].upper() not in {"M", "X"}:
            raise ValueError(f"Unsupported device or directive: {line}")
        instance, drain, gate, source, bulk, model = fields[:6]
        if model.lower() not in models:
            raise ValueError(f"Unsupported MOS model: {model}")
        devices.append(Mos(instance, drain.upper(), gate.upper(), source.upper(),
                           bulk.upper(), models[model.lower()]))
    if not devices:
        raise ValueError("No MOS devices found")
    return name, tuple(pin.upper() for pin in pins), devices


def components(nodes, devices, gates, include_unknown=False):
    """Find components of the bidirectional source/drain graph."""
    parents = dict(zip(nodes, nodes))

    def root(node):
        while node != parents[node]:
            node = parents[node]
        return node

    for mos in devices:
        gate = gates[mos.gate]
        if gate == mos.on_gate or (include_unknown and gate == "X"):
            parents[root(mos.drain)] = root(mos.source)
    groups = {}
    for node in nodes:
        groups.setdefault(root(node), []).append(node)
    return groups.values()


def stable_states(nodes, devices, drives, observations):
    """Enumerate gate assignments and reject any inconsistent drive path."""
    free_gates = sorted({mos.gate for mos in devices} - drives.keys())
    if len(free_gates) > 18:
        raise ValueError("Initial state enumeration supports at most 18 undriven gates")
    for bits in product((0, 1), repeat=len(free_gates)):
        gates = drives | dict(zip(free_gates, bits))
        state = {}
        for group in components(nodes, devices, gates):
            driver_values = {drives[node] for node in group if node in drives}
            if len(driver_values) > 1:
                break
            if driver_values:
                value = driver_values.pop()
                if any(node in gates and gates[node] != value for node in group):
                    break
            else:
                value = "X"
            state.update(dict.fromkeys(group, value))
        else:
            if all(state[node] == value for node, value in observations.items()):
                yield state


def clock_inverters(devices, rails, clock):
    """Recognize complementary rail-to-rail inverters in the clock tree."""
    clock_nodes = {clock}
    inverters = []
    loads = {}
    for mos in devices:
        for node in {mos.drain, mos.source} - rails.keys():
            loads.setdefault(node, []).append(mos)
    while True:
        for output, pair in loads.items():
            if output in clock_nodes or len(pair) != 2:
                continue
            first, second = pair
            if first.gate != second.gate or first.gate not in clock_nodes:
                continue
            if {mos.on_gate for mos in pair} != {0, 1}:
                continue
            if all(rails.get(mos.source if mos.drain == output else mos.drain)
                   == 1 - mos.on_gate for mos in pair):
                inverters.append((output, first.gate))
                clock_nodes.add(output)
                break
        else:
            return inverters


def settle(nodes, devices, drives, previous):
    """Resolve ideal switches in discrete steps until the node values stabilize."""
    state = previous | drives
    seen = set()
    while tuple(state[node] for node in nodes) not in seen:
        seen.add(tuple(state[node] for node in nodes))
        resolved = {}
        for group in components(nodes, devices, state):
            driven = {drives[node] for node in group if node in drives}
            retained = {state[node] for node in group}
            values = driven or retained
            value = next(iter(values)) if len(values) == 1 else "X"
            resolved.update(dict.fromkeys(group, value))
        for group in components(nodes, devices, state, include_unknown=True):
            if len({resolved[node] for node in group}) > 1:
                resolved.update(dict.fromkeys(group, "X"))
        resolved.update(drives)
        if resolved == state:
            return state
        state = resolved
    raise ValueError("Switch network did not settle under the ideal clock model")


def analyze(pins, devices, rails, clock, data, output, edge, data_value, old_q):
    nodes = sorted(set(pins) | {node for mos in devices for node in mos.terminals})
    missing = (set(rails) | {clock, data, output}) - set(pins)
    if missing:
        raise ValueError(f"Pins absent from .subckt: {', '.join(sorted(missing))}")
    if len(set(rails) | {clock, data, output}) != len(rails) + 3:
        raise ValueError("Clock, data, output and supply pins must be distinct")
    before_clk, after_clk = (0, 1) if edge == "rise" else (1, 0)
    before_drives = rails | {data: data_value, clock: before_clk}
    after_drives = rails | {data: data_value, clock: after_clk}
    for node, gate in clock_inverters(devices, rails, clock):
        after_drives[node] = 1 - after_drives[gate]
    observations = {} if old_q is None else {output: old_q}
    # Different assignments to electrically floating gates can yield the
    # same observable pre-edge state.
    before_states = {
        tuple(state[node] for node in nodes)
        for state in stable_states(nodes, devices, before_drives, observations)
    }
    if not before_states:
        raise ValueError("No consistent pre-edge state for the requested inputs")
    cases = []
    for values in before_states:
        before = dict(zip(nodes, values))
        cases.append((before, settle(nodes, devices, after_drives, before)))
    return cases


def transitions(nodes, cases):
    labels = {(0, 0): "HOLD_0", (1, 1): "HOLD_1", (0, 1): "RISE", (1, 0): "FALL"}
    rows = {}
    for node in nodes:
        pairs = {(before[node], after[node]) for before, after in cases}
        rows[node] = " | ".join(sorted(
            f"{before}->{after} {labels.get((before, after), 'UNKNOWN')}"
            for before, after in pairs
        ))
    return rows


def reachable(nodes, devices, state, drives, possible):
    """Trace both polarities without using a driven pin as a through-path."""
    neighbors = {node: [] for node in nodes}
    for mos in devices:
        gate = state[mos.gate]
        if gate == mos.on_gate or (possible and gate == "X"):
            neighbors[mos.drain].append(mos.source)
            neighbors[mos.source].append(mos.drain)
    reached = []
    for bit in (0, 1):
        seen = {node for node, value in drives.items() if value == bit}
        unknown_drives = {node for node, value in drives.items() if value == "X"}
        pending = list(seen | unknown_drives) if possible else list(seen)
        while pending:
            for neighbor in neighbors[pending.pop()]:
                if neighbor not in seen and neighbor not in drives:
                    seen.add(neighbor)
                    pending.append(neighbor)
        reached.append(seen)
    return reached


def analyze_from_unknown(pins, devices, drives):
    """Infer values guaranteed by definite paths with no possible opposition."""
    missing = drives.keys() - set(pins)
    if missing:
        raise ValueError(f"Driven pins absent from .subckt: {', '.join(sorted(missing))}")
    nodes = sorted(set(pins) | {node for mos in devices for node in mos.terminals})
    before = dict.fromkeys(nodes, "X")
    state = before | drives
    while True:
        definite = reachable(nodes, devices, state, drives, possible=False)
        possible = reachable(nodes, devices, state, drives, possible=True)
        inferred = {}
        for bit in (0, 1):
            for node in definite[bit] - possible[1 - bit]:
                if state[node] == "X":
                    inferred[node] = bit
        if not inferred:
            return [(before, state)]
        state.update(inferred)


def analyze_input_edge(pins, devices, rails, inputs):
    before_drives = rails.copy()
    after_drives = rails.copy()
    for pin, value in inputs.items():
        if value == "X":
            continue
        if value in ("RISE", "FALL"):
            before_drives[pin], after_drives[pin] = (0, 1) if value == "RISE" else (1, 0)
        else:
            before_drives[pin] = after_drives[pin] = value
    for pin, value in inputs.items():
        if value in ("RISE", "FALL"):
            for node, gate in clock_inverters(devices, rails, pin):
                after_drives[node] = 1 - after_drives[gate]

    nodes = sorted(set(pins) | {node for mos in devices for node in mos.terminals})
    possible_before = {node: set() for node in nodes}
    possible_after = {node: set() for node in nodes}
    for before in stable_states(nodes, devices, before_drives, {}):
        after = settle(nodes, devices, after_drives, before)
        for node in nodes:
            possible_before[node].add(before[node])
            possible_after[node].add(after[node])
    if not any(possible_before.values()):
        raise ValueError("No consistent pre-edge state for the requested inputs")

    # An uninitialized latch can have several consistent stored values.
    # Report a bit only when every candidate agrees at that snapshot.
    snapshots = [
        {node: next(iter(values)) if len(values) == 1 else "X"
         for node, values in possibilities.items()}
        for possibilities in (possible_before, possible_after)
    ]
    return [tuple(snapshots)]


def assignments(items, choices, normalize):
    result = {}
    for assignment in items:
        name, separator, value = assignment.partition("=")
        name = normalize(name.strip())
        value = value.strip().lower()
        if not separator or not name or value not in choices:
            raise ValueError(f"Expected NAME={'|'.join(choices)}, got {assignment!r}")
        if name in result:
            raise ValueError(f"Duplicate assignment: {name}")
        result[name] = choices[value]
    return result


def resolve_inputs(pins, devices, rails, inputs):
    missing = inputs.keys() - set(pins)
    if missing:
        raise ValueError(f"Input pins absent from .subckt: {', '.join(sorted(missing))}")
    if inputs.keys() & rails.keys():
        raise ValueError("Supply pins must be assigned using --rail")
    if any(value in ("RISE", "FALL") for value in inputs.values()):
        return analyze_input_edge(pins, devices, rails, inputs)
    return analyze_from_unknown(pins, devices, rails | inputs)


def resolve_with_candidates(pins, devices, rails, inputs, candidates):
    """Resolve every binary completion of declared unknown inputs."""
    unknown = sorted(pin for pin in candidates | inputs.keys()
                     if inputs.get(pin, "X") == "X")
    if len(unknown) > 8:
        raise ValueError("Input analysis supports at most eight declared unknown inputs")
    cases = []
    for bits in product((0, 1), repeat=len(unknown)):
        completed = inputs | dict(zip(unknown, bits))
        cases.extend(resolve_inputs(pins, devices, rails, completed))
    if not unknown:
        return cases

    # Preserve uncertainty in the displayed snapshots when completions disagree.
    snapshots = []
    for index in (0, 1):
        snapshot = {}
        for node in cases[0][index]:
            values = {case[index][node] for case in cases}
            snapshot[node] = values.pop() if len(values) == 1 else "X"
        snapshots.append(snapshot)
    return [tuple(snapshots)]


def target_suggestions(target, candidates, inputs, cases, solve):
    """Find the smallest number of additional binary input assignments."""
    if target not in cases[0][1]:
        raise ValueError(f"Target node absent from netlist: {target}")
    known = {after[target] for _, after in cases}
    if len(known) == 1 and "X" not in known:
        return [((), known.pop())]
    available = sorted(pin for pin in candidates if inputs.get(pin, "X") == "X")
    if len(available) > 8:
        raise ValueError("Target diagnosis supports at most eight unset candidate inputs")
    for count in range(1, len(available) + 1):
        suggestions = []
        for pins in combinations(available, count):
            for bits in product((0, 1), repeat=count):
                extra = tuple(zip(pins, bits))
                values = {after[target] for _, after in solve(inputs | dict(extra))}
                if len(values) == 1 and "X" not in values:
                    suggestions.append((extra, values.pop()))
        if suggestions:
            return suggestions
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("netlist", type=Path)
    parser.add_argument("--clock", default="CLK", type=str.upper)
    parser.add_argument("--data", default="D", type=str.upper)
    parser.add_argument("--output", default="Q", type=str.upper)
    parser.add_argument("--edge", choices=("rise", "fall"), default="rise")
    parser.add_argument("--d", type=int, choices=(0, 1))
    parser.add_argument("--old-q", type=int, choices=(0, 1))
    parser.add_argument("--set", action="append", default=[], metavar="PIN=VALUE",
                        help="Set 0, 1, X, RISE (0->1), or FALL (1->0); repeat for multiple inputs")
    parser.add_argument("--rail", action="append", default=[], metavar="PIN=0|1",
                        help="Supply pin assignment; repeat for multiple supplies")
    parser.add_argument("--model", action="append", default=[], metavar="NAME=NMOS|PMOS",
                        help="MOS model mapping; repeat for multiple models")
    parser.add_argument("--target", type=str.upper, metavar="NODE",
                        help="Find input assignments that determine this node after analysis")
    parser.add_argument("--input", type=str.upper, action="append", default=[], metavar="PIN",
                        help="Candidate input pin for target diagnosis; repeat as needed")
    parser.add_argument("--mos", action="store_true", help="Also show D/G/S/B transitions")
    args = parser.parse_args()
    try:
        model_types = assignments(args.model, {"nmos": 1, "pmos": 0}, str.lower)
        name, pins, devices = read_cell(args.netlist, model_types)
        bits = {"0": 0, "1": 1}
        if args.rail:
            rails = assignments(args.rail, bits, str.upper)
        else:
            rails = {pin: bit for pin, bit in
                     {"VGND": 0, "VNB": 0, "VPB": 1, "VPWR": 1}.items()
                     if pin in pins}
        suggestions = None
        if args.set or args.target or args.input:
            if args.d is not None or args.old_q is not None:
                raise ValueError("--set and --target use pin assignments instead of --d or --old-q")
            inputs = assignments(args.set, bits | {"x": "X", "rise": "RISE", "fall": "FALL"},
                                 str.upper)
            candidates = set(args.input)
            invalid = candidates - (set(pins) - rails.keys() - {args.target})
            if invalid:
                raise ValueError(f"Invalid candidate input pins: {', '.join(sorted(invalid))}")

            def solve(values):
                return resolve_with_candidates(pins, devices, rails, values, candidates)

            cases = solve(inputs)
            if any(value in ("RISE", "FALL") for value in inputs.values()):
                scenario = "  ".join(f"{pin}={value}" for pin, value in inputs.items())
            else:
                scenario = "  ".join(f"{pin}=X->{bit}" for pin, bit in inputs.items())
            if args.target:
                suggestions = target_suggestions(args.target, candidates, inputs, cases, solve)
        else:
            if args.d is None:
                raise ValueError("Specify input assignments with --set or a DFF edge with --d")
            cases = analyze(pins, devices, rails, args.clock, args.data, args.output,
                            args.edge, args.d, args.old_q)
            scenario = f"{args.clock} {args.edge}  {args.data}={args.d}"
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    rows = transitions(cases[0][0], cases)
    print(f"{name}  {scenario}")
    for node, phase in rows.items():
        print(f"{node:16} {phase}")
    if suggestions is not None:
        print(f"\nTarget {args.target}")
        if not suggestions:
            print("  No binary assignment of the candidate inputs resolves this node.")
        for extra, value in suggestions:
            condition = ", ".join(f"{pin}={bit}" for pin, bit in extra)
            print(f"  {condition or 'Current inputs'} => {args.target}={value}")
    if args.mos:
        print("\nMOS terminals")
        for device in devices:
            print(device.name)
            for pin, node in zip("DGSB", device.terminals):
                print(f"  {pin} {node:16} {rows[node]}")


if __name__ == "__main__":
    main()
