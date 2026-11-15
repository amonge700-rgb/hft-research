"""Generate only the two mechanical Simscape wrappers around audited matrices."""
from pathlib import Path

root = Path(__file__).resolve().parent
pkg = root / "+wf1iw"
pkg.mkdir(exist_ok=True)


def electrical_ports(names):
    return "\n".join(f"    {name} = foundation.electrical.electrical;" for name in names)


lp = [f"p{k}" for k in range(1, 57)]
ln = [f"n{k}" for k in range(1, 57)]
lines = ["component coupled_inductor_fullL_56", "nodes", electrical_ports([v for pair in zip(lp, ln) for v in pair]), "end",
         "parameters", "    R = { eye(56), 'Ohm' };", "    L = { eye(56), 'H' };", "end",
         "variables", "    i = { zeros(56,1), 'A' };", "    v = { zeros(56,1), 'V' };", "end", "branches"]
lines += [f"    i({k}) : p{k}.i -> n{k}.i;" for k in range(1, 57)]
lines += ["end", "equations", "    v == [ " + "; ".join(f"p{k}.v-n{k}.v" for k in range(1, 57)) + " ];",
          "    v == R*i + L*i.der;", "end", "end"]
(pkg / "coupled_inductor_fullL_56.ssc").write_text("\n".join(lines) + "\n", encoding="utf-8")

lines = ["component matrix_capacitance_58", "nodes", electrical_ports([f"n{k}" for k in range(1, 59)] + ["r"]), "end",
         "parameters", "    C = { eye(58), 'F' };", "end", "variables", "    i = { zeros(58,1), 'A' };",
         "    v = { zeros(58,1), 'V' };", "end", "branches"]
lines += [f"    i({k}) : n{k}.i -> r.i;" for k in range(1, 59)]
lines += ["end", "equations", "    v == [ " + "; ".join(f"n{k}.v-r.v" for k in range(1, 59)) + " ];",
          "    i == C*v.der;", "end", "end"]
(pkg / "matrix_capacitance_58.ssc").write_text("\n".join(lines) + "\n", encoding="utf-8")
