r"""Rewrite XSim SAIF names written as Verilog escaped identifiers into the form that
Vivado's read_saif matches. Only the names change; toggle counts are copied unchanged.

XSim writes, e.g.,   (\\cyc\[0\]_i_1_n_0\  (T0 ...) ...)
read_saif expects    (cyc\[0\]_i_1_n_0  (T0 ...) ...)

    python fix_saif.py <in.saif> <out.saif>
"""
import re
import sys

BS = "\\"
src = open(sys.argv[1], encoding="ascii").read()
# token: two backslashes, then a name made of escaped chars or plain chars, then one backslash
# that is followed by whitespace (the end of the Verilog escaped identifier).
pat = re.compile(re.escape(BS + BS) + r"((?:" + re.escape(BS) + r".|[^\s()" + re.escape(BS) + r"])+)"
                 + re.escape(BS) + r"(?=\s)")
fixed, n = pat.subn(lambda m: m.group(1), src)
open(sys.argv[2], "w", encoding="ascii").write(fixed)
print(f"renamed {n} escaped names")
