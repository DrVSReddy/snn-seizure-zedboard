# XSim Tcl: record switching activity of the DUT only while windows are processed.
run all
open_saif activity.saif
log_saif [get_objects -r /tb_power/dut/*]
run all
close_saif
quit
