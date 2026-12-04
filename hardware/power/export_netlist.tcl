# Write a functional simulation netlist of the routed snn_core (OOC) for activity-based power analysis.
#   cd hardware/power && vivado -mode batch -source export_netlist.tcl
set here [file dirname [file normalize [info script]]]
open_checkpoint [file normalize $here/../vivado/core_impl.dcp]
write_verilog -force -mode funcsim $here/core_funcsim.v
puts "NETLIST_DONE"
