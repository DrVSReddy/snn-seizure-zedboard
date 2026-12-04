# Out-of-context synthesis + place & route of snn_core for the ZedBoard (xc7z020clg484-1).
#   cd hardware/vivado/logs && vivado -mode batch -source ../scripts/synth_core.tcl [-tclargs <period_ns>]
# Weights are loaded through the write port (no INIT files), as on the board.
# Reports go to hardware/vivado/reports/.
set period [expr {[llength $argv] > 0 ? [lindex $argv 0] : 10.0}]
set here   [file dirname [file normalize [info script]]]
set rtl    [file normalize $here/../../rtl]
set rep    [file normalize $here/../reports]
file mkdir $rep

read_verilog [list $rtl/clk_gate.v $rtl/lif_layer.v $rtl/snn_core.v]
set xdc [file normalize $rep/core_ooc.xdc]
set f [open $xdc w]
puts $f "create_clock -name clk -period $period \[get_ports clk\]"
close $f
read_xdc -mode out_of_context $xdc

synth_design -top snn_core -part xc7z020clg484-1 -mode out_of_context -flatten_hierarchy rebuilt
report_utilization -file $rep/core_synth_util.rpt
report_utilization -hierarchical -file $rep/core_synth_util_hier.rpt
opt_design
place_design
route_design
report_utilization -file $rep/core_impl_util.rpt
report_utilization -hierarchical -file $rep/core_impl_util_hier.rpt
report_timing_summary -max_paths 5 -file $rep/core_impl_timing.rpt
report_power -file $rep/core_impl_power_vectorless.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "SUMMARY period_ns=$period WNS_ns=$wns"
write_checkpoint -force [file normalize $here/../core_impl.dcp]
