# Ablation build: snn_core with CLOCK_GATING=0 (no clock gate; BRAM read enables kept), same OOC flow and
# settings as hardware/vivado/scripts/synth_core.tcl. Everything is written inside hardware/power/ablation_nocg/.
#   cd hardware/power/ablation_nocg && vivado -mode batch -source synth_nocg.tcl
set here [file dirname [file normalize [info script]]]
set rtl  [file normalize $here/../../rtl]
set rep  $here/reports
read_verilog [list $rtl/clk_gate.v $rtl/lif_layer.v $rtl/snn_core.v]
set xdc $rep/core_ooc.xdc
set f [open $xdc w]; puts $f "create_clock -name clk -period 10.0 \[get_ports clk\]"; close $f
read_xdc -mode out_of_context $xdc
synth_design -top snn_core -part xc7z020clg484-1 -mode out_of_context -flatten_hierarchy rebuilt -generic CLOCK_GATING=0
opt_design
place_design
route_design
report_utilization -file $rep/core_impl_util.rpt
report_timing_summary -max_paths 5 -file $rep/core_impl_timing.rpt
write_checkpoint -force $here/core_impl.dcp
write_verilog -force -mode funcsim $here/core_funcsim.v
puts "NOCG_BUILD_DONE"
