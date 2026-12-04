# Vivado power analysis of the routed snn_core with simulation switching activity.
#   vivado -mode batch -source power_report.tcl -tclargs <work-dir> <tag> [ce0]
# ce0: hold the clock-gate enable (BUFGCE CE) at 0 with set_case_analysis. Vivado ignores simulated
# activity on a global clock buffer's enable, so the stopped-clock state must be stated this way.
lassign $argv wdir tag mode
set here [file dirname [file normalize [info script]]]
set rep  [file normalize $here/../vivado/reports]
open_checkpoint [file normalize $here/../vivado/core_impl.dcp]
read_saif -strip_path tb_power/dut [file normalize $wdir/activity_fixed.saif]
if {$mode eq "ce0"} {
    set ce [get_pins g_cg.u_cg/u_bufgce/CE0]   ;# BUFGCE is implemented as BUFGCTRL; its enable is CE0
    puts "CE_PIN $ce"
    set_case_analysis 0 $ce
}
report_power -file $rep/core_power_saif_$tag.rpt -xpe $rep/core_power_saif_$tag.xpe
report_power -hierarchical_depth 2 -file $rep/core_power_saif_${tag}_hier.rpt
puts "POWER_DONE $tag"
