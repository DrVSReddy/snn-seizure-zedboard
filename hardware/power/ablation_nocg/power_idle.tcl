# Vivado power of the CLOCK_GATING=0 build with the simulated idle activity (core waiting, clock running).
set here [file dirname [file normalize [info script]]]
open_checkpoint $here/core_impl.dcp
read_saif -strip_path tb_power/dut $here/work_idle200000/activity_fixed.saif
report_power -file $here/reports/core_power_saif_idle.rpt -xpe $here/reports/core_power_saif_idle.xpe
puts "NOCG_POWER_DONE"
