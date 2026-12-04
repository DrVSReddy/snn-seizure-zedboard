# ZedBoard system: Zynq PS7 (ZedBoard preset, FCLK0 = 100 MHz) + snn_axi on M_AXI_GP0.
#   cd hardware/vivado/logs && vivado -mode batch -source ../scripts/build_board.tcl
# Produces hardware/vivado/proj/ (project), hardware/vivado/out/system.bit, system.xsa and reports.
set here [file dirname [file normalize [info script]]]
set hw   [file normalize $here/..]
set rtl  [file normalize $hw/../rtl]
set out  $hw/out
set rep  $hw/reports
file mkdir $out $rep

create_project snn_zed $hw/proj -part xc7z020clg484-1 -force
add_files [list $rtl/clk_gate.v $rtl/lif_layer.v $rtl/snn_core.v $rtl/snn_axi.v]
update_compile_order -fileset sources_1

create_bd_design system
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7
set_property CONFIG.preset {ZedBoard} [get_bd_cells ps7]
set_property -dict [list CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} CONFIG.PCW_USE_M_AXI_GP0 {1}] [get_bd_cells ps7]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} [get_bd_cells ps7]

create_bd_cell -type module -reference snn_axi snn
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Master /ps7/M_AXI_GP0 Clk_master Auto Clk_slave Auto Clk_xbar Auto intc_ip {New AXI Interconnect} master_apm 0} \
    [get_bd_intf_pins snn/s_axi]
assign_bd_address
set seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data]]
puts "ADDRESS: [get_property OFFSET $seg] RANGE [get_property RANGE $seg]"
validate_bd_design
save_bd_design

make_wrapper -files [get_files system.bd] -top
add_files -norecurse [glob $hw/proj/snn_zed.gen/sources_1/bd/system/hdl/system_wrapper.v]
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
report_utilization -file $rep/board_util.rpt
report_utilization -hierarchical -file $rep/board_util_hier.rpt
report_timing_summary -max_paths 5 -file $rep/board_timing.rpt
report_power -file $rep/board_power_vectorless.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
file copy -force [glob $hw/proj/snn_zed.runs/impl_1/*.bit] $out/system.bit
write_hw_platform -fixed -include_bit -force $out/system.xsa
puts "SUMMARY WNS_ns=$wns WHS_ns=$whs"
