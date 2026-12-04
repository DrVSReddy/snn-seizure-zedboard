# Lists JTAG targets and devices (ZedBoard: xc7z020 + ARM DAP). vivado -mode batch -source detect_board.tcl
open_hw_manager
connect_hw_server -allow_non_jtag
set targets [get_hw_targets *]
puts "TARGETS: $targets"
foreach t $targets {
    open_hw_target $t
    foreach d [get_hw_devices] { puts "DEVICE: $d PART: [get_property PART $d]" }
    close_hw_target $t
}
disconnect_hw_server
