# xsdb script: program the ZedBoard, run sw/snn_app on core 0 and read the results back.
#   xsdb run_board.tcl <system.bit> <ps7_init.tcl> <snn_app.elf> <blob.bin> <outdir> <n_win> <n_bypass>
# Addresses match sw/snn_app/main.c.
lassign $argv bit ps7init elf blob outdir n_win n_bypass
file mkdir $outdir
connect
targets -set -nocase -filter {name =~ "APU*"}
rst -system
after 2000
fpga -file $bit
targets -set -nocase -filter {name =~ "*A9*#0"}
source $ps7init
ps7_init
ps7_post_config
dow -data $blob 0x10000000
mwr 0x17F00000 0 8
dow $elf
con
set t0 [clock milliseconds]
set st 0
while {1} {
    after 1000
    stop
    set st [mrd -value 0x17F00000]
    set pass [mrd -value 0x17F00004]
    set win  [mrd -value 0x17F00008]
    puts "status [format 0x%08X $st] pass $pass window $win"
    if {$st == 0x444F4E45 || ($st & 0xFFF00000) == 0xBAD00000} break
    if {[clock milliseconds] - $t0 > 600000} { puts "TIMEOUT"; break }
    con
}
mrd -bin -file $outdir/status.bin 0x17F00000 8
if {$n_bypass > 0} { mrd -bin -file $outdir/results_pass0.bin 0x18000000 [expr {$n_bypass * 8}] }
mrd -bin -file $outdir/results_pass1.bin 0x19000000 [expr {$n_win * 8}]
puts "BOARD_DONE status [format 0x%08X $st]"
disconnect
