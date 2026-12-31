include win64.inc
include layout.inc
include driver.asm
include files.asm
include model.asm
include memory.asm
include pack.asm
include verify.asm
include select.asm
include conditioning.asm
include ops.asm
include layers.asm
include pass.asm
include seven.asm
ifdef HOST_DIAGNOSTIC
    include oracle.asm
else
    include profile.asm
    include device.asm
endif
include draft.asm
include generate.asm
include protocol.asm
include output.asm

.code
begin_fn start
    call parse_args
    call read_model
    call init_values
    call init_gpu
    call prepare_module
    ifdef HOST_DIAGNOSTIC
        call load_oracle
    else
        call load_device
        call init_profile
    endif
    call buffers
    call load_seven
    call pack_output
    call record_model
    mov ecx,-10
    call GetStdHandle
    mov input_h,rax
    mov ecx,-11
    call GetStdHandle
    mov output_h,rax
    lea rcx,ticks_sec
    call QueryPerformanceFrequency
    lea rcx,ready_msg
    lea rdx,chat_ready
    cmp chat,1
    cmove rcx,rdx
    call send_message
request_loop:
    call read_line
    test eax,eax
    jz quit
    call parse_line
    cmp op_id,1
    je do_logits
    cmp op_id,2
    je do_trace
    call generate
    jmp request_done
do_logits:
    lea rcx,out_name
    call create_output
    mov rcx,rax
    call write_logits
    jmp request_done
do_trace:
    call write_trace
request_done:
    ifndef HOST_DIAGNOSTIC
        call print_profile
    endif
    lea rcx,done_msg
    call send_message
    jmp request_loop
quit:
    mov ecx,device_id
    gpu cuDevicePrimaryCtxRelease_v2
    xor ecx,ecx
    call ExitProcess
end_fn start
end
