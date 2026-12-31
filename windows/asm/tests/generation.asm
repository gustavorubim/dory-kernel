; Binary diagnostic for the host controller and 055 device ABI.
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
ifdef PTX_VERIFY
    PTX_BODY equ 1
endif
ifdef PTX_BODY
    include device.asm
else
    include oracle.asm
endif
ifdef PTX_VERIFY
    include forced.asm
else
    ifdef AUDIT
        draft textequ <actual_draft>
    endif
    include draft.asm
endif
ifdef AUDIT
    include decisions.asm
endif
include generate.asm

.data?
stdin_h dq ?
stdout_h dq ?
.code
start_prefill proc
    ret
start_prefill endp
report_prefill proc
    ret
report_prefill endp
begin_fn print_token
    mov [rsp+96],ecx
    mov rcx,stdout_h
    lea rdx,[rsp+96]
    mov r8d,4
    call write_all
end_fn print_token

begin_fn read_exact
    mov rsi,rcx
    mov ebx,edx
read_more:
    mov rcx,stdin_h
    mov rdx,rsi
    mov r8d,ebx
    lea r9,[rsp+96]
    mov qword ptr [rsp+32],0
    call ReadFile
    test eax,eax
    jz eof
    mov eax,[rsp+96]
    test eax,eax
    jz eof
    add rsi,rax
    sub ebx,eax
    jnz read_more
    mov eax,1
    jmp read_ok
eof:
    xor eax,eax
read_ok:
end_fn read_exact

begin_fn start
    call parse_args
    call read_model
    call init_values
    call init_gpu
    call prepare_module
    ifdef PTX_BODY
        call load_device
    else
        call load_oracle
    endif
    call buffers
    call load_seven
    call pack_output
    call record_model
    mov ecx,-11
    call GetStdHandle
    mov stdout_h,rax
    mov ecx,-10
    call GetStdHandle
    mov stdin_h,rax
read_req:
    lea rcx,prompt_n
    mov edx,4
    call read_exact
    test eax,eax
    jz all_done
    lea rcx,remaining
    mov edx,4
    call read_exact
    cmp prompt_n,8192
    ja wrong_n
    cmp prompt_n,0
    je wrong_n
    lea rcx,host_ids
    imul edx,prompt_n,4
    call read_exact
    test eax,eax
    jz wrong_n
    ifdef PTX_VERIFY
        lea rcx,scenario
        mov edx,sizeof scenario
        call read_exact
        test eax,eax
        jz wrong_n
        mov forced_passes,0
    endif
    call generate
    ifdef PTX_VERIFY
        cmp forced_passes,2
        jb wrong_n
    endif
    jmp read_req
wrong_n:
    abort_msg invalid_request
all_done:
    mov ecx,device_id
    gpu cuDevicePrimaryCtxRelease_v2
    xor ecx,ecx
    call ExitProcess
end_fn start
end
