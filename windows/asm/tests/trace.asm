; Returns layer snapshots over a binary diagnostic channel. Test-only kernels.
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
include oracle.asm

.code
begin_fn start
    call parse_args
    call read_model
    call init_values
    call init_gpu
    call prepare_module
    call load_oracle
    call buffers
    call record_model
    call reset_state
    mov ecx,-10
    call GetStdHandle
    mov rcx,rax
    lea rdx,host_ids
    mov r8d,CHUNK*4
    lea r9,[rsp+96]
    mov qword ptr [rsp+32],0
    call ReadFile
    test eax,eax
    jnz trace_ready
    abort_msg bad_io
trace_ready:
    mov r14d,[rsp+96]
    shr r14d,2
    lea rcx,host_ids
    mov edx,r14d
    call make_pass
    mov ecx,-11
    call GetStdHandle
    mov r15,rax
    xor ebx,ebx
    xor r12d,r12d
    lea rsi,marks
trace_layer:
    mov ecx,r12d
    mov edx,[rsi]
    mov r12d,edx
    xor r8d,r8d
    call dispatch
    mov rcx,[rsi+8]
    imul edx,r14d,DIM*4
    mov r8,r15
    call write_device
    add rsi,16
    inc ebx
    cmp ebx,mark_count
    jb trace_layer
    call full_head
    mov dword ptr [pass_desc+P_N],1
    xor ebx,ebx
trace_score:
    mov dword ptr [pass_desc+P_FROM],ebx
    mov ecx,draft_end
    mov edx,op_count
    xor r8d,r8d
    call dispatch
    mov rcx,logits
    mov edx,VOCAB*4
    mov r8,r15
    call write_device
    inc ebx
    cmp ebx,r14d
    jb trace_score
    mov ecx,device_id
    gpu cuDevicePrimaryCtxRelease_v2
    xor ecx,ecx
    call ExitProcess
end_fn start
end
