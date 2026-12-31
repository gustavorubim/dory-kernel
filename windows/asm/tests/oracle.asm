; Diagnostic only. These function names resolve to the CUDA C++ 055 cubin.
; No production build may include this file or load this module.
.data?
oracle_handle dq ?
fn_list dq 9 dup(?)
barrier_ptr dq ?
barrier_count dd ?
launch_first dd ?
launch_last dd ?
resume_step dd ?
.data
oracle_name db "dory.2.sm_89.cubin",0
not_resident db "No safe cooperative residency for the diagnostic grid",0
launch_sizes dd 1024,512,384,512,1024,512,512,512,512
params dq ops_dev,launch_first,launch_last,pass_desc,barrier_ptr,barrier_count
res_args dq g_gpu,resume_step,launch_first,launch_last,pass_desc,barrier_ptr,barrier_count
.code

begin_fn load_oracle
    cmp can_cooperate,0
    je unsupported
    cmp sm_count,46
    jne unsupported
    lea rcx,oracle_handle
    lea rdx,oracle_name
    call load_module
    fn_addr fn_list,oracle_handle,"_Z3runILi1ELb0EEvPK2Opii4PassPjj"
    fn_addr fn_list+8,oracle_handle,"_Z3runILi4ELb0EEvPK2Opii4PassPjj"
    fn_addr fn_list+16,oracle_handle,"_Z3runILi8ELb0EEvPK2Opii4PassPjj"
    fn_addr fn_list+24,oracle_handle,"_Z3runILi256ELb0EEvPK2Opii4PassPjj"
    fn_addr fn_list+32,oracle_handle,"_Z3runILi1ELb1EEvPK2Opii4PassPjj"
    fn_addr fn_list+40,oracle_handle,"_Z3runILi4ELb1EEvPK2Opii4PassPjj"
    fn_addr fn_list+48,oracle_handle,"_Z3runILi8ELb1EEvPK2Opii4PassPjj"
    fn_addr fn_list+56,oracle_handle,"_Z3runILi256ELb1EEvPK2Opii4PassPjj"
    fn_addr fn_list+64,oracle_handle,"_Z6resumePK7Guesseriii4PassPjj"
    xor ebx,ebx
    lea rdi,fn_list
    lea rsi,launch_sizes
check_grid:
    lea rcx,[rsp+96]
    mov rdx,[rdi+rbx*8]
    mov r8d,[rsi+rbx*4]
    xor r9d,r9d
    gpu cuOccupancyMaxActiveBlocksPerMultiprocessor
    cmp dword ptr [rsp+96],1
    jl unsupported
    inc ebx
    cmp ebx,9
    jb check_grid
    alloc barrier_ptr,4
    mov rcx,rax
    xor edx,edx
    mov r8d,4
    gpu cuMemsetD8_v2
    jmp resident
unsupported:
    abort_msg not_resident
resident:
end_fn load_oracle

; ecx first, edx end, r8d = 0 body, 1 head, 2 resume.
; Use cooperative launch only after checking occupancy for each kernel.
begin_fn dispatch
    cmp ecx,edx
    jae no_ops
    mov launch_first,ecx
    mov launch_last,edx
    mov r12d,ecx
    mov r13d,edx
    dec r13d
    imul eax,ecx,OP_BYTES
    lea rsi,ops
    add rsi,rax
    lea rdi,params
    mov ebx,dword ptr [pass_desc+P_T]
    cmp r8d,2
    jne normal_launch
    mov eax,[rsi+rows_]
    mov resume_step,eax
    lea rdi,res_args
    mov eax,8
    jmp use_function
normal_launch:
    shl r8d,2
    mov eax,r8d
    cmp ebx,1
    je use_function
    inc eax
    cmp ebx,4
    jbe use_function
    inc eax
    cmp ebx,8
    jbe use_function
    inc eax
use_function:
    lea rcx,launch_sizes
    mov r8d,[rcx+rax*4]
    mov [rsp+32],r8d
    mov dword ptr [rsp+40],1
    mov dword ptr [rsp+48],1
    mov dword ptr [rsp+56],0
    mov qword ptr [rsp+64],0
    mov [rsp+72],rdi
    lea rdx,fn_list
    mov rcx,[rdx+rax*8]
    mov edx,sm_count
    mov r8d,1
    mov r9d,1
    gpu cuLaunchCooperativeKernel
    ; Reflect exactly the rendezvous that have executed before the next call.
    mov edx,barrier_count
    mov ecx,sm_count
count_waits:
    cmp r12d,r13d
    jae all_waits
    cmp byte ptr [rsi+wait_],0
    je no_wait
    mov eax,[rsi]
    cmp ebx,8
    ja many_tokens
    cmp eax,1
    je no_wait
    cmp eax,12
    je no_wait
    cmp eax,17
    jae no_wait
    cmp eax,11
    jne wait_here
    cmp ebx,1
    je no_wait
    jmp wait_here
many_tokens:
    cmp eax,11
    je no_wait
    cmp eax,16
    je no_wait
wait_here:
    add edx,ecx
no_wait:
    inc r12d
    add rsi,OP_BYTES
    jmp count_waits
all_waits:
    mov barrier_count,edx
    gpu cuCtxSynchronize
no_ops:
end_fn dispatch
