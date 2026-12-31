extern cuMemsetD8_v2:proc, cuMemHostAlloc:proc, cuMemFreeHost:proc
extern cuOccupancyMaxActiveBlocksPerMultiprocessor:proc, cuLaunchCooperativeKernel:proc
.data?
gap_ptr dq 512 dup(?)
gap_bytes dq 512 dup(?)
gap_n dd ?
.data
bad_alloc db "Device arena allocation out of range",0
.code

; rcx bytes. Arena lifetimes match the model. Allocate by best fit in
; 2 MiB multiples, 16 MiB minimum. Scratch with shorter lifetimes uses lend.
begin_fn take
    test rcx,rcx
    jz no_space
    cmp rcx,1024*1024*1024
    ja no_space
    lea rbx,[rcx+255]
    and rbx,-256
    lea rsi,gap_bytes
    lea rdi,gap_ptr
    mov r12d,gap_n
    mov r13,r12
    mov r14,-1
    xor ecx,ecx
find_gap:
    cmp ecx,r12d
    je gap_done
    mov rax,[rsi+rcx*8]
    cmp rax,rbx
    jb next_gap
    cmp rax,r14
    jae next_gap
    mov r14,rax
    mov r13,rcx
next_gap:
    inc ecx
    jmp find_gap
no_space:
    abort_msg bad_alloc
gap_done:
    cmp r13d,r12d
    jne use_gap
    cmp r12d,512
    jae no_space
    lea r14,[rbx+1fffffh]
    and r14,-200000h
    mov eax,1000000h
    cmp r14,rax
    cmovb r14,rax
    lea rcx,[rdi+r13*8]
    mov rdx,r14
    gpu cuMemAlloc_v2
    inc gap_n
use_gap:
    mov rax,[rdi+r13*8]
    add [rdi+r13*8],rbx
    sub r14,rbx
    mov [rsi+r13*8],r14
end_fn take

; rcx host pointer, edx length, upload to persistent storage.
begin_fn upload
    mov rsi,rcx
    mov ebx,edx
    mov ecx,ebx
    call take
    mov rdi,rax
    mov rcx,rax
    mov rdx,rsi
    mov r8d,ebx
    gpu cuMemcpyHtoD_v2
    mov rax,rdi
end_fn upload

; Temporary device allocation and copy for use during preparation.
begin_fn lend
    mov rsi,rcx
    mov ebx,edx
    lea rcx,[rsp+96]
    gpu cuMemAlloc_v2
    mov rcx,[rsp+96]
    mov rdx,rsi
    mov r8d,ebx
    gpu cuMemcpyHtoD_v2
    mov rax,[rsp+96]
end_fn lend

begin_fn pinned
    mov rdx,rcx
    lea rcx,[rsp+96]
    mov r8d,2
    gpu cuMemHostAlloc
    mov rax,[rsp+96]
end_fn pinned

alloc macro dest,amount
    mov ecx,amount
    call take
    mov dest,rax
endm
pin_buf macro dest,amount
    mov ecx,amount
    call pinned
    mov dest,rax
endm
fn_addr macro dest,module_ptr,s
local fn_name
    .data
    fn_name db s,0
    .code
    lea rcx,dest
    mov rdx,module_ptr
    lea r8,fn_name
    gpu cuModuleGetFunction
endm
