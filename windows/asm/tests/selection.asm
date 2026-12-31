; Feed synthetic shortlist outcomes, backed by the actual mapped weights.
include win64.inc
include driver.asm
include files.asm
include model.asm
include memory.asm
include verify.asm
include select.asm

.data?
input_state dd 3072 dup(?)
lists db 128 dup(?)
ids dd 4 dup(?)
.code
begin_fn start
    call parse_args
    call read_model
    call init_values
    call init_gpu
    lea rax,input_state
    mov seen,rax
    lea rbx,lists
    mov rivals,rbx
    mov sm_count,1
    ; Equal zero scores, presented in reverse id order.
    mov dword ptr [rbx],2
    mov dword ptr [rbx+12],321
    mov dword ptr [rbx+20],7
    xor ecx,ecx
    call best
    mov ids,eax
    ; On a complete, tied list that also includes zero, choose zero.
    mov dword ptr [rbx],3
    mov dword ptr [rbx+28],0
    xor ecx,ecx
    call best
    mov ids+4,eax
    ; The exhaustive fallback must see the lower id omitted from the list.
    lea rcx,upper_bounds
    mov edx,sizeof upper_bounds
    call upload
    mov logits,rax
    mov dword ptr [rbx],16
    xor ecx,ecx
    call best
    mov ids+8,eax
    mov dword ptr [rbx],1
    mov dword ptr [rbx+4],3f800000h
    xor ecx,ecx
    call best
    mov ids+12,eax
    mov ecx,-11
    call GetStdHandle
    mov rcx,rax
    lea rdx,ids
    mov r8d,sizeof ids
    call write_all
    mov ecx,device_id
    gpu cuDevicePrimaryCtxRelease_v2
    xor ecx,ecx
    call ExitProcess
end_fn start
end
