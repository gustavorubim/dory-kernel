include win64.inc
include driver.asm
include files.asm
include model.asm
include memory.asm
include pack.asm

.data?
sample_rows dd 131072 dup(?)
slice_data db (96*16) dup(?)
.code

dump_slice macro field,unit_bytes
    lea rcx,slice_data
    mov rdx,rough+field
    imul eax,ebx,unit_bytes
    add rdx,rax
    mov r8d,unit_bytes
    gpu cuMemcpyDtoH_v2
    mov rcx,rsi
    lea rdx,slice_data
    mov r8d,unit_bytes
    call write_all
endm

begin_fn start
    call parse_args
    call read_model
    call init_gpu
    call prepare_module
    call pack_output
    mov ecx,-11
    call GetStdHandle
    mov rsi,rax
    mov rcx,rax
    lea rdx,lowest
    mov r8d,4
    call write_all
    lea rcx,sample_rows
    mov rdx,rough+24
    mov r8d,sizeof sample_rows
    gpu cuMemcpyDtoH_v2
    mov rcx,rsi
    lea rdx,sample_rows
    mov r8d,sizeof sample_rows
    call write_all
    xor ebx,ebx
each_sample:
    dump_slice 0,1536
    dump_slice 8,384
    dump_slice 16,96
    add ebx,4093
    cmp ebx,131072
    jb each_sample
    mov ecx,device_id
    gpu cuDevicePrimaryCtxRelease_v2
    xor ecx,ecx
    call ExitProcess
end_fn start
end
