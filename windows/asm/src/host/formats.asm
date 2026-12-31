include win64.inc
include driver.asm

COUNT_CODES equ 16+256+65536
.data
module_name db "formats.cubin",0
kernel_name db "decode_codes",0
args dq dev_in, dev_out
.data?
mod_handle dq ?
fn_decode dq ?
dev_in dq ?
dev_out dq ?
host_buf dd COUNT_CODES dup(?)

.code
begin_fn start
    call init_gpu
    lea rcx,mod_handle
    lea rdx,module_name
    call load_module
    lea rcx,fn_decode
    mov rdx,mod_handle
    lea r8,kernel_name
    gpu cuModuleGetFunction

    ; Exercise both transfer directions. The high word selects the format.
    lea rdi,host_buf
    xor eax,eax
next_nv:
    stosd
    inc eax
    cmp eax,16
    jb next_nv
    mov eax,10000h
next_mx:
    stosd
    inc eax
    cmp eax,10100h
    jb next_mx
    mov eax,20000h
next_bf:
    stosd
    inc eax
    cmp eax,30000h
    jb next_bf

    lea rcx,dev_in
    mov edx,sizeof host_buf
    gpu cuMemAlloc_v2
    lea rcx,dev_out
    mov edx,sizeof host_buf
    gpu cuMemAlloc_v2
    mov rcx,dev_in
    lea rdx,host_buf
    mov r8d,sizeof host_buf
    gpu cuMemcpyHtoD_v2
    mov rcx,fn_decode
    mov edx,(COUNT_CODES+255)/256
    mov r8d,256
    lea r9,args
    call launch_1d
    gpu cuCtxSynchronize
    lea rcx,host_buf
    mov rdx,dev_out
    mov r8d,sizeof host_buf
    gpu cuMemcpyDtoH_v2
    mov rcx,dev_out
    gpu cuMemFree_v2
    mov rcx,dev_in
    gpu cuMemFree_v2
    mov rcx,mod_handle
    gpu cuModuleUnload
    mov ecx,device_id
    gpu cuDevicePrimaryCtxRelease_v2

    mov ecx,-11
    call GetStdHandle
    mov rcx,rax
    lea rdx,host_buf
    mov r8d,sizeof host_buf
    call write_all
    xor ecx,ecx
    call ExitProcess
end_fn start
end
