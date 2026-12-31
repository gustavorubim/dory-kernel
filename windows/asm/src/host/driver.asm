; Shared assembly driver support. Load modules next to the executable.
.data?
device_id dd ?
sm_count dd ?
can_cooperate dd ?
ctx dq ?
mod_path db 4096 dup(?)
err_name dq ?
.data
bad_path db "Could not resolve the cubin path",0
bad_gpu db "Expected an sm_89 CUDA device",0
bad_io db "File or pipe I/O failed",0
cuda_error db "CUDA driver error",0
newline db 10
.code

; rcx = HANDLE, rdx = byte buffer, r8d = length
begin_fn write_all
    mov rbx,rcx
    mov rsi,rdx
    mov edi,r8d
write_more:
    test edi,edi
    jz wrote
    mov rcx,rbx
    mov rdx,rsi
    mov r8d,edi
    lea r9,[rsp+96]
    mov qword ptr [rsp+32],0
    call WriteFile
    test eax,eax
    jz stream_failed
    mov eax,[rsp+96]
    test eax,eax
    jz stream_failed
    add rsi,rax
    sub edi,eax
    jmp write_more
stream_failed:
    mov ecx,2
    call ExitProcess
wrote:
end_fn write_all

; Tail branches here from a normal aligned frame. These paths never return.
driver_error:
    mov ecx,eax
    lea rdx,err_name
    call cuGetErrorName
    lea rcx,cuda_error
    test eax,eax
    cmovz rcx,err_name
fatal:
    mov rsi,rcx
    mov ecx,-12
    call GetStdHandle
    mov rbx,rax
    xor r8d,r8d
error_len:
    cmp byte ptr [rsi+r8],0
    je error_out
    inc r8d
    jmp error_len
error_out:
    mov rcx,rbx
    mov rdx,rsi
    call write_all
    mov rcx,rbx
    lea rdx,newline
    mov r8d,1
    call write_all
    mov ecx,1
    call ExitProcess

begin_fn init_gpu
    xor ecx,ecx
    gpu cuInit
    lea rcx,device_id
    xor edx,edx
    gpu cuDeviceGet
    lea rcx,sm_count
    mov edx,16
    mov r8d,device_id
    gpu cuDeviceGetAttribute
    lea rcx,can_cooperate
    mov edx,95
    mov r8d,device_id
    gpu cuDeviceGetAttribute
    lea rcx,[rsp+96]
    mov edx,75
    mov r8d,device_id
    gpu cuDeviceGetAttribute
    lea rcx,[rsp+100]
    mov edx,76
    mov r8d,device_id
    gpu cuDeviceGetAttribute
    cmp dword ptr [rsp+96],8
    jne wrong_device
    cmp dword ptr [rsp+100],9
    je device_ok
wrong_device:
    abort_msg bad_gpu
device_ok:
    lea rcx,ctx
    mov edx,device_id
    gpu cuDevicePrimaryCtxRetain
    mov rcx,ctx
    gpu cuCtxSetCurrent
    xor ecx,ecx
    xor edx,edx
    gpu cuCtxSetLimit
end_fn init_gpu

; rcx = module handle destination, rdx = filename
begin_fn load_module
    mov rbx,rcx
    mov rsi,rdx
    xor ecx,ecx
    lea rdx,mod_path
    mov r8d,sizeof mod_path
    call GetModuleFileNameA
    test eax,eax
    jz no_path
    cmp eax,sizeof mod_path
    jae no_path
    lea rdi,mod_path
find_slash:
    test eax,eax
    jz no_path
    cmp byte ptr [rdi+rax-1],92
    je replace_name
    dec eax
    jmp find_slash
no_path:
    abort_msg bad_path
replace_name:
    cmp eax,sizeof mod_path
    jae no_path
    mov dl,[rsi]
    mov [rdi+rax],dl
    inc rsi
    inc eax
    test dl,dl
    jnz replace_name
    mov rcx,rbx
    lea rdx,mod_path
    gpu cuModuleLoad
end_fn load_module

; rcx = function, edx = grid size, r8d = block size, r9 = parameter vector
begin_fn launch_1d
    mov [rsp+32],r8d
    mov dword ptr [rsp+40],1
    mov dword ptr [rsp+48],1
    mov dword ptr [rsp+56],0
    mov qword ptr [rsp+64],0
    mov [rsp+72],r9
    mov qword ptr [rsp+80],0
    mov r8d,1
    mov r9d,1
    gpu cuLaunchKernel
end_fn launch_1d
