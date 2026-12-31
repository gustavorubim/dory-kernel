; Microsoft x64 calling convention. Each frame reserves home space, launch
; arguments and private scratch. Preserve stack alignment across driver calls.
option casemap:none
extern ExitProcess:proc, GetStdHandle:proc, ReadFile:proc, WriteFile:proc
extern GetModuleFileNameA:proc, GetLastError:proc
extern cuInit:proc, cuDeviceGet:proc, cuDeviceGetAttribute:proc
extern cuDevicePrimaryCtxRetain:proc, cuDevicePrimaryCtxRelease_v2:proc
extern cuCtxSetCurrent:proc, cuCtxSynchronize:proc, cuCtxSetLimit:proc
extern cuModuleLoad:proc, cuModuleGetFunction:proc, cuModuleUnload:proc
extern cuLaunchKernel:proc, cuMemAlloc_v2:proc, cuMemFree_v2:proc
extern cuMemcpyHtoD_v2:proc, cuMemcpyDtoH_v2:proc, cuGetErrorName:proc

begin_fn macro fn
    fn proc frame
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    push r12
    .pushreg r12
    push r13
    .pushreg r13
    push r14
    .pushreg r14
    push r15
    .pushreg r15
    sub rsp,160
    .allocstack 160
    .endprolog
endm
end_fn macro fn
    add rsp,160
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
    fn endp
endm

gpu macro fn
    call fn
    test eax,eax
    jnz driver_error
endm

abort_msg macro msg
    lea rcx,msg
    jmp fatal
endm
