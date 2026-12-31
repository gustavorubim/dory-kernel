; Driver entry for the hand-authored PTX pipeline. Reject unsupported
; grids before launch. Keep long prompt dispatches in bounded segments.
.data?
device_module dq ?
pipeline_fn dq ?
gpu_pass dq ?
gpu_counter dq ?
op_first dd ?
op_last dd ?
op_mode dd ?
.data
pipeline_name db "pipeline.cubin",0
device_unsupported db "Expected cooperative sm_89 launch with a resident block per SM",0
op_params dq ops_dev,op_first,op_last,gpu_pass,gpu_counter,op_mode
.code
begin_fn load_device
    cmp can_cooperate,0
    je wrong_grid
    cmp sm_count,46
    jne wrong_grid
    lea rcx,device_module
    lea rdx,pipeline_name
    call load_module
    fn_addr pipeline_fn,device_module,"pipeline"
    lea rcx,[rsp+96]
    mov rdx,pipeline_fn
    mov r8d,512
    xor r9d,r9d
    gpu cuOccupancyMaxActiveBlocksPerMultiprocessor
    cmp dword ptr [rsp+96],1
    jl wrong_grid
    alloc gpu_pass,P_SIZE
    alloc gpu_counter,4
    jmp reserved_grid
wrong_grid:
    abort_msg device_unsupported
reserved_grid:
end_fn load_device

begin_fn dispatch
    cmp ecx,edx
    jae dispatch_done
    mov op_first,ecx
    mov [rsp+112],ecx
    mov ebx,edx
    mov op_mode,r8d
    mov rcx,gpu_pass
    lea rdx,pass_desc
    mov r8d,P_SIZE
    gpu cuMemcpyHtoD_v2
dispatch_chunk:
    mov eax,op_first
    add eax,48
    cmp eax,ebx
    cmova eax,ebx
    mov op_last,eax
    mov rcx,gpu_counter
    xor edx,edx
    mov r8d,4
    gpu cuMemsetD8_v2
    mov rcx,pipeline_fn
    mov edx,sm_count
    mov r8d,1
    mov r9d,1
    mov dword ptr [rsp+32],512
    mov dword ptr [rsp+40],1
    mov dword ptr [rsp+48],1
    mov dword ptr [rsp+56],0
    mov qword ptr [rsp+64],0
    lea rax,op_params
    mov [rsp+72],rax
    gpu cuLaunchCooperativeKernel
    mov eax,op_last
    mov op_first,eax
    cmp eax,ebx
    jb dispatch_chunk
    gpu cuCtxSynchronize
    ifdef HAS_PROFILE
        cmp profile_cycles,0
        je dispatch_done
        mov ecx,[rsp+112]
        mov edx,ebx
        mov r8d,op_mode
        call add_times
    endif
dispatch_done:
end_fn dispatch
