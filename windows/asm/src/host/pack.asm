HEAD_BLOCKS equ (131072*96)
.data?
prep_handle dq ?
fn_sizes dq ?
fn_pack dq ?
fn_turn dq ?
rough dq 5 dup(?)
rough_gpu dq ?
tmp_weights dq ?
tmp_scales dq ?
tmp_codes dq ?
peak_gpu dq ?
peak_code dd ?
lowest dd ?
turn_src dq ?
turn_dst dq ?
turn_rows dd ?
turn_cols dd ?
turn_bits dd ?
.data
prep_file db "prepare.cubin",0
size_args dq tmp_weights,tmp_scales,tmp_codes,peak_gpu
pack_args dq tmp_weights,tmp_scales,tmp_codes,lowest,rough,rough+8,rough+16,rough+24
turn_args dq turn_src,turn_dst,turn_rows,turn_cols,turn_bits
.code

begin_fn prepare_module
    lea rcx,prep_handle
    lea rdx,prep_file
    call load_module
    fn_addr fn_sizes,prep_handle,"sizes"
    fn_addr fn_pack,prep_handle,"pack_head"
    fn_addr fn_turn,prep_handle,"turn"
end_fn prepare_module

begin_fn pack_output
    mov rcx,exact_w
    mov edx,131072*3072
    call lend
    mov tmp_weights,rax
    mov rcx,exact_s
    mov edx,HEAD_BLOCKS
    call lend
    mov tmp_scales,rax
    lea rcx,tmp_codes
    mov edx,HEAD_BLOCKS*4+4
    gpu cuMemAlloc_v2
    mov rcx,tmp_codes
    add rcx,HEAD_BLOCKS*4
    mov peak_gpu,rcx
    xor edx,edx
    mov r8d,4
    gpu cuMemsetD8_v2
    mov rcx,fn_sizes
    mov edx,HEAD_BLOCKS/256
    mov r8d,256
    lea r9,size_args
    call launch_1d
    lea rcx,peak_code
    mov rdx,peak_gpu
    mov r8d,4
    gpu cuMemcpyDtoH_v2
    mov eax,peak_code
    shr eax,3
    sub eax,31
    shl eax,3
    mov lowest,eax
    add eax,(127-64-4)*8
    shl eax,20
    mov dword ptr [rough+32],eax
    alloc rough,HEAD_BLOCKS*16
    alloc rough+8,HEAD_BLOCKS*4
    alloc rough+16,HEAD_BLOCKS
    alloc rough+24,131072*4
    mov rcx,fn_pack
    mov edx,131072/256
    mov r8d,256
    lea r9,pack_args
    call launch_1d
    gpu cuCtxSynchronize
    mov rcx,tmp_codes
    gpu cuMemFree_v2
    mov rcx,tmp_weights
    gpu cuMemFree_v2
    mov rcx,tmp_scales
    gpu cuMemFree_v2
    lea rcx,rough
    mov edx,sizeof rough
    call upload
    mov rough_gpu,rax
end_fn pack_output

; rcx tensor descriptor. edx = 1 for 4-bit pairs. Matrix scales use 0.
begin_fn turn_tensor
    mov rbx,rcx
    mov turn_bits,edx
    mov eax,[rbx+T_ROWS]
    mov turn_rows,eax
    mov eax,[rbx+T_COLS]
    mov ecx,edx
    shl eax,cl
    mov turn_cols,eax
    mov rcx,[rbx+T_DATA]
    mov edx,[rbx+T_BYTES]
    call lend
    mov turn_src,rax
    alloc turn_dst,[rbx+T_BYTES]
    mov [rbx+T_DEV],rax
    mov rcx,fn_turn
    mov edx,[rbx+T_BYTES]
    add edx,255
    shr edx,8
    mov r8d,256
    lea r9,turn_args
    call launch_1d
    gpu cuCtxSynchronize
    mov rcx,turn_src
    gpu cuMemFree_v2
    mov rax,turn_dst
end_fn turn_tensor
