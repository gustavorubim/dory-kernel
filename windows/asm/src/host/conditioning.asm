; Load-time math. No CRT or libdevice. Keep source products in single
; precision and accumulate the small conditioning projections in double.
.data
one real4 1.0
two real4 2.0
hundred real8 100.0
minus_inv128 real8 -0.0078125
quarter real4 0.25
suffix_w db ".weight",0
suffix_s db ".weight_scale",0
suffix_s2 db ".weight_scale_2",0
suffix_b db ".bias",0
.data?
key_buf db 128 dup(?)
embedding_c dd 512 dup(?)
hidden_c dd 256 dup(?)
condition_c dd 256 dup(?)
.code

text_arg macro reg,s
local text_
    .data
    text_ db s,0
    .code
    lea reg,text_
endm

; x87 ST(0) to 2^ST(0). Reduce the argument to [-0.5,0.5].
pow_two macro
    fld st(0)
    frndint
    fxch st(1)
    fsub st(0),st(1)
    f2xm1
    fld1
    faddp st(1),st(0)
    fscale
    fstp st(1)
endm

exp_f proc
    movss dword ptr [rsp+8],xmm0
    fld dword ptr [rsp+8]
    fldl2e
    fmulp st(1),st(0)
    pow_two
    fstp dword ptr [rsp+8]
    movss xmm0,dword ptr [rsp+8]
    ret
exp_f endp

log_one_plus proc
    movss dword ptr [rsp+8],xmm0
    fldln2
    fld dword ptr [rsp+8]
    fld1
    faddp st(1),st(0)
    fyl2x
    fstp dword ptr [rsp+8]
    movss xmm0,dword ptr [rsp+8]
    ret
log_one_plus endp

; Build the key before resolving relative layer names.
begin_fn with_suffix
    mov rbx,rdx
    mov rdx,rcx
    lea rcx,key_buf
    call append
    mov rcx,rax
    mov rdx,rbx
    call append
    lea rcx,key_buf
    call lookup
end_fn with_suffix

begin_fn matrix_meta
    mov rsi,rcx
    lea rdx,suffix_w
    call with_suffix
    mov rbx,rax
    cmp dword ptr [rbx+T_FMT],B16
    je meta_complete
    cmp qword ptr [rbx+T_AUX],0
    jne meta_complete
    mov rcx,rsi
    lea rdx,suffix_s
    call with_suffix
    mov [rbx+T_AUX],rax
    mov ecx,[rbx+T_BYTES]
    mov edx,[rax+T_BYTES]
    cmp dword ptr [rbx+T_FMT],NF4
    jne mx_scale
    shl edx,3
    cmp edx,ecx
    jne invalid_meta
    mov rcx,rsi
    lea rdx,suffix_s2
    call with_suffix
    cmp dword ptr [rax+T_BYTES],4
    jne invalid_meta
    mov rdx,[rax+T_DATA]
    mov eax,[rdx]
    mov [rbx+T_TOP],eax
    jmp meta_complete
mx_scale:
    cmp dword ptr [rbx+T_FMT],MF8
    jne invalid_meta
    shl edx,5
    cmp edx,ecx
    jne invalid_meta
    mov ecx,[rax+T_BYTES]
    mov rsi,[rax+T_DATA]
    xor edx,edx
max_size:
    movzx eax,byte ptr [rsi]
    cmp eax,edx
    cmova edx,eax
    inc rsi
    dec ecx
    jnz max_size
    mov [rbx+T_TOP],edx
    jmp meta_complete
invalid_meta:
    abort_msg invalid_model
meta_complete:
    mov rax,rbx
end_fn matrix_meta

; rcx tensor record, rdx destination, r8d number of floats.
begin_fn widen_bf
    cmp dword ptr [rcx+T_FMT],B16
    jne bf_bad
    lea eax,[r8+r8]
    cmp [rcx+T_BYTES],eax
    jne bf_bad
    mov rsi,[rcx+T_DATA]
    mov rdi,rdx
    mov ecx,r8d
widen_loop:
    movzx eax,word ptr [rsi]
    shl eax,16
    stosd
    add rsi,2
    dec ecx
    jnz widen_loop
    jmp bf_end
bf_bad:
    abort_msg invalid_model
bf_end:
end_fn widen_bf

bf_vector macro s,dest,count_
    tensor s
    mov rcx,rax
    lea rdx,dest
    mov r8d,count_
    call widen_bf
endm

; rcx base key, rdx input vector, r8 output vector, r9d output dimension.
begin_fn affine
    mov rsi,rcx
    mov r12,rdx
    mov rdi,r8
    mov r13d,r9d
    call matrix_meta
    mov rbx,rax
    cmp [rbx+T_ROWS],r13d
    jne affine_bad
    mov rcx,rsi
    lea rdx,suffix_b
    call with_suffix
    mov rcx,rax
    mov rdx,rdi
    mov r8d,r13d
    call widen_bf
    mov r14d,[rbx+T_COLS]
    cmp dword ptr [rbx+T_FMT],NF4
    jne affine_cols
    shl r14d,1
affine_cols:
    cmp r14d,512
    je affine_start
    cmp r14d,256
    je affine_start
affine_bad:
    abort_msg invalid_model
affine_start:
    lea r10,fp8_values
    lea r11,fp4_values
    mov rsi,[rbx+T_DATA]
    mov r15,[rbx+T_AUX]
    test r15,r15
    jz next_affine
    mov r15,[r15+T_DATA]
next_affine:
    xor ecx,ecx
    xorpd xmm0,xmm0
    cmp dword ptr [rbx+T_FMT],B16
    je bf_row
    cmp dword ptr [rbx+T_FMT],MF8
    je mx_row
nf_row:
    movzx eax,byte ptr [r15]
    movss xmm3,dword ptr [r10+rax*4]
    inc r15
nf_pair:
    movzx edx,byte ptr [rsi]
    inc rsi
    mov eax,edx
    and eax,15
    shr edx,4
    movss xmm1,dword ptr [r11+rax*4]
    movss xmm2,dword ptr [r11+rdx*4]
    mulss xmm1,xmm3
    mulss xmm2,xmm3
    mulss xmm1,dword ptr [rbx+T_TOP]
    mulss xmm2,dword ptr [rbx+T_TOP]
    mulss xmm1,dword ptr [r12+rcx*4]
    mulss xmm2,dword ptr [r12+rcx*4+4]
    cvtss2sd xmm1,xmm1
    cvtss2sd xmm2,xmm2
    addsd xmm0,xmm1
    addsd xmm0,xmm2
    add ecx,2
    test ecx,15
    jnz nf_pair
    cmp ecx,r14d
    jb nf_row
    jmp affine_store
mx_row:
    movzx eax,byte ptr [r15]
    inc r15
    shl eax,23
    movd xmm2,eax
mx_group:
    movzx eax,byte ptr [rsi]
    inc rsi
    movss xmm1,dword ptr [r10+rax*4]
    mulss xmm1,xmm2
    mulss xmm1,dword ptr [r12+rcx*4]
    cvtss2sd xmm1,xmm1
    addsd xmm0,xmm1
    inc ecx
    test ecx,31
    jnz mx_group
    cmp ecx,r14d
    jb mx_row
    jmp affine_store
bf_row:
    movzx eax,word ptr [rsi]
    add rsi,2
    shl eax,16
    movd xmm1,eax
    mulss xmm1,dword ptr [r12+rcx*4]
    cvtss2sd xmm1,xmm1
    addsd xmm0,xmm1
    inc ecx
    cmp ecx,r14d
    jb bf_row
affine_store:
    cvtsd2ss xmm0,xmm0
    addss xmm0,dword ptr [rdi]
    movss dword ptr [rdi],xmm0
    add rdi,4
    dec r13d
    jnz next_affine
end_fn affine

project macro s,src_,dst_,rows_
    text_arg rcx,s
    lea rdx,src_
    lea r8,dst_
    mov r9d,rows_
    call affine
endm

; ecx is the zero-based loop number. Conditioning depends only on k and K.
begin_fn condition
    inc ecx
    cvtsi2ss xmm0,ecx
    cvtsi2ss xmm1,n_loops
    divss xmm0,xmm1
    mulss xmm1,quarter
    movss dword ptr [rsp+96],xmm0
    movss dword ptr [rsp+100],xmm1
    lea rdi,embedding_c
    xor ebx,ebx
condition_half:
    xor esi,esi
frequency:
    mov [rsp+104],esi
    fild dword ptr [rsp+104]
    fmul qword ptr minus_inv128
    fld qword ptr hundred
    fyl2x
    pow_two
    fmul qword ptr hundred
    fmul dword ptr [rsp+rbx*4+96]
    fsincos
    fstp dword ptr [rdi+rsi*4]
    fstp dword ptr [rdi+rsi*4+512]
    inc esi
    cmp esi,128
    jb frequency
    add rdi,1024
    inc ebx
    cmp ebx,2
    jb condition_half
    project "model.loop_conditioner.mlp.0",embedding_c,hidden_c,256
    lea rdi,hidden_c
    mov ebx,256
activate:
    mov eax,[rdi]
    xor eax,80000000h
    movd xmm0,eax
    call exp_f
    addss xmm0,one
    movss xmm1,dword ptr [rdi]
    divss xmm1,xmm0
    movss dword ptr [rdi],xmm1
    add rdi,4
    dec ebx
    jnz activate
    project "model.loop_conditioner.mlp.2",hidden_c,condition_c,256
end_fn condition
