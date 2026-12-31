; Decode E4M3 magnitudes without flushing subnormals. The four independent
; partial sums and the three final adds follow the order of Windows 055.
.data
scale120 dd 07b800000h
scale126 dd 07e800000h
.data?
fp8_values dd 256 dup(?)
fp4_values dd 16 dup(?)
.code
init_values proc
    lea rdx,fp8_values
    xor ecx,ecx
make_fp8:
    mov eax,ecx
    and eax,127
    shl eax,20
    movd xmm0,eax
    mulss xmm0,scale120
    mov eax,ecx
    shl eax,24
    and eax,80000000h
    movd xmm1,eax
    orps xmm0,xmm1
    movss dword ptr [rdx+rcx*4],xmm0
    inc ecx
    cmp ecx,256
    jb make_fp8
    lea rdx,fp4_values
    xor ecx,ecx
make_fp4:
    mov eax,ecx
    and eax,7
    shl eax,22
    movd xmm0,eax
    mulss xmm0,scale126
    mov eax,ecx
    shl eax,28
    and eax,80000000h
    movd xmm1,eax
    orps xmm0,xmm1
    movss dword ptr [rdx+rcx*4],xmm0
    inc ecx
    cmp ecx,16
    jb make_fp4
    ret
init_values endp

; ecx = token, rdx = normalized state. Return the exact score in xmm0.
exact_score proc
    imul r8d,ecx,3072
    imul r9d,ecx,96
    add r8,exact_w
    add r9,exact_s
    lea r10,fp8_values
    lea r11,[r8+3072]
    xorps xmm0,xmm0
score_group:
    xorps xmm1,xmm1
    xor ecx,ecx
score_four:
    movzx eax,byte ptr [r8+rcx]
    movd xmm2,dword ptr [r10+rax*4]
    movzx eax,byte ptr [r8+rcx+1]
    pinsrd xmm2,dword ptr [r10+rax*4],1
    movzx eax,byte ptr [r8+rcx+2]
    pinsrd xmm2,dword ptr [r10+rax*4],2
    movzx eax,byte ptr [r8+rcx+3]
    pinsrd xmm2,dword ptr [r10+rax*4],3
    movups xmm3,[rdx+rcx*4]
    mulps xmm2,xmm3
    addps xmm1,xmm2
    add ecx,4
    cmp ecx,32
    jb score_four
    pshufd xmm2,xmm1,55h
    addss xmm1,xmm2
    pshufd xmm2,xmm1,0aah
    addss xmm1,xmm2
    pshufd xmm2,xmm1,0ffh
    addss xmm1,xmm2
    movzx eax,byte ptr [r9]
    shl eax,23
    movd xmm2,eax
    mulss xmm1,xmm2
    addss xmm0,xmm1
    add r8,32
    inc r9
    add rdx,128
    cmp r8,r11
    jb score_group
    ret
exact_score endp
