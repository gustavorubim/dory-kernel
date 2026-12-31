; Each GPU block can return up to 15 (upper bound, token) pairs per row.
; Incomplete lists and a missed threshold require the entire bound vector.
.data?
seen dq ?
rivals dq ?
logits dq ?
upper_bounds dd 131072 dup(?)
.data
bad_token db "Invalid shortlist token or nonfinite model score",0
.code

; r13d candidate, r14d best id, r15 = hidden row. Use strict pruning so
; an equal score can still win by the lower-id rule. Keep score on stack.
consider_candidate macro
local skip_it, replace_it, valid_id
    cmp r13d,131072
    jb valid_id
    abort_msg bad_token
valid_id:
    mov ecx,r13d
    mov rdx,r15
    call exact_score
    ucomiss xmm0,dword ptr [rsp+104]
    jp nonfinite
    jb skip_it
    ja replace_it
    cmp r13d,r14d
    jae skip_it
replace_it:
    mov r14d,r13d
    movss dword ptr [rsp+104],xmm0
skip_it:
endm

begin_fn best
    mov [rsp+96],ecx
    imul eax,ecx,3072*4
    mov r15,seen
    add r15,rax
    mov r12d,sm_count
    mov eax,ecx
    imul eax,r12d
    shl eax,7
    mov rsi,rivals
    add rsi,rax
    mov edx,[rsi+4]
    mov [rsp+100],edx
    mov dword ptr [rsp+104],0ff800000h
    mov r14d,131072
    xor ebx,ebx
each_block:
    mov edi,[rsi]
    cmp edi,15
    ja all_bounds
    lea rdi,[rsi+rdi*8+8]
    add rsi,8
    mov [rsp+112],rsi
shortlist:
    cmp rsi,rdi
    jae block_end
    movss xmm0,dword ptr [rsi]
    ucomiss xmm0,dword ptr [rsp+104]
    jp nonfinite
    jb next_word
    mov r13d,[rsi+4]
    consider_candidate
next_word:
    add rsi,8
    jmp shortlist
block_end:
    mov rsi,[rsp+112]
    add rsi,120
    inc ebx
    cmp ebx,r12d
    jb each_block
    movss xmm0,dword ptr [rsp+104]
    ucomiss xmm0,dword ptr [rsp+100]
    jp nonfinite
    jae selected
all_bounds:
    lea rcx,upper_bounds
    mov edx,[rsp+96]
    shl edx,19
    add rdx,logits
    mov r8d,131072*4
    gpu cuMemcpyDtoH_v2
    xor r13d,r13d
    lea rdi,upper_bounds
longlist:
    movss xmm0,dword ptr [rdi+r13*4]
    ucomiss xmm0,dword ptr [rsp+104]
    jp nonfinite
    jb next_long
    consider_candidate
next_long:
    inc r13d
    cmp r13d,131072
    jb longlist
selected:
    cmp r14d,131072
    jb token_ok
nonfinite:
    abort_msg bad_token
token_ok:
    mov eax,r14d
end_fn best
