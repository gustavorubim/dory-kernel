; Prefix selection. Neither the confidence network nor a suffix copy
; can emit a token. Every proposal is verified by the main network.
.data
extra_cost real4 0.09,0.15,0.21,1.29,1.38,1.41,1.47
extend_bar real4 0.55
wrong3 real4 0.4
wrong2 real4 0.65
tail_conf real4 0.85
.data?
proposal dd 8 dup(?)
guess_ids dd 7 dup(?)
guess_conf dd 7 dup(?)
guess_count dd ?
draft_room dd ?
best_gain dd ?
picked dd ?
text_n dd ?
remaining dd ?
right_n dd ?
.code

; Combine per-block softmax statistics in the same order as the control.
; ecx = proposal index.
begin_fn confidence
    mov ebx,ecx
    mov r12d,sm_count
    imul eax,ecx,12
    imul eax,r12d
    mov rsi,g_seen
    add rsi,rax
    mov rdi,rsi
    mov rdx,rsi
    mov ecx,r12d
find_high:
    movss xmm0,dword ptr [rdx]
    comiss xmm0,dword ptr [rdi]
    cmova rdi,rdx
    add rdx,12
    dec ecx
    jnz find_high
    mov eax,[rdi+8]
    cmp eax,18072
    jb valid_row
    abort_msg bad_weights
valid_row:
    mov rdx,known_ids
    mov eax,[rdx+rax*4]
    lea rcx,guess_ids
    mov [rcx+rbx*4],eax
    xorps xmm2,xmm2
sum_odds:
    movss xmm0,dword ptr [rsi]
    subss xmm0,dword ptr [rdi]
    call exp_f
    mulss xmm0,dword ptr [rsi+4]
    addss xmm2,xmm0
    add rsi,12
    dec r12d
    jnz sum_odds
    movss xmm1,one
    divss xmm1,xmm2
    imul eax,ebx,44
    add rax,odds_edges
    xor ecx,ecx
find_bin:
    comiss xmm1,dword ptr [rax+rcx*4]
    jb bin_ready
    inc ecx
    cmp ecx,11
    jb find_bin
bin_ready:
    imul eax,ebx,48
    add rax,odds_chance
    mov edx,[rax+rcx*4]
    lea rcx,guess_conf
    mov [rcx+rbx*4],edx
end_fn confidence

; rcx = source tokens, edx = count. r8d=0 uses model confidence.
; Otherwise xmm0 is the copy's first-token probability.
begin_fn consider
    mov rsi,rcx
    mov ebx,edx
    cmp ebx,draft_room
    cmova ebx,draft_room
    movss xmm1,one
    xorps xmm2,xmm2
    lea rdx,extra_cost
    lea rdi,guess_conf
    xor ecx,ecx
    xor r9d,r9d
prefix_loop:
    test r8d,r8d
    jnz copy_prob
    movss xmm0,dword ptr [rdi+rcx*4]
    jmp got_prob
copy_prob:
    test ecx,ecx
    jz got_prob
    movss xmm0,tail_conf
got_prob:
    mulss xmm1,xmm0
    addss xmm2,xmm1
    movaps xmm3,xmm2
    subss xmm3,dword ptr [rdx+rcx*4]
    comiss xmm3,best_gain
    jbe lower_gain
    movss best_gain,xmm3
    lea r9d,[rcx+1]
lower_gain:
    inc ecx
    cmp ecx,ebx
    jb prefix_loop
    test r9d,r9d
    jz no_pick
    mov picked,r9d
    mov ecx,r9d
    lea rdi,proposal+4
    rep movsd
no_pick:
end_fn consider

; The first two drafter steps already ran during selection. Reuse only
; the row that produced the most recent confirmed word.
begin_fn draft
    mov picked,0
    mov best_gain,0
    lea rsi,host_ids
    mov eax,text_n
    mov edx,[rsi+rax*4-4]
    mov proposal,edx
    mov eax,ctx_len
    sub eax,context_pos
    cmp eax,remaining
    cmova eax,remaining
    mov ecx,8
    cmp eax,ecx
    cmova eax,ecx
    dec eax
    mov draft_room,eax
    jle draft_done
    lea rdi,pass_desc
    mov eax,[rdi+P_FROM]
    add [rdi+P_POS],eax
    mov eax,[rdi+P_POS]
    add eax,[rdi+P_N]
    sub eax,508
    cmp eax,[rdi+P_NOTED]
    jle keep_notes
    mov [rdi+P_NOTED],eax
keep_notes:
    mov eax,right_n
    mov [rdi+P_FROM],eax
    mov dword ptr [rdi+P_T],1
    mov dword ptr [rdi+P_N],1
    mov ecx,ready_end
    mov edx,early_end
    mov r8d,2
    call dispatch
    mov guess_count,3
    xor ebx,ebx
more_confidence:
    mov ecx,ebx
    call confidence
    cmp ebx,2
    jne later_confidence
    cmp draft_room,3
    jle later_confidence
    movss xmm0,guess_conf
    mulss xmm0,guess_conf+4
    mulss xmm0,guess_conf+8
    comiss xmm0,extend_bar
    jb later_confidence
    mov ecx,early_end
    mov edx,draft_end
    mov r8d,2
    call dispatch
    mov guess_count,7
later_confidence:
    inc ebx
    cmp ebx,guess_count
    jb more_confidence
    lea rcx,guess_ids
    mov edx,guess_count
    xor r8d,r8d
    call consider
    ; The latest earlier occurrence of the last three tokens wins.
    ; Only try two if no three-token match exists.
    mov ebx,3
    mov r12d,text_n
try_length:
    mov edi,r12d
    dec edi
try_position:
    cmp edi,ebx
    jb shorter
    mov ecx,1
compare_suffix:
    mov edx,r12d
    sub edx,ecx
    mov eax,[rsi+rdx*4]
    mov edx,edi
    sub edx,ecx
    cmp eax,[rsi+rdx*4]
    jne before_this
    inc ecx
    cmp ecx,ebx
    jbe compare_suffix
    movss xmm0,wrong3
    cmp ebx,3
    je copy_first
    movss xmm0,wrong2
copy_first:
    mov eax,[rsi+rdi*4]
    cmp eax,guess_ids
    jne no_discount
    movss xmm1,one
    subss xmm1,guess_conf
    mulss xmm0,xmm1
no_discount:
    movss xmm1,one
    subss xmm1,xmm0
    movaps xmm0,xmm1
    lea rcx,[rsi+rdi*4]
    mov edx,r12d
    sub edx,edi
    mov r8d,1
    call consider
    jmp draft_done
before_this:
    dec edi
    jmp try_position
shorter:
    dec ebx
    cmp ebx,2
    jae try_length
draft_done:
    mov eax,picked
    inc eax
end_fn draft
