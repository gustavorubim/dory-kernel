; Only the replay test substitutes a deterministic proposal source.
; After the first forced batch, step one row at a time. Check the exact
; count of accepted tokens, the rewound position and the pending replay
; before the real controller takes the next step.
.data?
proposal dd 8 dup(?)
text_n dd ?
remaining dd ?
right_n dd ?
scenario dd 9 dup(?)
forced_passes dd ?
.data
forced_error db "Wrong acceptance count, rollback or replay distance",0
.code
begin_fn draft
    lea rsi,host_ids
    mov eax,text_n
    mov edx,[rsi+rax*4-4]
    mov proposal,edx
    inc forced_passes
    cmp forced_passes,1
    je first_forced
    xor ecx,ecx
    cmp forced_passes,2
    jne check_forced
    mov ecx,scenario+4
check_forced:
    cmp ecx,right_n
    jne force_wrong
    cmp ecx,to_replay
    jne force_wrong
    dec eax
    cmp eax,context_pos
    jne force_wrong
    mov eax,1
    jmp force_done
first_forced:
    mov eax,scenario
    cmp eax,8
    ja force_wrong
    test eax,eax
    jz force_wrong
    cmp eax,remaining
    jae force_wrong
    lea ecx,[rax-1]
    lea rsi,scenario+8
    lea rdi,proposal+4
    rep movsd
    jmp force_done
force_wrong:
    abort_msg forced_error
force_done:
end_fn draft
