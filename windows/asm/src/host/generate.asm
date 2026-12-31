; All context positions are absolute. A verifier pass stores GDP state
; after the one guaranteed input. Only accepted draft inputs are replayed.
.data?
prompt_n dd ?
stop_n dd ?
stop_ids dd 8192 dup(?)
chat_request dd ?
stopped dd ?
.data
invalid_request db "Invalid token request",0
.code

begin_fn run_pass
    mov ebx,ecx
    xor ecx,ecx
    mov edx,body_end
    xor r8d,r8d
    call dispatch
    test ebx,ebx
    jz pass_finished
    mov ecx,body_end
    mov edx,ready_end
    mov r8d,1
    call dispatch
pass_finished:
end_fn run_pass

begin_fn read_prompt
    xor ebx,ebx
    lea r12,host_ids
    lea r13,pass_desc
read_chunk:
    mov r14d,prompt_n
    sub r14d,ebx
    mov esi,CHUNK
    cmp r14d,esi
    cmovb esi,r14d
    cmp r14d,CHUNK
    jbe tail_ready
    cmp r14d,CHUNK+8
    ja tail_ready
    sub esi,8
tail_ready:
    lea rcx,[r12+rbx*4]
    mov edx,esi
    call make_pass
    mov eax,esi
    add ebx,eax
    dec eax
    mov [r13+P_FROM],eax
    mov dword ptr [r13+P_N],1
    cmp esi,8
    ja take_notes
    mov eax,context_pos
    dec eax
    mov first_note,eax
    mov [r13+P_NOTED],eax
    jmp prompt_run
take_notes:
    mov ecx,esi
    cmp esi,r14d
    jne note_count
    dec ecx
note_count:
    mov [r13+P_NOTES],ecx
    mov eax,ebx
    sub eax,esi
    lea rsi,[r12+rax*4+4]
    mov rdi,next_words
    rep movsd
prompt_run:
    xor ecx,ecx
    cmp ebx,prompt_n
    sete cl
    call run_pass
    cmp ebx,prompt_n
    jb read_chunk
end_fn read_prompt

begin_fn confirm_token
    mov ebx,eax
    mov ecx,text_n
    cmp ecx,ctx_len
    jb append_it
    abort_msg too_long
append_it:
    lea rdi,host_ids
    mov [rdi+rcx*4],ebx
    inc text_n
    dec remaining
    mov ecx,ebx
    call print_token
    cmp chat_request,0
    je confirmed
    mov ecx,stop_n
    test ecx,ecx
    jz confirmed
    lea rdi,stop_ids
    mov eax,ebx
    repne scasd
    jne confirmed
    mov stopped,1
confirmed:
end_fn confirm_token

begin_fn generate
    mov stopped,0
    mov eax,prompt_n
    mov text_n,eax
    add eax,remaining
    jc invalid_length
    cmp eax,ctx_len
    ja invalid_length
    cmp remaining,1
    jl invalid_length
    call start_prefill
    call reset_state
    call read_prompt
    call report_prefill
    xor ecx,ecx
    call best
    call confirm_token
    mov right_n,0
    lea rsi,proposal
generation_pass:
    cmp remaining,0
    je generated
    cmp stopped,0
    jne generated
    call draft
    mov r12d,eax
    mov rcx,rsi
    mov edx,r12d
    call make_pass
    mov dword ptr [pass_desc+P_N],r12d
    mov dword ptr [pass_desc+P_STORED],1
    mov ecx,1
    call run_pass
    xor ebx,ebx
verify_prefix:
    mov ecx,ebx
    call best
    mov r13d,eax
    call confirm_token
    cmp stopped,0
    jne generated
    lea eax,[rbx+1]
    cmp eax,r12d
    jae rewind_tail
    cmp [rsi+rax*4],r13d
    jne rewind_tail
    inc ebx
    jmp verify_prefix
rewind_tail:
    sub r12d,ebx
    dec r12d
    sub context_pos,r12d
    mov to_replay,ebx
    mov right_n,ebx
    jmp generation_pass
invalid_length:
    abort_msg invalid_request
generated:
end_fn generate
