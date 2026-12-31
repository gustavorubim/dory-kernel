; Request state, shared by trace, logits and generation.
.data?
pass_desc db P_SIZE dup(?)
page_count dd ?
context_pos dd ?
to_replay dd ?
first_note dd ?
host_ids dd 8192 dup(?)
host_copy dd (CHUNK*DIM) dup(?)
.data
too_long db "Context or pass length exceeded",0
.code

begin_fn reset_state
    mov context_pos,0
    mov to_replay,0
    mov first_note,0
    lea rsi,state_table
    mov ebx,n_states
zero_state:
    mov rcx,[rsi]
    xor edx,edx
    mov r8,[rsi+8]
    gpu cuMemsetD8_v2
    add rsi,16
    dec ebx
    jnz zero_state
end_fn reset_state

; rcx token ids, edx number in pass. Allocate one KV page at a time.
begin_fn make_pass
    mov r12,rcx
    mov ebx,edx
    lea eax,[rbx-1]
    cmp eax,CHUNK-1
    ja pass_overflow
    lea rsi,pass_desc
    mov eax,context_pos
    mov [rsi+P_POS],eax
    add eax,ebx
    cmp eax,ctx_len
    ja pass_overflow
    mov context_pos,eax
    mov [rsi+P_T],ebx
    mov [rsi+P_STORED],ebx
    mov qword ptr [rsi+P_FROM],0
    mov eax,to_replay
    mov [rsi+P_REPLAY],eax
    mov to_replay,0
    mov eax,first_note
    mov [rsi+P_NOTED],eax
    mov dword ptr [rsi+P_NOTES],0
    mov rax,next_words
    mov [rsi+P_NEXT],rax
more_pages:
    mov eax,page_count
    mov edx,eax
    shl edx,8
    cmp edx,context_pos
    jae pages_ready
    lea rcx,[rsi+P_PAST+rax*8]
    mov edx,kv_size
    gpu cuMemAlloc_v2
    inc page_count
    jmp more_pages
pass_overflow:
    abort_msg too_long
pages_ready:
    mov rdi,embedded
copy_emb:
    mov eax,[r12]
    cmp eax,VOCAB
    jae pass_overflow
    imul esi,eax,DIM*2
    add rsi,embedding
    mov ecx,DIM/4
    rep movsq
    add r12,4
    dec ebx
    jnz copy_emb
end_fn make_pass

; The full head is kept off the device until the logits command requests it.
begin_fn full_head
    mov eax,op_count
    dec eax
    imul esi,eax,OP_BYTES
    lea rdi,ops
    add rdi,rsi
    cmp qword ptr [rdi+w_],0
    jne head_loaded
    mov rcx,exact_w
    mov edx,DIM*VOCAB
    call upload
    mov [rdi+w_],rax
    mov rcx,exact_s
    mov edx,HEAD_BLOCKS
    call upload
    mov [rdi+s_],rax
    mov rcx,ops_dev
    add rcx,rsi
    mov rdx,rdi
    mov r8d,OP_BYTES
    gpu cuMemcpyHtoD_v2
head_loaded:
end_fn full_head

; rcx device input, edx length in bytes, r8 output handle.
begin_fn write_device
    mov rbx,r8
    mov esi,edx
    cmp esi,sizeof host_copy
    jbe buf_ok
    abort_msg too_long
buf_ok:
    mov rdx,rcx
    lea rcx,host_copy
    mov r8d,esi
    gpu cuMemcpyDtoH_v2
    mov rcx,rbx
    lea rdx,host_copy
    mov r8d,esi
    call write_all
end_fn write_device
