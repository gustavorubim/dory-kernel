begin_fn create_output
    mov edx,40000000h
    xor r8d,r8d
    xor r9d,r9d
    mov qword ptr [rsp+32],2
    mov qword ptr [rsp+40],80h
    mov qword ptr [rsp+48],0
    call CreateFileA
    cmp rax,-1
    jne output_ok
    abort_msg bad_io
output_ok:
end_fn create_output

begin_fn write_logits
    mov r15,rcx
    call full_head
    call reset_state
    xor ebx,ebx
    xor esi,esi
    lea rdi,positions
score_chunk:
    mov r12d,prompt_n
    sub r12d,ebx
    mov edx,CHUNK
    cmp r12d,edx
    cmova r12d,edx
    lea rcx,host_ids
    lea rcx,[rcx+rbx*4]
    mov edx,r12d
    call make_pass
    xor ecx,ecx
    call run_pass
    mov dword ptr [pass_desc+P_N],1
score_one:
    cmp esi,pos_n
    jae score_next
    mov eax,[rdi+rsi*4]
    sub eax,ebx
    cmp eax,r12d
    jae score_next
    mov dword ptr [pass_desc+P_FROM],eax
    mov ecx,draft_end
    mov edx,op_count
    xor r8d,r8d
    call dispatch
    mov rcx,logits
    mov edx,VOCAB*4
    mov r8,r15
    call write_device
    inc esi
    jmp score_one
score_next:
    add ebx,r12d
    cmp ebx,prompt_n
    jb score_chunk
    mov rcx,r15
    call CloseHandle
end_fn write_logits

; Append the canonical reference mark to an existing directory prefix.
; ecx mark index, rdx destination. Return the terminator in rax.
begin_fn mark_name
    mov ebx,ecx
    mov rcx,rdx
    test ebx,ebx
    jnz after_embed
    text_arg rdx,"embed"
    call append
    jmp named
after_embed:
    dec ebx
    cmp ebx,14
    jae loop_mark
    text_arg rdx,"in"
    jmp number_mark
loop_mark:
    mov rsi,rcx
    lea eax,[rbx-14]
    xor edx,edx
    mov ecx,25
    div ecx
    mov rcx,rsi
    cmp eax,n_loops
    jae out_mark
    mov esi,eax
    mov ebx,edx
    cmp ebx,24
    je state_mark
    text_arg rdx,"loop"
    call append
    mov rcx,rax
    mov edx,esi
    call decimal_u
    mov byte ptr [rax],46
    lea rcx,[rax+1]
    lea edx,[rbx+14]
    call decimal_u
    jmp named
state_mark:
    text_arg rdx,"state"
    mov ebx,esi
    jmp number_mark
out_mark:
    add ebx,24
    imul eax,n_loops,25
    sub ebx,eax
    text_arg rdx,"out"
number_mark:
    call append
    mov rcx,rax
    mov edx,ebx
    call decimal_u
named:
end_fn mark_name

begin_fn write_trace
    call reset_state
    lea rcx,host_ids
    mov edx,prompt_n
    call make_pass
    lea rcx,file_path
    lea rdx,out_name
    call append
    mov byte ptr [rax],47
    lea r14,[rax+1]
    xor ebx,ebx
    xor r12d,r12d
    lea rsi,marks
trace_layer:
    mov ecx,r12d
    mov edx,[rsi]
    mov r12d,edx
    xor r8d,r8d
    call dispatch
    mov ecx,ebx
    mov rdx,r14
    call mark_name
    mov rcx,rax
    text_arg rdx,".f32"
    call append
    lea rcx,file_path
    call create_output
    mov r15,rax
    mov rcx,[rsi+8]
    imul edx,prompt_n,DIM*4
    mov r8,r15
    call write_device
    mov rcx,r15
    call CloseHandle
    add rsi,16
    inc ebx
    cmp ebx,mark_count
    jb trace_layer
    lea rdi,positions
    xor eax,eax
trace_pos:
    stosd
    inc eax
    cmp eax,prompt_n
    jb trace_pos
    mov pos_n,eax
    mov rcx,r14
    text_arg rdx,"logits.f32"
    call append
    lea rcx,file_path
    call create_output
    mov rcx,rax
    call write_logits
end_fn write_trace
