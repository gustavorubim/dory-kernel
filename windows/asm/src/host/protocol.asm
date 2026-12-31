; UTF-8 JSON lines for the numeric token protocol. Parse one request at a
; time. No speculative bytes reach stdout before CPU confirmation.
extern QueryPerformanceFrequency:proc, QueryPerformanceCounter:proc
.data?
input_h dq ?
output_h dq ?
input_buf db 8192 dup(?)
read_at dd ?
read_end dd ?
request db (256*1024+16) dup(?)
field_key db 64 dup(?)
op_name db 64 dup(?)
out_name db 4096 dup(?)
positions dd 8192 dup(?)
pos_n dd ?
have_stops dd ?
op_id dd ?
ticks_sec dq ?
ticks_begin dq ?
msg_buf db 512 dup(?)
.data
ready_msg db '{"ready": true}',10,0
chat_ready db '{"ready": true, "chat_v1": true}',10,0
done_msg db '{"done": true}',10,0
token_msg db '{"token": ',0
prompt_msg db '{"prefill": true, "prompt_tokens": ',0
secs_msg db ', "seconds": ',0
million_k real8 1000000000.0
bad_json db "Malformed or unsupported JSON request",0
.code

begin_fn read_line
    lea rdi,request
    lea rsi,input_buf
    mov ebx,read_at
    xor r12d,r12d
next_char:
    cmp ebx,read_end
    jb have_char
    mov rcx,input_h
    mov rdx,rsi
    mov r8d,sizeof input_buf
    lea r9,read_end
    mov qword ptr [rsp+32],0
    call ReadFile
    test eax,eax
    jz input_end
    cmp read_end,0
    je input_end
    xor ebx,ebx
have_char:
    mov al,[rsi+rbx]
    inc ebx
    cmp al,10
    je line_ready
    test al,al
    jz line_bad
    cmp r12d,256*1024
    jae line_bad
    stosb
    inc r12d
    jmp next_char
line_bad:
    abort_msg bad_json
input_end:
    xor eax,eax
    test r12d,r12d
    jz line_done
line_ready:
    mov read_at,ebx
    mov byte ptr [rdi],0
    mov eax,1
line_done:
end_fn read_line

; Inline scanning uses rsi. String lengths exclude the trailing zero.
white macro
local again_,ok_
again_:
    mov al,[rsi]
    cmp al,32
    je @F
    cmp al,9
    je @F
    cmp al,13
    jne ok_
    @@:
    inc rsi
    jmp again_
ok_:
endm
require_char macro c
    white
    cmp al,c
    jne json_error
    inc rsi
endm
key_equal macro s,target_
    lea rcx,field_key
    text_arg rdx,s
    call equal_z
    je target_
endm
op_equal macro s,target_
    lea rcx,op_name
    text_arg rdx,s
    call equal_z
    je target_
endm

; rdi destination, ecx capacity, consumes quoted input through rsi.
quoted macro
local read_,done_,plain_
    require_char 34
read_:
    lodsb
    cmp al,34
    je done_
    cmp al,32
    jb json_error
    cmp al,92
    jne plain_
    lodsb
    cmp al,92
    je plain_
    cmp al,34
    je plain_
    cmp al,47
    jne json_error
plain_:
    dec ecx
    jz json_error
    stosb
    jmp read_
done_:
    mov byte ptr [rdi],0
endm

numbers macro dest_,count_,max_
local num_,end_,nonempty_
    lea rdi,dest_
    xor ebx,ebx
    require_char 91
    white
    cmp al,93
    je end_
num_:
    cmp ebx,8192
    jae json_error
    white
    mov rcx,rsi
    call parse_uint
    cmp eax,max_
    jae json_error
    mov rsi,rdx
    stosd
    inc ebx
    white
    cmp al,44
    jne end_
    inc rsi
    jmp num_
end_:
    require_char 93
    mov count_,ebx
endm

begin_fn parse_line
    mov prompt_n,0
    mov remaining,0
    mov stop_n,0
    mov have_stops,0
    mov pos_n,0
    mov op_name,0
    mov out_name,0
    mov chat_request,0
    lea rsi,request
    require_char 123
next_key:
    lea rdi,field_key
    mov ecx,sizeof field_key
    quoted
    require_char 58
    key_equal "op",read_op
    key_equal "n",read_n
    key_equal "prompt",read_ids
    key_equal "positions",read_pos
    key_equal "stop_ids",read_stops
    key_equal "out",read_file
    key_equal "dir",read_file
    jmp json_error
read_op:
    lea rdi,op_name
    mov ecx,sizeof op_name
    quoted
    jmp field_end
read_file:
    lea rdi,out_name
    mov ecx,3900
    quoted
    jmp field_end
read_n:
    white
    mov rcx,rsi
    call parse_uint
    mov rsi,rdx
    mov remaining,eax
    jmp field_end
read_ids:
    numbers host_ids,prompt_n,VOCAB
    jmp field_end
read_pos:
    numbers positions,pos_n,8192
    jmp field_end
read_stops:
    numbers stop_ids,stop_n,VOCAB
    mov have_stops,1
field_end:
    white
    cmp al,44
    jne finish_obj
    inc rsi
    jmp next_key
finish_obj:
    require_char 125
    white
    test al,al
    jnz json_error
    mov eax,prompt_n
    test eax,eax
    jz json_error
    cmp eax,ctx_len
    ja json_error
    op_equal "generate",is_generate
    op_equal "chat_generate",is_chat
    cmp out_name,0
    je json_error
    op_equal "logits",is_logits
    op_equal "trace",is_trace
    jmp json_error
is_chat:
    cmp chat,1
    jne json_error
    cmp have_stops,1
    jne json_error
    mov chat_request,1
is_generate:
    mov op_id,0
    jmp parsed
is_logits:
    lea rsi,positions
    xor ecx,ecx
    xor edx,edx
check_pos:
    cmp ecx,pos_n
    jae pos_ok
    mov eax,[rsi+rcx*4]
    cmp eax,prompt_n
    jae json_error
    cmp eax,edx
    jb json_error
    mov edx,eax
    inc ecx
    jmp check_pos
pos_ok:
    mov op_id,1
    jmp parsed
is_trace:
    cmp prompt_n,CHUNK
    ja json_error
    mov op_id,2
    jmp parsed
json_error:
    abort_msg bad_json
parsed:
end_fn parse_line

begin_fn send_message
    mov rdx,rcx
    xor r8d,r8d
message_length:
    cmp byte ptr [rdx+r8],0
    je send_bytes
    inc r8d
    jmp message_length
send_bytes:
    mov rcx,output_h
    call write_all
end_fn send_message

begin_fn print_token
    mov ebx,ecx
    lea rcx,msg_buf
    lea rdx,token_msg
    call append
    mov rcx,rax
    mov edx,ebx
    call decimal_u
    mov dword ptr [rax],0a7dh
    lea rcx,msg_buf
    call send_message
end_fn print_token

begin_fn start_prefill
    cmp chat_request,0
    je timer_done
    lea rcx,ticks_begin
    call QueryPerformanceCounter
timer_done:
end_fn start_prefill

begin_fn report_prefill
    cmp chat_request,0
    je time_done
    lea rcx,[rsp+96]
    call QueryPerformanceCounter
    mov rax,[rsp+96]
    sub rax,ticks_begin
    cvtsi2sd xmm0,rax
    cvtsi2sd xmm1,ticks_sec
    divsd xmm0,xmm1
    mulsd xmm0,million_k
    cvtsd2si rax,xmm0
    xor edx,edx
    mov ecx,1000000000
    div rcx
    mov ebx,eax
    mov esi,edx
    lea rcx,msg_buf
    lea rdx,prompt_msg
    call append
    mov rcx,rax
    mov edx,prompt_n
    call decimal_u
    mov rcx,rax
    lea rdx,secs_msg
    call append
    mov rcx,rax
    mov edx,ebx
    call decimal_u
    mov rdi,rax
    mov byte ptr [rdi],46
    mov dword ptr [rdi+10],0a7dh
    mov eax,esi
    mov ecx,9
    mov ebx,10
fraction:
    xor edx,edx
    div ebx
    add dl,48
    mov [rdi+rcx],dl
    dec ecx
    jnz fraction
    lea rcx,msg_buf
    call send_message
time_done:
end_fn report_prefill
