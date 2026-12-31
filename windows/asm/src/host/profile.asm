; Optional per-request timing. A launch may resume on another SM, so
; subtract %clock64 within an op, never across two launches.
HAS_PROFILE equ 1
extern GetEnvironmentVariableA:proc
.data
prof_env db "DORY_PROFILE",0
prof_names db "embed",0,"split",0,"mat",0,"norm",0,"add",0,"update",0,"conv",0
           db "gdp",0,"gate",0,"kv_store",0,"attention",0,"keep",0,"relate",0
           db "head",0,"rivals",0,"guess",0,"gather",0,"show",0,"note",0
           db "nvfp4",0,"mxfp8",0,"bf16",0
.data?
profile_cycles dq ?
prof_width dd ?
prof_pass dd 257 dup(?)
prof_elapsed dq 257 dup(?)
prof_n dd ?
prof_keys db (2048*256) dup(?)
prof_buf db 512 dup(?)
prof_line db 512 dup(?)
prof_error dq ?
.code
begin_fn init_profile
    lea rcx,prof_env
    xor edx,edx
    xor r8d,r8d
    call GetEnvironmentVariableA
    test eax,eax
    jz profile_off
    pin_buf profile_cycles,4096*8
    mov qword ptr [pass_desc+P_TIMES],rax
    mov ecx,-12
    call GetStdHandle
    mov prof_error,rax
profile_off:
end_fn init_profile

; The key is the verified width plus the list of independent operations
; before the grid wait. Equal shapes share a record across layers.
prof_text macro txt
    mov rcx,rax
    text_arg rdx,txt
    call append
endm
prof_num macro val
    mov rcx,rax
    mov edx,val
    call decimal_u
endm

begin_fn add_times
    ; ecx first op, edx end, r8d dispatch mode
    mov ebx,ecx
    mov r12d,edx
    cmp r8d,2
    je use_previous
    mov eax,dword ptr [pass_desc+P_T]
    mov prof_width,eax
    test ecx,ecx
    jnz use_previous
    lea rcx,prof_pass
    inc dword ptr [rcx+rax*4]
use_previous:
    mov r13d,prof_width
    imul esi,ebx,OP_BYTES
    lea rax,ops
    add rsi,rax
new_label:
    lea rdi,prof_buf
    mov byte ptr [rdi],0
    xor r14d,r14d
next_tag:
    mov eax,[rsi+kind_]
    cmp eax,12
    je advance_tag
    cmp r13d,8
    ja long_width
    cmp eax,1
    je advance_tag
    cmp eax,17
    jae advance_tag
    cmp r13d,1
    jne add_tag
    cmp eax,11
    je advance_tag
    jmp add_tag
long_width:
    cmp eax,11
    je advance_tag
    cmp eax,16
    je advance_tag
add_tag:
    mov rdx,profile_cycles
    add r14,[rdx+rbx*8]
    mov r15d,eax
    cmp prof_buf,0
    je label_empty
    mov rax,rdi
    prof_text " + "
    mov rdi,rax
label_empty:
    lea rdx,prof_names
    mov ecx,r15d
    cmp r15d,2
    jne find_name
    mov ecx,[rsi+fmt_]
    add ecx,19
find_name:
    test ecx,ecx
    jz found_name
name_byte:
    inc rdx
    cmp byte ptr [rdx-1],0
    jne name_byte
    dec ecx
    jmp find_name
found_name:
    mov rcx,rdi
    call append
    cmp r15d,2
    jne label_ready
    prof_text " "
    prof_num dword ptr [rsi+rows_]
    prof_text "x"
    prof_num dword ptr [rsi+cols_]
label_ready:
    mov rdi,rax
    cmp byte ptr [rsi+wait_],0
    je advance_tag
    lea rax,prof_buf+235
    cmp rdi,rax
    ja profile_limit
    lea rdi,prof_keys
    mov r15d,prof_n
find_key:
    test r15d,r15d
    jz create_key
    cmp [rdi],r13d
    jne test_next_key
    lea rcx,[rdi+16]
    lea rdx,prof_buf
    call equal_z
    je use_key
test_next_key:
    add rdi,256
    dec r15d
    jmp find_key
profile_limit:
    abort_msg ops_bad
create_key:
    cmp prof_n,2048
    jae profile_limit
    inc prof_n
    mov [rdi],r13d
    mov dword ptr [rdi+4],0
    mov qword ptr [rdi+8],0
    lea rcx,[rdi+16]
    lea rdx,prof_buf
    call append
use_key:
    inc dword ptr [rdi+4]
    add [rdi+8],r14
    lea rcx,prof_elapsed
    add [rcx+r13*8],r14
    add rsi,OP_BYTES
    inc ebx
    cmp ebx,r12d
    jb new_label
    jmp times_done
advance_tag:
    add rsi,OP_BYTES
    inc ebx
    cmp ebx,r12d
    jb next_tag
times_done:
end_fn add_times

begin_fn profile_send
    mov word ptr [rcx],10
    lea rdx,prof_line
    sub rcx,rdx
    lea r8d,[rcx+1]
    mov rcx,prof_error
    call write_all
end_fn profile_send

; Output the heaviest group first for each token count.
begin_fn print_profile
    cmp profile_cycles,0
    je prof_done
    mov ebx,1
print_width:
    lea rax,prof_elapsed
    mov r12,[rax+rbx*8]
    mov qword ptr [rax+rbx*8],0
    lea rax,prof_pass
    mov r13d,[rax+rbx*4]
    mov dword ptr [rax+rbx*4],0
    test r13d,r13d
    jz next_width
    test r12,r12
    jz next_width
    lea rax,prof_line
    prof_num r13d
    prof_text " passes of "
    mov rdi,rax
    mov rax,r12
    imul ecx,r13d,1000
    xor edx,edx
    div rcx
    mov edx,eax
    mov rcx,rdi
    call decimal_u
    prof_text " kcycles for "
    prof_num ebx
    prof_text " tokens"
    mov rcx,rax
    call profile_send
another_line:
    lea rdi,prof_keys
    mov ecx,prof_n
    xor r14d,r14d
largest:
    cmp [rdi],ebx
    jne not_largest
    cmp [rdi+8],r14
    jbe not_largest
    mov r14,[rdi+8]
    mov rsi,rdi
not_largest:
    add rdi,256
    dec ecx
    jnz largest
    test r14,r14
    jz next_width
    mov dword ptr [rsi],0
    mov r15d,[rsi+4]
    imul rax,r14,1000
    xor edx,edx
    div r12
    xor edx,edx
    mov ecx,10
    div ecx
    add dl,48
    mov [rsp+96],dl
    lea rcx,prof_line
    mov edx,eax
    call decimal_u
    mov byte ptr [rax],46
    mov dl,[rsp+96]
    mov [rax+1],dl
    add rax,2
    prof_text "% "
    mov rdi,rax
    mov rax,r14
    imul ecx,r13d,1000
    xor edx,edx
    div rcx
    mov edx,eax
    mov rcx,rdi
    call decimal_u
    prof_text " kcycles "
    mov rdi,rax
    mov eax,r15d
    xor edx,edx
    div r13d
    mov edx,eax
    mov rcx,rdi
    call decimal_u
    prof_text " x "
    mov rdi,rax
    mov rax,r14
    xor edx,edx
    div r15
    mov edx,eax
    mov rcx,rdi
    call decimal_u
    prof_text " cycles  "
    mov rcx,rax
    lea rdx,[rsi+16]
    call append
    mov rcx,rax
    call profile_send
    jmp another_line
next_width:
    inc ebx
    cmp ebx,CHUNK
    jbe print_width
    mov prof_n,0
prof_done:
end_fn print_profile
