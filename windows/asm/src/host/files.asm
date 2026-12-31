; Read-only mappings, argument and decimal helpers for the fixed Dory CLI.
extern GetCommandLineA:proc, CreateFileA:proc, GetFileSizeEx:proc
extern CreateFileMappingA:proc, MapViewOfFile:proc, CloseHandle:proc

.data?
file_path db 4096 dup(?)
model_dir dq ?
argv_text db 32768 dup(?)
argv_table dq 32 dup(?)
n_args dd ?
.data
opt_model db "--model",0
opt_ctx db "--ctx",0
opt_loops db "--loops",0
opt_chat db "--chat",0
usage db "Expected --model directory --loops 2 --ctx 4096 [--chat 1]",0
bad_file db "Cannot open or map input file",0
bad_number db "Expected a non-negative 32-bit integer",0
ctx_len dd 4096
n_loops dd 2
chat dd 0

.code
; Convert the unsigned integer starting at rcx. Return first unused byte in rdx.
parse_uint proc
    mov rdx,rcx
    xor eax,eax
    movzx ecx,byte ptr [rdx]
    sub ecx,48
    cmp ecx,9
    ja bad_uint
digits:
    imul rax,rax,10
    add rax,rcx
    mov rcx,rax
    shr rcx,32
    jnz bad_uint
    inc rdx
    movzx ecx,byte ptr [rdx]
    sub ecx,48
    cmp ecx,9
    jbe digits
    ret
bad_uint:
    sub rsp,40
    abort_msg bad_number
parse_uint endp

; Append a zero-terminated string to rcx. Return the terminator address.
append proc
    mov rax,rcx
append_char:
    mov cl,[rdx]
    mov [rax],cl
    test cl,cl
    jz append_done
    inc rdx
    inc rax
    jmp append_char
append_done:
    ret
append endp

; Write an unsigned decimal at rcx, return the terminator in rax.
decimal_u proc
    mov r8,rcx
    mov eax,edx
    mov r9d,10
    xor r10d,r10d
divide_10:
    xor edx,edx
    div r9d
    add dl,48
    mov [rsp+r10+8],dl
    inc r10
    test eax,eax
    jnz divide_10
write_digits:
    dec r10
    mov dl,[rsp+r10+8]
    mov [r8],dl
    inc r8
    test r10,r10
    jnz write_digits
    mov byte ptr [r8],0
    mov rax,r8
    ret
decimal_u endp

; Compare two zero-terminated byte strings. ZF is set for equality.
equal_z proc
    mov al,[rcx]
    cmp al,[rdx]
    jne unequal
    test al,al
    jz unequal
    inc rcx
    inc rdx
    jmp equal_z
unequal:
    ret
equal_z endp

begin_fn parse_args
    call GetCommandLineA
    mov rsi,rax
    lea rdi,argv_text
    lea rbx,argv_table
    xor r12d,r12d
arg_start:
    mov al,[rsi]
    test al,al
    jz arg_list
    inc rsi
    cmp al,32
    jbe arg_start
    cmp r12d,32
    jae bad_args
    mov [rbx+r12*8],rdi
    inc r12d
    xor edx,edx
arg_char:
    cmp al,34
    jne arg_plain
    xor edx,1
    jmp arg_next
arg_plain:
    test edx,edx
    jnz arg_copy
    cmp al,32
    jbe arg_end
arg_copy:
    stosb
arg_next:
    lodsb
    test al,al
    jnz arg_char
    dec rsi
arg_end:
    test edx,edx
    jnz bad_args
    mov byte ptr [rdi],0
    inc rdi
    jmp arg_start
arg_list:
    mov n_args,r12d
    test r12d,1
    jz bad_args
    mov edi,1
arg_pair:
    cmp edi,r12d
    jae args_done
    mov rsi,[rbx+rdi*8]
    mov r13,[rbx+rdi*8+8]
    add edi,2
    mov rcx,rsi
    lea rdx,opt_model
    call equal_z
    jne numeric_arg
    mov model_dir,r13
    jmp arg_pair
numeric_arg:
    mov rcx,r13
    call parse_uint
    cmp byte ptr [rdx],0
    jne bad_args
    mov r14d,eax
    mov rcx,rsi
    lea rdx,opt_ctx
    call equal_z
    jne try_loops
    mov ctx_len,r14d
    jmp arg_pair
try_loops:
    mov rcx,rsi
    lea rdx,opt_loops
    call equal_z
    jne try_chat
    mov n_loops,r14d
    jmp arg_pair
try_chat:
    mov rcx,rsi
    lea rdx,opt_chat
    call equal_z
    jne bad_args
    mov chat,r14d
    jmp arg_pair
bad_args:
    abort_msg usage
args_done:
    cmp model_dir,0
    je bad_args
    mov eax,ctx_len
    dec eax
    cmp eax,8191
    ja bad_args
    mov eax,n_loops
    dec eax
    cmp eax,3
    ja bad_args
    cmp chat,1
    ja bad_args
end_fn parse_args

; rcx = absolute path. rax is the mapped start, rdx the byte length.
begin_fn map_path
    mov edx,80000000h
    mov r8d,1
    xor r9d,r9d
    mov qword ptr [rsp+32],3
    mov qword ptr [rsp+40],10000000h
    mov qword ptr [rsp+48],0
    call CreateFileA
    cmp rax,-1
    je map_failed
    mov rbx,rax
    mov rcx,rbx
    lea rdx,[rsp+96]
    call GetFileSizeEx
    test eax,eax
    jz map_failed
    mov rcx,rbx
    xor edx,edx
    mov r8d,2
    xor r9d,r9d
    mov qword ptr [rsp+32],0
    mov qword ptr [rsp+40],0
    call CreateFileMappingA
    test rax,rax
    jz map_failed
    mov rsi,rax
    mov rcx,rbx
    call CloseHandle
    mov rcx,rsi
    mov edx,4
    xor r8d,r8d
    xor r9d,r9d
    mov qword ptr [rsp+32],0
    call MapViewOfFile
    test rax,rax
    jnz mapped
map_failed:
    abort_msg bad_file
mapped:
    mov rdi,rax
    mov rcx,rsi
    call CloseHandle
    mov rax,rdi
    mov rdx,[rsp+96]
end_fn map_path

; rcx = suffix beginning with a slash
begin_fn map_model
    mov rbx,rcx
    mov rdx,model_dir
    xor eax,eax
dir_size:
    cmp byte ptr [rdx+rax],0
    je dir_ok
    inc eax
    cmp eax,sizeof file_path-128
    jb dir_size
    abort_msg bad_path
dir_ok:
    lea rcx,file_path
    call append
    mov rcx,rax
    mov rdx,rbx
    call append
    lea rcx,file_path
    call map_path
end_fn map_model
