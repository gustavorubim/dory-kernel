; Diagnostic entry, separate from the engine. Accept one normalized vector.
include win64.inc
include driver.asm
include files.asm
include model.asm
include verify.asm
.data?
vector_in dd 3072 dup(?)
result dd 131072 dup(?)
.code
begin_fn start
    call parse_args
    call read_model
    call init_values
    mov ecx,-10
    call GetStdHandle
    mov rbx,rax
    lea rsi,vector_in
    mov edi,sizeof vector_in
more_data:
    mov rcx,rbx
    mov rdx,rsi
    mov r8d,edi
    lea r9,[rsp+96]
    mov qword ptr [rsp+32],0
    call ReadFile
    test eax,eax
    jz short_data
    mov eax,[rsp+96]
    test eax,eax
    jz short_data
    add rsi,rax
    sub edi,eax
    jnz more_data
    xor ebx,ebx
    lea rdi,result
next_row:
    mov ecx,ebx
    lea rdx,vector_in
    call exact_score
    movss dword ptr [rdi+rbx*4],xmm0
    inc ebx
    cmp ebx,131072
    jb next_row
    mov ecx,-11
    call GetStdHandle
    mov rcx,rax
    lea rdx,result
    mov r8d,sizeof result
    call write_all
    xor ecx,ecx
    call ExitProcess
short_data:
    abort_msg bad_io
end_fn start
end
