include win64.inc
include driver.asm
include files.asm
include model.asm
include verify.asm
include conditioning.asm
.code
begin_fn start
    call parse_args
    call read_model
    call init_values
    mov ecx,-11
    call GetStdHandle
    mov rsi,rax
    xor ebx,ebx
next_k:
    mov ecx,ebx
    call condition
    mov rcx,rsi
    lea rdx,condition_c
    mov r8d,sizeof condition_c
    call write_all
    inc ebx
    cmp ebx,n_loops
    jb next_k
    xor ecx,ecx
    call ExitProcess
end_fn start
end
