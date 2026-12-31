; Observe actual seven_all decisions on the test binary only. The
; generation controller calls this wrapper for each pending prefix.
.data?
decision dd 26 dup(?)
.code
begin_fn report_decision
    mov guess_count,0
    call draft
    mov ebx,eax
    lea rdi,decision
    mov eax,text_n
    stosd
    mov eax,remaining
    stosd
    mov eax,right_n
    stosd
    mov eax,guess_count
    stosd
    mov eax,ebx
    stosd
    lea rsi,guess_ids
    mov ecx,7
    rep movsd
    lea rsi,guess_conf
    mov ecx,7
    rep movsd
    lea rsi,proposal+4
    mov ecx,7
    rep movsd
    mov ecx,-12
    call GetStdHandle
    mov rcx,rax
    lea rdx,decision
    mov r8d,sizeof decision
    call write_all
    mov eax,ebx
end_fn report_decision
draft textequ <report_decision>
