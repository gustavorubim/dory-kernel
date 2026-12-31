; The deployed seven_all layout. Matrices share weights across seven turns.
.data?
odds_edges dq ?
odds_chance dq ?
known_ids dq ?
row_ids dd 131072 dup(?)
g_cursor dq ?
g_limit dq ?
g_seen dq ?
.data
g_path db "..\..\src\guesser.bin",0
bad_weights db "Missing or invalid deployed seven_all weights",0
.code

; rcx byte length. Pad every slice for the verifier's final vector load.
begin_fn g_load
    mov ebx,ecx
    mov rsi,g_cursor
    add g_cursor,rcx
    mov rax,g_limit
    cmp g_cursor,rax
    ja g_invalid
    add ecx,2048
    call take
    mov rdi,rax
    mov rcx,rax
    mov rdx,rsi
    mov r8d,ebx
    gpu cuMemcpyHtoD_v2
    mov rax,rdi
    jmp g_done
g_invalid:
    abort_msg bad_weights
g_done:
end_fn g_load

g_matrix macro disp_,height_,width_,has_cols:=<0>
    mov ecx,height_*4
    call g_load
    mov [rdi+disp_+8],rax
    if has_cols ne 0
        mov ecx,(width_)*4
        call g_load
        mov [rdi+disp_+16],rax
    endif
    mov ecx,(height_)*(width_)
    call g_load
    mov [rdi+disp_],rax
endm

begin_fn load_seven
    xor ecx,ecx
    lea rdx,file_path
    mov r8d,sizeof file_path
    call GetModuleFileNameA
    cmp eax,sizeof file_path-48
    jae bad_seven
    lea rbx,file_path
find_dir:
    test eax,eax
    jz bad_seven
    cmp byte ptr [rbx+rax-1],92
    je have_dir
    dec eax
    jmp find_dir
have_dir:
    lea rcx,[rbx+rax]
    lea rdx,g_path
    call append
    mov rcx,rbx
    call map_path
    cmp rdx,30085560
    jne bad_seven
    add rdx,rax
    mov g_limit,rdx
    cmp dword ptr [rax],512
    jne bad_seven
    cmp dword ptr [rax+4],18072
    jne bad_seven
    cmp dword ptr [rax+8],2048
    jne bad_seven
    cmp dword ptr [rax+12],2
    jne bad_seven
    cmp dword ptr [rax+16],0
    jne bad_seven
    add rax,20
    mov odds_edges,rax
    add rax,7*11*4
    mov odds_chance,rax
    add rax,7*12*4
    mov known_ids,rax
    mov rsi,rax
    add rax,18072*4
    mov g_cursor,rax
    lea rdi,row_ids
    mov eax,-1
    mov ecx,VOCAB
    rep stosd
    lea rdi,row_ids
    xor ecx,ecx
word_map:
    mov eax,[rsi+rcx*4]
    cmp eax,VOCAB
    jae bad_seven
    mov [rdi+rax*4],ecx
    inc ecx
    cmp ecx,18072
    jb word_map
    lea rdi,g_views
    mov dword ptr [rdi],18072
    lea rcx,row_ids
    mov edx,VOCAB*4
    call upload
    mov [rdi+8],rax
    g_matrix G_V,512,9216,1
    g_matrix G_E,18072,512
    g_matrix G_U,18072,512
    g_matrix G_A,512,512
    lea rsi,[rdi+G_A]
    add rdi,G_A+24
    mov ecx,5*3
    rep movsq
    lea rdi,g_views+G_LAYER
    mov ebx,2
read_network:
    g_matrix 0,512,512
    g_matrix 24,512,512
    g_matrix 48,2048,512
    g_matrix 72,2048,512
    add rdi,96
    dec ebx
    jnz read_network
    lea rsi,g_views+G_LAYER
    mov ecx,6*2*96/8
    rep movsq
    lea rdi,g_views+G_NOTES
    mov ebx,2
read_notes:
    g_matrix 0,512,512
    g_matrix 24,512,512
    alloc [rdi+48],520*512*4
    alloc [rdi+56],520*512*4
    add rdi,64
    dec ebx
    jnz read_notes
    mov rax,g_cursor
    cmp rax,g_limit
    jne bad_seven
    lea rdi,g_views
    mov rax,buf_rows
    mov [rdi+G_HIDDEN],rax
    imul ecx,sm_count,8*8
    call take
    mov [rdi+G_BEST],rax
    alloc [rdi+G_A1],8*512*4
    alloc [rdi+G_EARLY],CHUNK*512*4
    alloc [rdi+G_Q],8*512*4
    alloc [rdi+G_O],512*4
    imul ecx,sm_count,66*4
    call take
    mov [rdi+G_FOUND],rax
    imul ecx,sm_count,512*4
    call take
    mov [rdi+G_PART],rax
    alloc [rdi+G_Z],512*4
    imul ecx,sm_count,7*12
    call take
    mov [rdi+G_ODDS],rax
    imul ecx,sm_count,7*12
    call pinned
    mov [rdi+G_SEEN],rax
    mov g_seen,rax
    add rdi,G_SIZE
    mov ebx,1
copy_views:
    lea rsi,g_views
    mov ecx,G_SIZE/8
    rep movsq
    imul eax,sm_count,8
    imul eax,ebx
    add [rdi-G_SIZE+G_BEST],rax
    imul eax,ebx,512*4
    add [rdi-G_SIZE+G_A1],rax
    add [rdi-G_SIZE+G_Q],rax
    inc ebx
    cmp ebx,8
    jb copy_views
    lea rcx,g_views
    mov edx,sizeof g_views
    call upload
    mov g_gpu,rax
    jmp seven_ready
bad_seven:
    abort_msg bad_weights
seven_ready:
end_fn load_seven
