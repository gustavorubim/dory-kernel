; Recorded pass. A work descriptor holds kernel arguments and optional
; dependencies. The final op of an independent group owns the grid barrier.
.data?
ops db (4096*OP_BYTES) dup(?)
op_count dd ?
ops_dev dq ?
group_at dd ?
marks dq 512 dup(?)
mark_count dd ?
body_end dd ?
ready_end dd ?
early_end dd ?
draft_end dd ?
state_table dq 256 dup(?)
n_states dd ?
layer_types db 52 dup(?)
kv_size dd ?
buf_in dq ?
buf_u dq ?
buf_x dq ?
buf_h dq ?
buf_z dq ?
buf_o dq ?
buf_state dq ?
buf_scratch dq ?
buf_ga dq ?
buf_gb dq ?
buf_halves dq ?
buf_live dq ?
buf_rows dq ?
buf_aux dq ?
buf_spread dq ?
embedded dq ?
next_words dq ?
g_gpu dq ?
g_views db (G_SIZE*8) dup(?)
local_vec dd (11264*4) dup(?)
v_scale dd 3072 dup(?)
v_gate dd 3072 dup(?)
v_shift dd 3072 dup(?)
v_ad dd 256 dup(?)
v_temp dd 3072 dup(?)
v_alpha dd 3072 dup(?)
v_entry dd 3072 dup(?)
v_ones dd 3072 dup(?)
v_rate dd 96 dup(?)
buf_io dq ?
res_gate dq ?
split_ptr dq ?
l_index dd ?
loop_id dd ?
.data
work_scale real4 1.1625,1.63125,2.6
config_file db "/config.json",0
layer_tag db '"layer_types"',0
ops_bad db "Invalid layer, state or operation count",0
.code

; Read the config's layer order. Only accept the supported mixer names.
begin_fn read_types
    lea rcx,config_file
    call map_model
    mov rsi,rax
    lea rbx,[rax+rdx]
    lea rdi,layer_types
    xor r12d,r12d
seek_tag:
    lea rax,[rsi+14]
    cmp rax,rbx
    jae types_bad
    lea rdx,layer_tag
    xor ecx,ecx
tag_scan:
    mov al,[rdx+rcx]
    test al,al
    jz tag_found
    cmp al,[rsi+rcx]
    jne tag_next
    inc ecx
    jmp tag_scan
tag_next:
    inc rsi
    jmp seek_tag
tag_found:
    add rsi,rcx
type_start:
    cmp rsi,rbx
    jae types_bad
    lodsb
    cmp al,93
    je type_end
    cmp al,34
    jne type_start
    cmp r12d,52
    jae types_bad
    cmp rsi,rbx
    jae types_bad
    cmp byte ptr [rsi],"m"
    je type_mlp
    cmp byte ptr [rsi],"l"
    je type_gdp
    text_arg rdx,"full_attention"
    mov al,"A"
    jmp type_name
type_mlp:
    text_arg rdx,"mlp"
    mov al,"M"
    jmp type_name
type_gdp:
    text_arg rdx,"linear_attention"
    mov al,"G"
type_name:
    stosb
    inc r12d
type_check:
    cmp rsi,rbx
    jae types_bad
    lodsb
    cmp al,34
    je type_done
    cmp al,[rdx]
    jne types_bad
    inc rdx
    jmp type_check
type_done:
    cmp byte ptr [rdx],0
    je type_start
types_bad:
    abort_msg ops_bad
type_end:
    cmp r12d,52
    jne types_bad
end_fn read_types

; Reserve peak scratch according to lifetimes. KV is allocated per page later.
begin_fn buffers
    alloc buf_in,CHUNK*DIM*4
    alloc buf_u,CHUNK*DIM*4
    alloc buf_x,CHUNK*DIM*4
    alloc buf_h,CHUNK*DIM*4
    alloc buf_z,CHUNK*DIM*4
    alloc buf_o,CHUNK*DIM*4
    alloc buf_state,CHUNK*DIM*4
    alloc buf_scratch,CHUNK*FFN*4
    alloc buf_ga,CHUNK*96*4
    alloc buf_gb,CHUNK*288*4
    alloc buf_halves,CHUNK*(FFN+1)*4
    alloc buf_live,FFN/4
    alloc buf_rows,3*SCORED*DIM*4
    alloc logits,SCORED*VOCAB*4
    alloc buf_spread,SCORED*DIM*4
    imul ecx,sm_count,8*3072*4
    cmp ecx,CHUNK*(8*12+96*4)*4
    jae aux_sized
    mov ecx,CHUNK*(8*12+96*4)*4
aux_sized:
    call take
    mov buf_aux,rax
    pin_buf embedded,CHUNK*DIM*2
    pin_buf next_words,CHUNK*4
    pin_buf seen,SCORED*DIM*4
    imul ecx,sm_count,SCORED*128
    call pinned
    mov rivals,rax
end_fn buffers

begin_fn zeroable
    mov ebx,ecx
    call take
    lea rdx,state_table
    mov ecx,n_states
    cmp ecx,128
    jb state_ok
    abort_msg ops_bad
state_ok:
    shl ecx,4
    mov [rdx+rcx],rax
    mov [rdx+rcx+8],rbx
    inc n_states
end_fn zeroable

; Callers keep the current operation in rdi.
begin_fn emit_op
    mov eax,op_count
    cmp eax,4096
    jb op_fits
    abort_msg ops_bad
op_fits:
    imul eax,OP_BYTES
    lea rdx,ops
    add rax,rdx
    mov [rax+kind_],ecx
    mov byte ptr [rax+wait_],1
    mov dword ptr [rax+scale_],3f800000h
    mov dword ptr [rax+work_],3f800000h
    mov dword ptr [rax+all_],3f800000h
    inc op_count
end_fn emit_op

store_ptr macro field_,source_,delta:=<0>
    mov rax,source_
    if delta ne 0
        add rax,delta
    endif
    mov qword ptr [rdi+field_],rax
endm
emit macro tag,src_,dst_
    mov ecx,tag
    call emit_op
    mov rdi,rax
    store_ptr inp_,src_
    store_ptr out_,dst_
    ifnb <dst_>
        ifdif <dst_>,<0>
            cmp split_ptr,rax
            jne @F
            mov split_ptr,0
            @@:
        endif
    endif
endm

mark_row macro source_
    mov eax,mark_count
    shl eax,4
    lea rcx,marks
    mov edx,op_count
    mov [rcx+rax],rdx
    mov rdx,source_
    mov [rcx+rax+8],rdx
    inc mark_count
endm

begin_group macro
    mov eax,op_count
    mov group_at,eax
endm

begin_fn end_group
    mov eax,group_at
    mov ecx,op_count
    sub ecx,eax
    imul eax,OP_BYTES
    lea rsi,ops
    add rsi,rax
    mov rdi,rsi
    mov ebx,ecx
    xorps xmm0,xmm0
part_sum:
    movss dword ptr [rdi+before_],xmm0
    addss xmm0,dword ptr [rdi+work_]
    mov byte ptr [rdi+wait_],0
    add rdi,OP_BYTES
    dec ecx
    jnz part_sum
    mov byte ptr [rdi-OP_BYTES+wait_],1
part_total:
    movss dword ptr [rsi+all_],xmm0
    add rsi,OP_BYTES
    dec ebx
    jnz part_total
end_fn end_group

; Upload only once per tensor. A matrix never changes layout across loops.
begin_fn ensure_dev
    mov rbx,rcx
    mov rax,[rbx+T_DEV]
    test rax,rax
    jnz dev_ready
    mov rcx,[rbx+T_DATA]
    mov edx,[rbx+T_BYTES]
    call upload
    mov [rbx+T_DEV],rax
dev_ready:
end_fn ensure_dev

; rcx = name, edx = input stride, r8d = output stride, r9d = by column.
; rdi holds the descriptor address.
begin_fn bind_matrix
    mov [rdi+ins_],edx
    mov [rdi+outs_],r8d
    mov [rdi+turned_],r9b
    call matrix_meta
    mov rbx,rax
    mov eax,[rbx+T_FMT]
    mov [rdi+fmt_],eax
    mov edx,[rbx+T_ROWS]
    mov [rdi+rows_],edx
    mov ecx,[rbx+T_COLS]
    test eax,eax
    jnz set_top
    shl ecx,1
    mov r8d,[rbx+T_TOP]
    mov [rdi+scale_],r8d
    jmp width_set
set_top:
    mov r8d,[rbx+T_TOP]
    mov [rdi+top_],r8d
width_set:
    mov [rdi+cols_],ecx
    cmp edx,[rdi+outs_]
    ja shape_bad
    cmp ecx,[rdi+ins_]
    ja shape_bad
    imul ecx,edx
    cvtsi2ss xmm0,ecx
    lea rsi,work_scale
    mulss xmm0,dword ptr [rsi+rax*4]
    movss dword ptr [rdi+work_],xmm0
    movss dword ptr [rdi+all_],xmm0
    cmp edx,VOCAB
    je mat_done
    cmp eax,B16
    je upload_weights
    store_ptr halves_,buf_halves
    cmp byte ptr [rdi+turned_],0
    je upload_weights
    cmp qword ptr [rbx+T_DEV],0
    jne upload_weights
    mov rcx,rbx
    xor edx,edx
    cmp dword ptr [rbx+T_FMT],NF4
    sete dl
    call turn_tensor
    mov rcx,[rbx+T_AUX]
    xor edx,edx
    call turn_tensor
upload_weights:
    mov rcx,rbx
    call ensure_dev
    mov [rdi+w_],rax
    mov rcx,[rbx+T_AUX]
    test rcx,rcx
    jz mat_done
    call ensure_dev
    mov [rdi+s_],rax
    jmp mat_done
shape_bad:
    abort_msg invalid_model
mat_done:
end_fn bind_matrix

split_in macro src_,stride_
local same_
    mov rax,src_
    cmp rax,split_ptr
    je same_
    emit 1,src_,buf_halves
    mov dword ptr [rdi+ins_],stride_
    mov dword ptr [rdi+cols_],stride_
    mov rax,src_
    mov split_ptr,rax
same_:
endm

matrix macro s,src_,stride_,dst_,outstride_,turned:=<0>,delta:=<0>
    emit 2,src_,dst_
    if delta ne 0
        add qword ptr [rdi+out_],delta
    endif
    text_arg rcx,s
    mov edx,stride_
    mov r8d,outstride_
    mov r9d,turned
    call bind_matrix
endm

send_vec macro field_,src_,count_
    lea rcx,src_
    mov edx,count_*4
    call upload
    mov [rdi+field_],rax
endm
send_bf macro field_,s,count_
    bf_vector s,local_vec,count_
    send_vec field_,local_vec,count_
endm

residual macro
    store_ptr mul_,res_gate
    store_ptr add_,buf_io
endm
