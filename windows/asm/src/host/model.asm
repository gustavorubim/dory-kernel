; Tensor index for the two shipped compact safetensors headers.
; Each record contains a name, format, dimensions and a checked mapped span.
; GPU pointers are filled lazily, once even for shared layers.
T_FMT equ 80
T_ROWS equ 84
T_COLS equ 88
T_BYTES equ 92
T_DATA equ 96
T_DEV equ 104
T_AUX equ 112
T_TOP equ 120
T_SIZE equ 128
NF4 equ 0
MF8 equ 1
B16 equ 2
F32_KIND equ 3
.data?
tensors db (T_SIZE*1500) dup(?)
tensor_count dd ?
exact_w dq ?
exact_s dq ?
embedding dq ?
name_buf db 128 dup(?)
layer_no dd ?
.data
shard1 db "/model-00001-of-00002.safetensors",0
shard2 db "/model-00002-of-00002.safetensors",0
meta_str db "__metadata__",0
type_begin db '":{"dtype":"',0
shape_begin db '","shape":[',0
offset_begin db '],"data_offsets":[',0
bf_type db 'BF16',0
mx_type db 'F8_E4M3',0
nf_type db 'U8',0
fp_type db 'F32',0
layer_begin db "model.layers.",0
invalid_model db "Invalid Dory tensor metadata, format or extent",0
.code

; Consume a fixed header token while staying inside the copied header.
expect_header macro s
local loop_h, found_h
    lea rdx,s
loop_h:
    mov al,[rdx]
    test al,al
    jz found_h
    cmp al,[rsi]
    jne malformed
    inc rsi
    inc rdx
    jmp loop_h
found_h:
endm

.data?
header_buf db (262144+32) dup(?)
.code
begin_fn index_shard
    call map_model
    cmp rdx,8
    jb malformed
    mov rcx,[rax]
    cmp rcx,262144
    ja malformed
    lea r12,[rax+rcx+8]
    lea r13,[rax+rdx]
    cmp r12,r13
    ja malformed
    lea rsi,[rax+8]
    lea rdi,header_buf
    rep movsb
    xor eax,eax
    mov ecx,32
    rep stosb
    lea rsi,header_buf
    cmp byte ptr [rsi],123
    jne malformed
    inc rsi
read_name:
    cmp byte ptr [rsi],34
    jne malformed
    inc rsi
    mov eax,tensor_count
    cmp eax,1500
    jae malformed
    imul eax,T_SIZE
    lea rbx,tensors
    add rbx,rax
    xor edx,edx
name_byte:
    mov al,[rsi]
    cmp al,34
    je name_done
    cmp al,32
    jb malformed
    cmp edx,79
    jae malformed
    mov [rbx+rdx],al
    inc edx
    inc rsi
    jmp name_byte
name_done:
    mov byte ptr [rbx+rdx],0
    mov rcx,rbx
    lea rdx,meta_str
    call equal_z
    jne tensor_fields
skip_meta:
    lodsb
    test al,al
    jz malformed
    cmp al,125
    jne skip_meta
    jmp tensor_end
tensor_fields:
    expect_header type_begin
    mov r14d,NF4
    cmp byte ptr [rsi],"U"
    jne maybe_f8
    expect_header nf_type
    jmp shape_field
maybe_f8:
    inc r14d
    cmp byte ptr [rsi+1],"8"
    jne maybe_bf
    expect_header mx_type
    jmp shape_field
maybe_bf:
    inc r14d
    cmp byte ptr [rsi],"B"
    jne is_f32
    expect_header bf_type
    jmp shape_field
is_f32:
    inc r14d
    expect_header fp_type
shape_field:
    mov [rbx+T_FMT],r14d
    expect_header shape_begin
    mov dword ptr [rbx+T_ROWS],1
    mov dword ptr [rbx+T_COLS],1
    mov edi,1
    xor r15d,r15d
    cmp byte ptr [rsi],93
    je end_shape
next_dim:
    mov rcx,rsi
    call parse_uint
    mov rsi,rdx
    test eax,eax
    jz malformed
    cmp eax,131072
    ja malformed
    cmp r15d,3
    jae malformed
    test r15d,r15d
    jnz set_cols
    mov [rbx+T_ROWS],eax
    jmp dim_ok
set_cols:
    mov [rbx+T_COLS],eax
dim_ok:
    imul edi,eax
    jo malformed
    inc r15d
    cmp byte ptr [rsi],44
    jne end_shape
    inc rsi
    jmp next_dim
end_shape:
    cmp r14d,B16
    jb offset_field
    shl edi,1
    jo malformed
    cmp r14d,F32_KIND
    jne offset_field
    shl edi,1
    jo malformed
offset_field:
    expect_header offset_begin
    mov rcx,rsi
    call parse_uint
    mov r15,rax
    cmp byte ptr [rdx],44
    jne malformed
    lea rcx,[rdx+1]
    call parse_uint
    mov rsi,rdx
    lea rcx,[r15+rdi]
    cmp rax,rcx
    jne malformed
    add rax,r12
    cmp rax,r13
    ja malformed
    add r15,r12
    mov [rbx+T_DATA],r15
    mov [rbx+T_BYTES],edi
    cmp word ptr [rsi],7d5dh
    jne malformed
    add rsi,2
    inc tensor_count
tensor_end:
    lodsb
    cmp al,44
    je read_name
    cmp al,125
    je shard_done
malformed:
    abort_msg invalid_model
shard_done:
end_fn index_shard

; A leading dot makes a name relative to the current layer.
begin_fn lookup
    mov rsi,rcx
    lea rcx,name_buf
    cmp byte ptr [rsi],46
    jne absolute_key
    lea rdx,layer_begin
    call append
    mov rcx,rax
    mov edx,layer_no
    call decimal_u
    mov rcx,rax
absolute_key:
    mov rdx,rsi
    call append
    lea rbx,tensors
    mov edi,tensor_count
find_key:
    lea rcx,name_buf
    mov rdx,rbx
    call equal_z
    je got_key
    add rbx,T_SIZE
    dec edi
    jnz find_key
    abort_msg name_buf
got_key:
    mov rax,rbx
end_fn lookup

tensor macro s
local keytext
    .data
    keytext db s,0
    .code
    lea rcx,keytext
    call lookup
endm

begin_fn read_model
    lea rcx,shard1
    call index_shard
    lea rcx,shard2
    call index_shard
    cmp tensor_count,1382
    jne bad_model
    tensor "lm_head.weight"
    cmp dword ptr [rax+T_FMT],MF8
    jne bad_model
    cmp dword ptr [rax+T_BYTES],131072*3072
    jne bad_model
    mov rdx,[rax+T_DATA]
    mov exact_w,rdx
    tensor "lm_head.weight_scale"
    cmp dword ptr [rax+T_BYTES],131072*96
    jne bad_model
    mov rdx,[rax+T_DATA]
    mov exact_s,rdx
    tensor "model.embed_tokens.weight"
    cmp dword ptr [rax+T_BYTES],131072*3072*2
    jne bad_model
    mov rdx,[rax+T_DATA]
    mov embedding,rdx
    jmp model_ok
bad_model:
    abort_msg invalid_model
model_ok:
end_fn read_model
