; Operations are numbered in the shared ABI order. A 256-token prompt and
; a one-row request share the same list, with path-specific operations skipped.
.code
begin_fn record_layer
    bf_vector ".norm.weight",v_scale,DIM
    emit 3,buf_io,buf_h
    mov res_gate,0
    cmp layer_no,14
    jae with_adapter
    send_vec mul_,v_scale,DIM
    jmp mixer
with_adapter:
    project ".loop_conditioning.gamma_head",condition_c,v_temp,DIM
    project ".loop_conditioning.beta_head",condition_c,v_shift,DIM
    project ".loop_conditioning.gate_head",condition_c,v_gate,DIM
    project ".loop_conditioning.adapter_gate",condition_c,v_ad,256
    lea rsi,v_scale
    lea rbx,v_gate
    lea rdx,v_temp
    xor ecx,ecx
fold_scale:
    movss xmm0,dword ptr [rdx+rcx*4]
    addss xmm0,one
    mulss xmm0,dword ptr [rsi+rcx*4]
    movss dword ptr [rsi+rcx*4],xmm0
    movss xmm0,dword ptr [rbx+rcx*4]
    addss xmm0,one
    movss dword ptr [rbx+rcx*4],xmm0
    inc ecx
    cmp ecx,DIM
    jb fold_scale
    send_vec mul_,v_scale,DIM
    send_vec add_,v_shift,DIM
    lea rcx,v_gate
    mov edx,DIM*4
    call upload
    mov res_gate,rax
    split_in buf_h,DIM
    matrix ".loop_conditioning.down_proj",buf_h,DIM,buf_scratch,256
    send_vec mul_,v_ad,256
    split_in buf_scratch,256
    matrix ".loop_conditioning.up_proj",buf_scratch,256,buf_h,DIM
    store_ptr add_,buf_h
mixer:
    split_in buf_h,DIM
    mov eax,layer_no
    lea rcx,layer_types
    mov al,[rcx+rax]
    cmp al,"A"
    je full_attention
    cmp al,"G"
    je recurrent
    matrix ".mixer.up_proj",buf_h,DIM,buf_scratch,FFN
    mov byte ptr [rdi+relu_],1
    store_ptr live_,buf_live
    split_in buf_scratch,FFN
    matrix ".mixer.down_proj",buf_scratch,FFN,buf_io,DIM,1
    residual
    store_ptr live_,buf_live
    store_ptr state_,buf_aux
    emit 16,buf_aux,buf_io
    mov dword ptr [rdi+outs_],DIM
    residual
    jmp layer_done

full_attention:
    begin_group
    matrix ".mixer.k_proj",buf_h,DIM,buf_scratch,1024
    matrix ".mixer.v_proj",buf_h,DIM,buf_scratch,1024,0,CHUNK*1024*4
    matrix ".mixer.q_proj",buf_h,DIM,buf_o,DIM
    call end_group
    mov ebx,kv_size
    lea esi,[rbx+CHUNK*1024*2]
    add kv_size,CHUNK*1024*4
    begin_group
    emit 9,buf_scratch,0
    mov [rdi+keys_],rbx
    emit 9,buf_scratch,0
    add qword ptr [rdi+inp_],CHUNK*1024*4
    mov [rdi+keys_],rsi
    call end_group
    emit 10,buf_o,buf_scratch
    add qword ptr [rdi+out_],CHUNK*2048*4
    mov [rdi+keys_],rbx
    mov [rdi+values_],rsi
    mov rax,[rdi+out_]
    mov r12,rax
    split_in r12,DIM
    matrix ".mixer.o_proj",r12,DIM,buf_io,DIM
    residual
    jmp layer_done

recurrent:
    begin_group
    matrix ".mixer.a_proj",buf_h,DIM,buf_ga,96
    matrix ".mixer.b_proj",buf_h,DIM,buf_gb,288
    matrix ".mixer.k_proj",buf_h,DIM,buf_scratch,CONV,0,9216*4
    matrix ".mixer.q_proj",buf_h,DIM,buf_scratch,CONV,0,10752*4
    matrix ".mixer.v_proj",buf_h,DIM,buf_scratch,CONV
    matrix ".mixer.z_proj",buf_h,DIM,buf_z,DIM
    call end_group
    emit 6,0,buf_scratch
    send_bf w_,".mixer.conv1d.weight",CONV*4
    mov ecx,16*CONV*4
    call zeroable
    mov [rdi+state_],rax
    emit 12,buf_scratch,buf_aux
    store_ptr in2_,buf_ga
    store_ptr in3_,buf_gb
    bf_vector ".mixer.A_log",v_rate,96
    lea rbx,v_rate
    mov esi,96
rate_loop:
    movss xmm0,dword ptr [rbx]
    call exp_f
    movss dword ptr [rbx],xmm0
    add rbx,4
    dec esi
    jnz rate_loop
    send_vec mul_,v_rate,96
    send_bf add_,".mixer.dt_bias",96
    mov rbx,[rdi+mul_]
    mov rsi,[rdi+add_]
    emit 7,buf_scratch,buf_o
    store_ptr halves_,buf_aux
    store_ptr in2_,buf_ga
    store_ptr in3_,buf_gb
    mov [rdi+mul_],rbx
    mov [rdi+add_],rsi
    mov ecx,96*32*64*4
    call zeroable
    mov [rdi+state_],rax
    alloc r12,8*(CONV+96+288)*4
    mov [rdi+kept_],r12
    begin_group
    emit 11,buf_scratch,r12
    store_ptr in2_,buf_ga
    store_ptr in3_,buf_gb
    emit 8,buf_z,buf_o
    send_bf mul_,".mixer.norm.weight",DIM
    call end_group
    split_in buf_o,DIM
    matrix ".mixer.out_proj",buf_o,DIM,buf_io,DIM
    residual
layer_done:
    mark_row buf_io
end_fn record_layer

show_depth macro depth_,weights_
    emit 17,buf_state,0
    store_ptr w_,g_gpu
    store_ptr mul_,weights_
    mov dword ptr [rdi+rows_],depth_
    if depth_ eq 1
        mov dword ptr [rdi+cols_],1
    endif
    if depth_ ne 0
        emit 3,buf_state,buf_rows
        add qword ptr [rdi+out_],depth_*8*DIM*4
        store_ptr mul_,weights_
        mov byte ptr [rdi+scoring_],1
    endif
endm
guess_step macro step_
    emit 15,0,0
    store_ptr w_,g_gpu
    mov dword ptr [rdi+rows_],step_
endm
begin_fn record_model
    call read_types
    emit 0,embedded,buf_in
    mark_row buf_in
    mov rax,buf_in
    mov buf_io,rax
    mov layer_no,0
input_layers:
    call record_layer
    inc layer_no
    cmp layer_no,14
    jb input_layers
    bf_vector "model.state_update.base_alpha_raw",v_alpha,DIM
    bf_vector "model.loop_seam.entry_norm.weight",v_entry,DIM
    lea rsi,v_alpha
    lea rdi,v_ones
    mov ebx,DIM
alpha_loop:
    movss xmm0,dword ptr [rsi]
    call exp_f
    call log_one_plus
    movss dword ptr [rsi],xmm0
    mov eax,3f800000h
    stosd
    add rsi,4
    dec ebx
    jnz alpha_loop
    mov loop_id,0
shared_loop:
    mov ecx,loop_id
    call condition
    project "model.loop_seam.exit_gate",condition_c,v_gate,DIM
    project "model.loop_seam.entry_gamma",condition_c,v_temp,DIM
    lea rsi,v_gate
    lea rdi,v_alpha
    lea rbx,v_temp
    lea rdx,v_entry
    xor ecx,ecx
    xorps xmm2,xmm2
    cmp loop_id,0
    jne update_constants
    movss xmm2,one
update_constants:
    movss xmm0,dword ptr [rsi+rcx*4]
    addss xmm0,xmm2
    mulss xmm0,dword ptr [rdi+rcx*4]
    movss dword ptr [rsi+rcx*4],xmm0
    movss xmm0,dword ptr [rbx+rcx*4]
    addss xmm0,one
    mulss xmm0,dword ptr [rdx+rcx*4]
    movss dword ptr [rbx+rcx*4],xmm0
    inc ecx
    cmp ecx,DIM
    jb update_constants
    lea rcx,v_gate
    mov edx,DIM*4
    call upload
    mov r14,rax
    cmp loop_id,0
    jne after_first
    emit 4,buf_in,buf_u
    store_ptr in2_,buf_in
    emit 4,buf_u,buf_x
    emit 4,buf_in,buf_state
    jmp shared_layers
after_first:
    emit 4,buf_state,buf_u
    store_ptr in2_,buf_in
    emit 3,buf_u,buf_x
    send_vec mul_,v_temp,DIM
    project "model.loop_seam.entry_beta",condition_c,v_shift,DIM
    send_vec add_,v_shift,DIM
    store_ptr in2_,buf_in
    project "model.loop_seam.input_mix",condition_c,v_temp,DIM
    send_vec mix_,v_temp,DIM
shared_layers:
    mov layer_no,14
    mov rax,buf_x
    mov buf_io,rax
shared_next:
    call record_layer
    inc layer_no
    cmp layer_no,38
    jb shared_next
    split_in buf_u,DIM
    matrix "model.state_update.proj",buf_u,DIM,buf_scratch,DIM
    emit 5,buf_x,buf_state
    store_ptr in2_,buf_scratch
    mov [rdi+mul_],r14
    send_bf add_,"model.state_update.proj.bias",DIM
    mark_row buf_state
    inc loop_id
    mov eax,loop_id
    cmp eax,n_loops
    jb shared_loop

    lea rcx,v_ones
    mov edx,DIM*4
    call upload
    mov r14,rax
    show_depth 1,r14
    mov rax,buf_state
    mov buf_io,rax
output_layers:
    call record_layer
    cmp layer_no,44
    jne next_out
    show_depth 2,r14
next_out:
    inc layer_no
    cmp layer_no,52
    jb output_layers
    bf_vector "model.norm_f.weight",v_temp,DIM
    lea rcx,v_temp
    mov edx,DIM*4
    call upload
    mov r14,rax
    show_depth 0,r14
    emit 18,0,0
    store_ptr w_,g_gpu
    mov eax,op_count
    mov body_end,eax
    emit 3,buf_state,buf_rows
    store_ptr mul_,r14
    store_ptr state_,buf_spread
    begin_group
    guess_step 0
    emit 13,buf_rows,logits
    store_ptr in2_,buf_spread
    store_ptr state_,qword ptr [g_views+G_BEST]
    store_ptr w_,rough_gpu
    call end_group
    begin_group
    emit 14,logits,rivals
    store_ptr in2_,buf_rows
    store_ptr kept_,seen
    store_ptr state_,qword ptr [g_views+G_BEST]
    guess_step 1
    call end_group
    mov eax,op_count
    mov ready_end,eax
    mov ebx,2
more_guesses:
    guess_step ebx
    cmp ebx,33
    jne later_guess
    mov eax,op_count
    mov early_end,eax
later_guess:
    inc ebx
    cmp ebx,77
    jbe more_guesses
    mov eax,op_count
    mov draft_end,eax
    emit 3,buf_state,buf_rows
    store_ptr mul_,r14
    matrix "lm_head",buf_rows,DIM,logits,VOCAB
    lea rsi,ops
    mov eax,body_end
    imul eax,OP_BYTES
    add rsi,rax
score_only:
    mov byte ptr [rsi+scoring_],1
    add rsi,OP_BYTES
    cmp rsi,rdi
    jbe score_only
    lea rcx,ops
    imul edx,op_count,OP_BYTES
    call upload
    mov ops_dev,rax
end_fn record_model
