# How Dory learns to draft tokens

The **drafter** is a small neural network that tries to predict what Dory will say next. Dory 2.0 4B stays frozen. It supplies the training examples and makes every final token decision. The optimization goal is to **emit more verified tokens per second**. A modest predictor can help if it lets the GPU reuse the same model weights across several positions in one pass.

[ASM D029](../windows/asm/derived/experiments/D029-norm-parameters.md) uses the Windows `seven_all` drafter. [CUDA #061](../windows/experiments/061-last-round.md) uses `more_text`, which has the same shape and starts from the average of six later drafters ([#060](../windows/experiments/060-more-text.md)). The [trainer status](../windows/drafter/coupled/status.json) records `third_epoch` as the training winner after 25 decisions. Section 5 explains why the engine kept `seven_all` then. See the [team guide](ENGINES.md) and [local trainer commands](../windows/drafter/coupled/README.md#local-commands) before continuing.

## One pass, worked through

Suppose the last confirmed token is **The**. Imagine that each item in the example is a single token. The drafter proposes **red**, **fox**, **sleeps**. Dory processes four inputs together with causal attention and ordered recurrent updates.

| Input to Dory | Dory's greedy prediction | Draft token to check | What happens |
| --- | --- | --- | --- |
| The | red | red | Emit red |
| red | fox | fox | Emit fox |
| fox | jumps | sleeps | Emit jumps and stop checking |
| sleeps | … | — | Ignore this row because its input was wrong |

Three tokens came out of one expensive pass. The next pass starts with **jumps**. If the first guess had failed, Dory would still have emitted its own first prediction. If all three had matched, the last row would have supplied a fourth output. With seven matches, one pass can emit eight tokens, subject to stop tokens and the remaining generation budget.

The [decode loop](../windows/src/dory.cpp) advances only over the matching prefix. It backs up the logical position for unused rows, so a rejected suffix stays outside the valid attention history. The recurrent state is saved after the known input. The [GPU kernels](../windows/src/kernels.cu) replay the accepted updates on the next pass using saved intermediates. The correction becomes the next known input. This is why a wrong guess can cost time without becoming part of the answer. This account applies to greedy decoding.

## 1. Generate training data with the frozen engine

| Stage | What the pipeline does |
| --- | --- |
| Build prompts | Combine [project prompts](../windows/src/guesser/make_prompts.py), [generated tasks](../windows/drafter/data/more_prompts.py), model-invented questions and [public questions](../windows/drafter/data/make_real.py) from OpenAssistant 2, Dolly, GSM8K and MBPP. Use the question and any required context. Dory generates the answers. |
| Filter and split | Deduplicate the public questions, limit their encoded length, check for shared 12-token sequences with the benchmark and set aside 440 exam questions before preparing `real0` and `real1`. |
| Run the teacher | The [collector](../windows/drafter/data/collect.sh) uses a [batched variant](../windows/drafter/data/collect.patch) of Windows #014 that keeps separate states for up to 64 texts at a time. The real-question collection command uses two model loops, a 1,024-token context setting and a requested answer limit of 170 tokens for two prompts out of three and 600 for the third. The collector also stops at its own per-text capacity or an end token. |
| Cache examples | Store sequence length, prompt length and token IDs in `.tokens`. Save three 3,072-component hidden states per position. The newer collector packs two values per byte in `.states4` using per-channel scales. The trainer also reads older byte-valued states. |

A cached position tells us what Dory knew, which token it emitted and what came next. Once collected, those examples can train many candidates without running the 4B model for every gradient step.

The [training code](../windows/drafter/src/train.cu) splits long texts into windows of up to 512 positions with 128 positions of overlap for history. Prompt and overlap positions provide context. Eligible answer targets contribute to the loss. The first three collections supply separate selection and reporting texts. The public exam contributes to evaluation only.

The coupled study used **458 selection windows** from three groups (114 project, 124 invented and 220 exam) and **456 reserved reporting windows**. Each group has equal weight in the estimate. The engine's own speed and holdout prompts are separate. The [overlap check](../windows/drafter/clean.py) cannot rule out paraphrases. Six `real0` questions shared passages with exam questions, as recorded in the [training study](../windows/drafter/README.md).

## 2. Build a much smaller predictor

The [preparation step](../windows/drafter/prepare.py) counts tokens in training answers and uses principal components of Dory's embedding and output matrices to initialize narrower versions. The [deployed network](../windows/drafter/coupled/check.py) predicts **18,072** token IDs. Dory can still choose from all **131,072**. If the right ID falls outside the shortlist, verification supplies it.

| Component | Role in the deployed network |
| --- | --- |
| State projection | Combine the state after the recurrent loops, the state after layer index 44 and the final normalized state. Project 9,216 features down to 512. |
| Known token | Add a 512-dimensional embedding of the token Dory just chose. This gives the drafter information that was unavailable before Dory made that choice. |
| Two attention layers | Each has eight 64-dimensional heads. Each layer queries its own cached keys and values over up to 508 positions. Both layers build their memory from the same input, so the second query can depend on what the first layer found. |
| Feed-forward block | Each layer expands 512 features to 2,048, squares the positive activations and projects back to 512. Residual connections carry information across the block. |
| Prediction and recurrence | Score the shortlist. Transform the normalized hidden output and add the embedding of the predicted token to start the next guess. The same weights are reused across guess positions. |

In compact form, the first input is `Vh + E[w]`, where `h` is the concatenated teacher state and `w` the confirmed token. Later inputs are `A norm(z) + E[guess]`, where `z` is the previous drafter output. This lets later guesses depend on earlier ones without a full Dory pass. See the [dimensions](../windows/src/shared.h), [host scheduling](../windows/src/dory.cpp) and [training equations](../windows/drafter/src/train.cu).

## 3. Train three steps ahead, then extend to seven

The [all_data configuration](../windows/drafter/champion.json) combines `old`, `big0`, `big1`, `real0` and `real1`. The [recorded run](../windows/experiments/022-all-data.md) trained for 15,000 optimizer steps on 20,326 texts. The [seven-proposal continuation](../windows/drafter/seven.py) expanded the prediction horizon and fine-tuned for another 4,000 steps at a peak learning rate of 0.0005. That continuation produced `seven_all`.

- **Teacher forcing** supplies the actual preceding Dory token while learning each later prediction. This lets the network learn the continuation even when its earlier prediction would have been wrong.
- **Distillation** mixes the hard target token with a soft distribution reconstructed from the saved final state and Dory's output head over the shortlist. The default mix is 50/50. The default loss weights decrease by a factor of 0.8 per additional position. Early mistakes matter most because they invalidate the remaining suffix.
- **Optimization** uses the project's CUDA forward and backward kernels, Adam with decoupled weight decay, gradient clipping, a 200-step warm-up and cosine decay. The [pipeline](../windows/drafter/pipeline.py) evaluates checkpoints every 500 steps. The seven-step selection metric averages tokens per pass under three- and seven-guess limits across the evaluation groups.
- **Deployment** packs matrices into 8-bit weights with scales and stores token IDs and confidence tables in [guesser.bin](../windows/src/guesser.bin). The [historical exporter](../windows/drafter/export.py) hardcodes three positions. The [seven-position checks](../windows/drafter/coupled/check.py) validate the deployed header and calibration against local control files. The public checkout lacks a complete seven-position export recipe and the intermediate training cache. The [provenance record](PROVENANCE.md) identifies the shipped binary.

## 4. Decide how many guesses to verify

The [controller](../windows/src/dory.cpp) starts with three sequential guesses if there is room to speculate. It maps each softmax confidence into one of 12 bins for that position. Each bin estimates how often the guess was correct **given that the preceding guesses matched**. The [calibration code](../windows/drafter/coupled/score.py) smooths the observed counts and keeps the estimated probabilities nondecreasing.

Suppose those probabilities are 0.90, 0.85 and 0.80. The chance of accepting all three is estimated at `0.90 × 0.85 × 0.80 = 0.612`. This clears the **0.55** threshold, so the controller can compute four more guesses if there is room. It can still choose a shorter block.

The expected number of accepted guesses in the first three is `0.90 + 0.765 + 0.612 = 2.277`. We count the probability of reaching each position because a later guess has value only if all earlier ones matched. Adding the guaranteed output gives **3.277 expected tokens for that pass** in this illustrative example.

The controller subtracts a measured cost expressed in token equivalents for each prefix length. It also looks for an earlier occurrence of the latest three tokens, falling back to two. The continuation after that match competes with the neural guesses. If no proposal has positive estimated value, the engine can take a plain step.

Why stop at three so often? In the [#055 timing profile](../windows/drafter/coupled/p055.json), drafting three cost 0.166 ms and extending by four cost another 0.170 ms. Verification took **9.15 ms** for the known token plus three guesses, then **12.13 ms** for the known token plus four. Crossing that boundary costs nearly 3 ms even when the extra guess is wrong.

## 5. Decide whether a better drafter makes inference faster

The [coupled evaluator](../windows/drafter/coupled/score.py) feeds the drafter its own guesses during evaluation. It checks that the accepted prefix matches the teacher-forced calculation, then simulates actual pass boundaries. It charges for drafting, optional extension, verification, token selection and replay of previously accepted tokens. It charges for extension even if a short prefix or a copied continuation eventually wins.

The [trainer runner](../windows/drafter/coupled/runner.py) compares one change at a time. It measures variation across training seeds and resampled texts. A candidate must gain at least 0.5% and clear the noise threshold. Close comparisons can trigger another paired seed. A trainer win earns a test in the full engine.

The [25-decision study](../windows/drafter/coupled/review-025.md) shows why these tests matter. On the reserved reporting windows, `third_epoch` increased the estimate from **2.533 to 2.570 verified tokens per pass**, or **254.11 to 257.07 estimated tok/s**. It then lost all five official speed comparisons in [Windows #053](../windows/experiments/053-third-epoch.md). The other trainer winner, [longer7](../windows/experiments/044-longer-seven.md), also failed the engine gate. **The deployed weights remain `seven_all`.**

Those estimates use the CUDA #055 cost profile and a different prompt mix from the four speed prompts. Before using the trainer to rank candidates for CUDA #057 or an assembly build, measure that build's own verification widths, drafting costs and replay times. A faster wide verifier can make longer proposals worthwhile even with exactly the same trained weights.
