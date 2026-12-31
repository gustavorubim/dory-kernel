// What the C++ host and the GPU kernels both need to know.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

enum : int {
    WIDTH = 3072,        // model width
    FFN = 12288,         // width inside the MLP
    VHEADS = 96,         // GDP value heads
    VDIM = 32,           // size of a value head
    KHEADS = 8,          // GDP key heads
    KDIM = 64,           // size of a key head
    STEPS = 3,           // GDP updates per token
    CONV = 11264,        // GDP convolution channels: 3*3072 (v) + 3*512 (k) + 512 (q)
    QHEADS = 24,         // attention query heads
    KVHEADS = 8,         // attention key/value heads
    HDIM = 128,          // attention head size
    VOCAB = 131072,
    CHUNK = 256,         // most tokens in a pass
    SCORED = 8,          // most tokens scored in a pass
    FEW = 8,             // maximum speculative pass, including one known token
    RING = 16,           // eight writes must leave pre-pass history intact on rejection
    PAST = 256,          // tokens in a block of the KV cache
    BLOCKS = 32,         // most blocks
    DEPTHS = 3,          // hidden states that the guesser reads
    GUESSES = 7,         // words that it guesses
    RANK = 512,          // its width
    DEEP = 2,            // it has so many layers
    HEADS = 8,           // each with an attention of so many heads
    RECALL = 508,        // that looks back over so many words
    NOTES = 520,         // and room for the notes on this many
    THOUGHTS = 2048,     // and the size of its hidden layers
    ROWS = 4,            // matrix rows a warp (32 threads that run together) works on
};

enum Kind : int { EMBED, SPLIT, MAT, NORM, ADD, UPDATE, CONVOLVE, GDP, GATE, KV_STORE, ATTENTION, KEEP, RELATE, HEAD, RIVALS, GUESS, GATHER, SHOW, NOTE };
enum Format : int { NVFP4, MXFP8, BF16 };

// With few tokens, matrices that are computed together are divided among the cores as one long list, so that most cores
// only work on one of them. This is how much work a matrix is, how much comes before it, and how much there is in all.
struct Part { float work = 1, before = 0, all = 1; };

// One operation. A pass is a list of these, recorded once at load.
struct Op {
    Kind kind;
    Format format;
    bool wait;              // later operations need this one's result
    bool relu2;
    bool turned;            // the weights are stored by column, see turn()
    bool scoring;           // works on the scored tokens only, not on all of them
    int rows, cols, in_stride, out_stride;
    float scale;            // NVFP4's scale for the whole matrix
    int top;                // FP8's largest block scale
    uint32_t reciprocal;    // UINT32_MAX divided by 32-lane pieces per matrix job
    const void *w, *s;      // weights and their block scales
    const float *in, *in2, *in3;
    const float *mul, *add, *mix;
    void *out, *state;
    unsigned char *live;    // 4 bits for each 4 rows: which outputs are not zero for any token. Not used for many tokens
    void *kept;             // the inputs of the recurrent state in the last pass that checked guesses
    const void *halves;     // the input again, split for the tensor cores. For GDP: what RELATE worked out
    Part part;
    size_t keys, values;    // where this layer's are in a block of the KV cache

    // Splitting and relating are only useful with many tokens, and only passes with a few tokens check guesses.
    __host__ __device__ bool skipped(int tokens) const {
        return ((kind == SPLIT || kind == RELATE) && tokens <= FEW) || (kind == KEEP && (tokens == 1 || tokens > FEW)) || (kind == GATHER && tokens > FEW) || ((kind == SHOW || kind == NOTE) && tokens <= FEW);
    }
};

// What changes from pass to pass.
struct Pass {
    int tokens, pos;
    int score_from, scored; // which tokens to score
    // The recurrent state can't be undone, so a pass that checks guesses only stores it after its first token, which is
    // known to be right. The next pass starts by replaying the guesses that were right too, from their kept inputs.
    int replayed, stored;   // the number of tokens to replay, and after how many tokens to store the state
    int noted;              // the guesser has notes on all words from this position on
    int notes;              // when reading a prompt: how many tokens to take notes on, because the next one is known
    const int *next;        // and those next tokens
    char *past[BLOCKS];     // the KV cache: a block for every PAST tokens, holding [layer][keys, values][head][token][HDIM]
    long long *times;       // when profiling: a core's clock at the start and after each operation
};

struct Best { float score; int token; };

// The output head finds the highest score with a rough copy of its weights, see round_head(). These are the words of one
// core that could reach the bar, with the highest score that each could have.
struct Rivals { int count; float bar; Best word[15]; };

// A small network that guesses the next words from the model's hidden states h. windows/src/guesser trained it.
//   a = V h + E[last word]     b = a + O attention(Q norm(a))     z = b + D relu(C norm(b))^2     odds = softmax(U norm(z))
// With more layers, the next one starts from z instead of a.
// and, to guess one word further:   a = A norm(z) + E[guess].
// The attention looks at notes on earlier words: K norm(a) and X norm(a) of the time when each was the last word. Every
// layer has its own K and X, but they all read the same a, so that a prompt's notes can be made at once.
// Its matrices hold 8-bit numbers with a scale per row. V also has one per column. D is stored by column.
struct Bytes8 { const signed char *q; const float *row, *col; };
struct Odds { float top, sum; int row; };   // the best score, the sum of exp(score - top), and where the best one is
struct Thinker { Bytes8 Q, O, C, D; };      // a layer, for one of the guesses
struct Notes { Bytes8 K, X; float *keys, *values; };     // [position % NOTES][RANK]
struct Guesser {
    int vocab;              // it only knows the words that the model tends to use
    const int *row_of;      // the row of each token in E and U, or -1
    Bytes8 V, E, U, A[GUESSES];     // A[i] leads from guess i to the next one
    Thinker layer[GUESSES][DEEP];   // may be the same for all guesses
    Notes notes[DEEP];
    const float *hidden;    // [depth][token][WIDTH]
    const Best *best;       // [token][core]: the words that the model just chose
    float *a;               // [token][RANK]: V h, or A norm(z)
    float *early;           // [token][RANK]: V h for the tokens of a prompt
    float *q, *o;           // Q for all rows, attention output for the selected row
    float *found;           // [core][2 + RANK / HEADS]: the best score, the sum of exp(score - best), and the sum of the values times that
    float *part;            // [core][RANK]: what each core adds to z
    float *z;               // [RANK]
    Odds *odds, *seen;      // [guess][core], and a copy that the CPU can read
};

// Runs operations first to last-1 on the GPU, which has its own copy of the list.
void launch(const Op *on_gpu, const Op *ops, int first, int last, const Pass &pass, bool finish, bool choose = false);

// Stores a matrix by column: [column][row], and its scales as [block of columns][row]. Rows r and r + 8 of each group of 16
// are neighbours, because the tensor cores take them together.
void turn(Format format, int rows, int cols, const void *w, const void *s, void *w_out, void *s_out);

// The rough copy has 5 bits per weight, the upper 4 in `high` and the lowest in `low`, and a step for every 32 weights.
// `lost` is the length of each row's rounding errors. The error of a score is the product of those errors and x, so it
// can't be larger than lost * |x|. SLACK is far more than the rounding of the sums themselves can add.
struct Rough { uint4 *high; unsigned *low; unsigned char *steps; float *lost, scale; };
constexpr float SLACK = 0.005f;
void round_head(const void *w, const void *s, Rough &rough);        // fills in all of it, except for the addresses
