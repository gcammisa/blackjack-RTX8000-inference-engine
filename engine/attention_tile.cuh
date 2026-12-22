#pragma once
#include "pair.cuh"

namespace sm75 {
// What one tile of cells contributes to a row's attention: its largest score, the sum of the weights relative
// to it, and the weighted values. merge_attention_rows combines the tiles.
struct AttentionPartial {
    float value[head_dim];
    float maximum, denominator;
};
}
