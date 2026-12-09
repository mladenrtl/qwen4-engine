#pragma once

#include <stdint.h>

enum {
    Q4E_UC_LETTER     = 1, // \p{L}
    Q4E_UC_MARK       = 2, // \p{M}
    Q4E_UC_NUMBER     = 4, // \p{N}
    Q4E_UC_WHITESPACE = 8, // \s
};

typedef struct {
    uint32_t start;
    uint8_t  flags;
} q4e_unicode_range;

extern const int               q4e_unicode_n_ranges;
extern const q4e_unicode_range q4e_unicode_ranges[];
