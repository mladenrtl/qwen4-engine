#pragma once

#include "q4e_gguf.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct q4e_tokenizer q4e_tokenizer;

// BPE tokenizer of the model, built from the vocabulary and the merges in the GGUF
q4e_tokenizer * q4e_tokenizer_create(const q4e_gguf * g, char * err, size_t err_size);
void            q4e_tokenizer_free(q4e_tokenizer * t);

// writes at most max tokens to out and returns the full count, or -1 on error
// parse_special: control tokens such as <|im_start|> in the text become their token, else they are plain text
int q4e_tokenize(const q4e_tokenizer * t, const char * text, size_t len, bool parse_special, int32_t * out, int max);

// like q4e_tokenize with parse_special, but control tokens are not recognized inside the n_plain byte ranges
// plain[2 * i] .. plain[2 * i + 1] (sorted, not overlapping): text from a user or a tool that sits between template text
int q4e_tokenize_ranges(const q4e_tokenizer * t, const char * text, size_t len, const size_t * plain, int n_plain, int32_t * out, int max);

// the bytes of a token; writes at most cap bytes and returns the full length
int  q4e_token_bytes(const q4e_tokenizer * t, int32_t id, char * buf, int cap);
bool q4e_token_is_special(const q4e_tokenizer * t, int32_t id);
// token id of an exact vocabulary entry, such as "<|im_end|>", or -1
int32_t q4e_token_find(const q4e_tokenizer * t, const char * text);
int     q4e_tokenizer_n_vocab(const q4e_tokenizer * t);
