#pragma once

// qwen4-engine: runs Qwen4-35B-A3B from its GGUF files under a fixed memory limit
//
//   q4e_params  mp = q4e_params_default();                 // 10 GiB limit
//   q4e_model * m  = q4e_model_open(path, NULL, &mp, err, sizeof(err));
//   q4e_tokenizer * tok = q4e_tokenizer_create(m->gguf, err, sizeof(err));
//   q4e_ctx_params cp = q4e_ctx_params_default();
//   q4e_ctx * c = q4e_ctx_create(m, &cp, err, sizeof(err));
//   n = q4e_tokenize(tok, text, len, true, ids, max);
//   for each id: q4e_eval(c, id);
//   next = q4e_sample(q4e_logits(c), q4e_n_vocab(c), &sp, history, n_history, &rng);
//
// see tools/q4e-chat.c for the chat template and a full loop

#include "q4e_ctx.h"
#include "q4e_model.h"
#include "q4e_sample.h"
#include "q4e_tokenizer.h"
