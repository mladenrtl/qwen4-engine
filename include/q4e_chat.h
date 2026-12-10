#pragma once

#include "q4e_json.h"
#include "q4e_tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// the chat format of the model: role blocks, reasoning, tool declarations, tool calls and tool results

typedef struct {
    int32_t * ids;
    int       n;
    int       cap;
} q4e_tokens;

void q4e_tokens_free(q4e_tokens * t);
// appends the tokens of a text; with special false, control tokens in the text stay plain text
bool q4e_tokens_add(q4e_tokens * t, const q4e_tokenizer * tok, const char * text, bool special);

typedef struct {
    char * name;
    char * args; // the arguments as a JSON object
} q4e_tool_call;

void q4e_tool_call_free(q4e_tool_call * call);

// the first block of every conversation: the reasoning effort ("off", "low", "high", "xhigh"), and the tools
// tools is a JSON array of tool objects in the OpenAI form, or of bare function objects, or NULL
bool q4e_chat_begin(q4e_tokens * t, const q4e_tokenizer * tok, const char * effort, const q4e_json * tools);
// a system, user or tool message; its content cannot contain control tokens
bool q4e_chat_message(q4e_tokens * t, const q4e_tokenizer * tok, const char * role, const char * content);
// an earlier answer of the model, with its reasoning (or NULL) and its tool calls
bool q4e_chat_assistant(q4e_tokens * t, const q4e_tokenizer * tok, const char * reasoning, const char * content, const q4e_tool_call * calls, int n_calls);
// the start of a new answer; with thinking the reasoning block is left open for the model
bool q4e_chat_generation(q4e_tokens * t, const q4e_tokenizer * tok, bool thinking);
// the end marker after an answer that the model generated itself
bool q4e_chat_end(q4e_tokens * t, const q4e_tokenizer * tok);

// finds the tool calls in a generated answer; returns their number (at most max) and, in content_len, the length of the
// text before the first call; tools gives the types of the parameters, so that "42" stays a string where the tool wants one
int q4e_chat_parse_calls(const char * text, const q4e_json * tools, q4e_tool_call * out, int max, size_t * content_len);

// the messages from index first on, without the first block and without the start of a new answer: what follows an answer
// that is already in the context. The tool results at the start are ordered by the calls of message first - 1
bool q4e_chat_render_tail(q4e_tokens * t, const q4e_tokenizer * tok, const q4e_json * messages, int first, char * err, size_t err_size);

// a whole conversation from a message list in the OpenAI form (roles system, developer, user, assistant, tool), ending with
// the start of a new answer; effort "off" answers without reasoning. Returns false with a message in err on a bad list
bool q4e_chat_render(q4e_tokens * t, const q4e_tokenizer * tok, const q4e_json * messages, const q4e_json * tools, const char * effort, char * err,
                     size_t err_size);
