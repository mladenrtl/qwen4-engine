#pragma once

#include <stdbool.h>
#include <stddef.h>

// a growing string
typedef struct {
    char * s;
    size_t n;
    size_t cap;
} q4e_buf;

void q4e_buf_add(q4e_buf * b, const char * s, size_t n);
void q4e_buf_str(q4e_buf * b, const char * s);
void q4e_buf_free(q4e_buf * b);
// s as a JSON string, quoted and escaped; other bytes are written as they are, so UTF-8 stays readable
void q4e_buf_json_str(q4e_buf * b, const char * s, size_t n);

typedef enum { Q4E_J_NULL, Q4E_J_BOOL, Q4E_J_NUM, Q4E_J_STR, Q4E_J_ARR, Q4E_J_OBJ } q4e_json_type;

typedef struct q4e_json {
    q4e_json_type     type;
    bool              b;
    double            num;
    char *            str;   // string value, decoded; for a number its text
    size_t            len;
    int               n;     // items of an array or an object
    struct q4e_json * items;
    char **           keys;  // of an object
} q4e_json;

// returns NULL and a message in err on bad input; the whole text must be one value
q4e_json * q4e_json_parse(const char * text, size_t len, char * err, size_t err_size);
void       q4e_json_free(q4e_json * j);

// member of an object, or NULL
const q4e_json * q4e_json_get(const q4e_json * obj, const char * key);
// string member of an object, or NULL
const char * q4e_json_get_str(const q4e_json * obj, const char * key);

// spaced writes ", " and ": " like Python's json.dumps, which is the form the model saw in training
void q4e_json_write(q4e_buf * b, const q4e_json * j, bool spaced);
