// renders a chat with the model's template through llama.cpp, without loading a model, to check the chat format of the engine
// usage: render TEMPLATE.jinja MESSAGES.json [TOOLS.json] [--think]
#include "chat.h"

#include "json.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static std::string read_file(const char * path) {
    std::ifstream     f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s TEMPLATE.jinja MESSAGES.json [TOOLS.json] [--think]\n", argv[0]);
        return 1;
    }
    bool         think = false;
    const char * tools = nullptr;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--think") == 0) {
            think = true;
        } else {
            tools = argv[i];
        }
    }
    auto tmpls = common_chat_templates_init(nullptr, read_file(argv[1]));
    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(read_file(argv[2])));
    if (tools) {
        inputs.tools = common_chat_tools_parse_oaicompat(common_json::parse(read_file(tools)));
    }
    inputs.add_generation_prompt = true;
    inputs.enable_thinking       = think;
    auto params = common_chat_templates_apply(tmpls.get(), inputs);
    const std::string text = params.prompt.str();
    fwrite(text.data(), 1, text.size(), stdout);
    return 0;
}
