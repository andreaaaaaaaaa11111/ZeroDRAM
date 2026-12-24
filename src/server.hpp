// The HTTP server: the chat page, the OpenAI interface, and the settings of the engine.
#pragma once
#include "host.hpp"
#include "library.hpp"

namespace zd {
struct Site {
    std::string host = "127.0.0.1", key;
    std::string page;   // address that is opened in the browser, if any
    int port = 8080, connections = 64;
    Options defaults;
};

// Returns after stop. Throws if the address is not free. host: may be empty until a model is chosen in the page.
// settings: for the models that are opened later.
// library: its folder has the weight files that the page can open.
void serve(std::unique_ptr<Host> host, const Settings& settings, const Site&, Library& library, const std::atomic<bool>& stop);
} // namespace zd
