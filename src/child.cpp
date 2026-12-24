#include "child.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

extern char** environ;

namespace zd {
namespace {
// Its files, in the order of the numbers 0, 1, 2. -1: nothing.
pid_t start(const std::vector<std::string>& words, const int (&files)[3]) {
    std::vector<char*> v;
    for (auto& w : words) v.push_back(const_cast<char*>(w.c_str()));
    v.push_back(nullptr);
    posix_spawn_file_actions_t todo;
    posix_spawnattr_t how;
    posix_spawn_file_actions_init(&todo);
    posix_spawnattr_init(&how);
    for (int i = 0; i < 3; i++)
        if (files[i] < 0)
            posix_spawn_file_actions_addopen(&todo, i, "/dev/null", i ? O_WRONLY : O_RDONLY, 0);
        else
            posix_spawn_file_actions_adddup2(&todo, files[i], i);
    // It starts with the usual signals, and with none of the other open files.
    sigset_t all, none;
    sigfillset(&all);
    sigdelset(&all, SIGKILL);
    sigdelset(&all, SIGSTOP);
    sigemptyset(&none);
    posix_spawnattr_setsigdefault(&how, &all);
    posix_spawnattr_setsigmask(&how, &none);
    posix_spawnattr_setpgroup(&how, 0); // a group of its own, to end it with all that it has started
    short flags = POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETPGROUP;
#if defined(__APPLE__)
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    posix_spawnattr_setflags(&how, flags);
    pid_t id = -1;
    const int e = posix_spawnp(&id, v[0], &todo, &how, v.data(), environ);
    posix_spawn_file_actions_destroy(&todo);
    posix_spawnattr_destroy(&how);
    return e ? -1 : id;
}

void close_later(int f) { fcntl(f, F_SETFD, FD_CLOEXEC); }

// Its result, or minus the signal that ended it. how: 0, or WNOHANG, then NOT_YET is possible.
constexpr int NOT_YET = -1000;
int ended(pid_t id, int how) {
    int s = 0;
    for (;;) {
        const pid_t w = waitpid(id, &s, how);
        if (w == id) return WIFEXITED(s) ? WEXITSTATUS(s) : -WTERMSIG(s);
        if (w == 0) return NOT_YET;
        if (errno != EINTR) return -1;
    }
}
} // namespace

Child::Child(const std::vector<std::string>& v, int input) {
    int a[2], b[2];
    if (pipe(a)) throw std::runtime_error("no pipe");
    if (pipe(b)) {
        close(a[0]);
        close(a[1]);
        throw std::runtime_error("no pipe");
    }
    for (int f : {a[0], a[1], b[0], b[1]}) close_later(f);
    out = a[0];
    error = b[0];
    id = start(v, {input, a[1], b[1]});
    close(a[1]);
    close(b[1]);
    if (id < 0) {
        close(out);
        close(error);
        throw std::runtime_error("the program " + v[0] + " is not installed");
    }
    fcntl(error, F_SETFL, O_NONBLOCK);
}

Child::~Child() {
    stop();
    close(out);
    wait(3);
    close(error);
}

ssize_t Child::read(char* to, size_t most, double seconds) {
    pollfd p[2] = {{out, POLLIN, 0}, {error, POLLIN, 0}};
    const int n = poll(p, 2, int(seconds * 1000));
    if (n > 0 && p[1].revents && !listen() && !p[0].revents)
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); // closed, and always ready from now on
    if (n <= 0 || !p[0].revents) return -1;
    for (;;) {
        const ssize_t k = ::read(out, to, most);
        if (k >= 0 || errno != EINTR) return std::max<ssize_t>(k, 0);
    }
}

bool Child::listen() {
    char s[1024];
    bool any = false;
    for (ssize_t k; (k = ::read(error, s, sizeof s)) > 0; any = true) words.append(s, size_t(k));
    if (words.size() > 4096) words.erase(0, words.size() - 4096);
    return any;
}

void Child::stop() {
    if (id > 0) kill(-id, SIGTERM);
}

int Child::wait(double seconds) {
    using Clock = std::chrono::steady_clock;
    // It can only end if somebody takes what it writes.
    for (const auto start = Clock::now(); id > 0; listen()) {
        const bool late = std::chrono::duration<double>(Clock::now() - start).count() > seconds;
        if (late) kill(-id, SIGKILL);
        result = ended(id, late ? 0 : WNOHANG);
        if (result != NOT_YET)
            id = -1;
        else if (!listen())
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return result;
}

void launch(const std::vector<std::string>& words) {
    if (const pid_t id = start(words, {-1, -1, -1}); id > 0) std::thread([id] { ended(id, 0); }).detach();
}

std::string own_folder() {
    char s[PATH_MAX] = "", real[PATH_MAX];
#if defined(__APPLE__)
    uint32_t n = sizeof s;
    if (_NSGetExecutablePath(s, &n)) return ".";
#else
    const ssize_t n = readlink("/proc/self/exe", s, sizeof s - 1);
    if (n <= 0) return ".";
#endif
    const std::string path = realpath(s, real) ? real : s;
    const size_t slash = path.rfind('/');
    return slash == path.npos ? "." : path.substr(0, slash);
}
} // namespace zd
