// A program that this one starts, and whose output it reads.
#pragma once
#include <string>
#include <sys/types.h>
#include <vector>

namespace zd {
class Child {
public:
    // words: the program and its arguments, without a shell. input: a file that it reads as its standard input, or -1.
    // Throws if there is no such program.
    explicit Child(const std::vector<std::string>& words, int input = -1);
    ~Child(); // ends it, and what it has started

    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;

    // Some of its standard output. 0: this was all. -1: nothing within these seconds.
    ssize_t read(char* to, size_t most, double seconds);
    void stop();
    // Until it has ended. Its result, or minus the signal that ended it. After these seconds it is ended by force.
    int wait(double seconds = 1e9);

    std::string words; // the end of what it wrote to standard error

private:
    bool listen(); // to its standard error. False: there is nothing now

    pid_t id = -1;
    int out = -1, error = -1, result = 0;
};

// Starts a program and does not care about it any more. Ignored if there is no such program.
void launch(const std::vector<std::string>& words);
// The folder of the running program, without a slash at the end.
std::string own_folder();
} // namespace zd
