// Small helpers for the existing git/curl subprocesses used by the CLI and reporter.
#pragma once
#include <cstdio>
#include <string>
#include <string_view>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace nc {
#ifdef _WIN32
inline constexpr auto discard_stderr = " 2>NUL";
inline constexpr auto discard_output = "NUL";
inline bool interactive_input() { return _isatty(_fileno(stdin)) != 0; }
#else
inline constexpr auto discard_stderr = " 2>/dev/null";
inline constexpr auto discard_output = "/dev/null";
inline bool interactive_input() { return isatty(STDIN_FILENO) != 0; }
#endif

inline std::string shell_quote(std::string_view value) {
#ifdef _WIN32
    // cmd.exe expands variables even inside quotes. Never pass ambiguous arguments through.
    if (value.find_first_of("\"%!\r\n") != std::string_view::npos) return "\"\"";
    std::string arg(value);
    size_t last = arg.find_last_not_of('\\');
    arg.append(last == std::string::npos ? arg.size() : arg.size() - last - 1, '\\');
    return "\"" + arg + "\"";
#else
    std::string arg = "'";
    for (char c : value) {
        if (c == '\'') arg += "'\\''";
        else arg += c;
    }
    return arg + "'";
#endif
}

inline std::string run_capture(const std::string& cmd, int* exit_code = nullptr) {
    if (exit_code) *exit_code = -1;
#ifdef _WIN32
    FILE* file = _popen(cmd.c_str(), "rb");
#else
    FILE* file = popen(cmd.c_str(), "r");
#endif
    if (!file) return {};
    std::string result;
    char buf[4096];
    while (size_t n = fread(buf, 1, sizeof(buf), file)) {
        if (result.size() < 262144) result.append(buf, n);
    }
#ifdef _WIN32
    int code = _pclose(file);
#else
    int status = pclose(file);
    int code = status >= 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    if (exit_code) *exit_code = code;
    return result;
}
} // namespace nc
