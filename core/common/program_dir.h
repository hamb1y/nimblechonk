// program_dir.h — executable directory and repository/install root helpers (header-only).
#pragma once

#include <algorithm>
#include <cctype>
#include <string>

#include "platform/fs.h"

namespace nc {

inline std::string program_dir_utf8() {
    return plat::executable_dir();
}

// The folder of the program, or its parent when that folder is named "build" (a build from source).
inline std::string program_root_utf8() {
    std::string d = program_dir_utf8();
    const size_t cut = d.find_last_of("\\/");
    if (cut != std::string::npos) {
        std::string tail = d.substr(cut + 1);
        for (char& c : tail) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (tail == "build") d.resize(cut);
    }
    return d;
}

} // namespace nc
