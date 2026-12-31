// updater.cpp — GitHub Release checker, `nimblechonk update`, and consented startup auto-updater.
#include "update/updater.h"

#include "subprocess.h"
#include "platform/fs.h"
#include <climits>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include "common/version.h"
#include "load/json.h"

namespace nc {

namespace {

std::tuple<int, int, int> parse_semver_tuple(const std::string& raw) {
    size_t i = 0;
    while (i < raw.size() && (raw[i] == 'v' || raw[i] == 'V' || raw[i] == ' ')) i++;
    int parts[3] = {0, 0, 0};
    int idx = 0;
    while (i < raw.size() && idx < 3) {
        if (raw[i] >= '0' && raw[i] <= '9') {
            int val = 0;
            while (i < raw.size() && raw[i] >= '0' && raw[i] <= '9') {
                if (val > (INT_MAX - (raw[i] - '0')) / 10) return {};
                val = val * 10 + (raw[i] - '0');
                i++;
            }
            parts[idx++] = val;
            if (i < raw.size() && raw[i] == '.') i++;
            else break;
        } else {
            break;
        }
    }
    return {parts[0], parts[1], parts[2]};
}

bool valid_github_repo_slug(const std::string& repo) {
    size_t slash = repo.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= repo.size()) return false;
    if (repo.find('/', slash + 1) != std::string::npos) return false;
    if (repo.find("..") != std::string::npos) return false;
    for (char c : repo) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '/';
        if (!ok) return false;
    }
    return true;
}

bool is_offline_mode(const NimbleConfig& cfg) {
    if (cfg.telemetry.offline) return true;
    if (const char* env_off = std::getenv("NIMBLECHONK_OFFLINE")) {
        std::string v(env_off);
        if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
    }
    return false;
}

bool apply_git_update_and_rebuild(const std::string& root_dir, std::string& err) {
#ifdef _WIN32
    err = "Close NimbleChonk before updating and rebuilding on Windows.";
    return false;
#else
    if (!plat::path_exists(root_dir + "/.git")) {
        err = "installation directory '" + root_dir + "' is not a git checkout";
        return false;
    }
    const std::string qroot = shell_quote(root_dir);
    std::string dirty = run_capture("git -C " + qroot + " status --porcelain 2>/dev/null");
    if (!dirty.empty()) {
        err = "working tree in '" + root_dir + "' has local modifications; commit or stash them before updating";
        return false;
    }
    fprintf(stderr, "[update] Fetching latest changes from origin...\n");
    if (system(("git -C " + qroot + " fetch --tags origin && git -C " + qroot + " pull --ff-only").c_str()) != 0) {
        err = "git pull --ff-only failed";
        return false;
    }
    fprintf(stderr, "[update] Rebuilding NimbleChonk (Ninja -j6)...\n");
    if (system(("cmake --build " + shell_quote(root_dir + "/build") + " -j6").c_str()) != 0) {
        err = "cmake --build failed";
        return false;
    }
    return true;
#endif
}

} // namespace

int compare_semver(const std::string& a, const std::string& b) {
    auto ta = parse_semver_tuple(a);
    auto tb = parse_semver_tuple(b);
    if (ta < tb) return -1;
    if (ta > tb) return 1;
    return 0;
}

UpdateCheckResult check_latest_release(const std::string& repo, int timeout_s) {
    UpdateCheckResult r;
    r.current_version = build_version();
    if (!valid_github_repo_slug(repo)) {
        r.error = "invalid GitHub repository slug";
        return r;
    }
    int safe_timeout = timeout_s > 0 ? (timeout_s > 60 ? 60 : timeout_s) : 3;
    int rc = -1;
    std::string body = run_capture(
        "curl -fsSL --max-time " + std::to_string(safe_timeout) +
        " -H \"Accept: application/vnd.github+json\" -H \"User-Agent: nimblechonk\" " +
        shell_quote("https://api.github.com/repos/" + repo + "/releases/latest") + discard_stderr, &rc);
    if (rc != 0 || body.empty()) {
        r.error = "could not reach GitHub releases API";
        return r;
    }
    try {
        SoftErrors se;
        Json j = Json::parse(body.data(), body.size());
        if (!j.is_object()) {
            r.error = "invalid JSON from GitHub API";
            return r;
        }
        r.latest_version = j.string_or("tag_name", "");
        r.release_url = j.string_or("html_url", "");
        if (r.latest_version.empty()) {
            r.error = "missing tag_name in release response";
            return r;
        }
        r.ok = true;
        r.update_available = (compare_semver(r.current_version, r.latest_version) < 0);
    } catch (...) {
        r.error = "failed to parse release response";
    }
    return r;
}

int cmd_update(const NimbleConfig& cfg, const std::string& root_dir, bool check_only, bool assume_yes) {
    if (is_offline_mode(cfg)) {
        fprintf(stderr, "error: cannot check for updates in --offline mode\n");
        return 1;
    }
    UpdateCheckResult r = check_latest_release(cfg.updates.repo, 6);
    if (!r.ok) {
        fprintf(stderr, "error: update check failed (%s)\n", r.error.c_str());
        return 1;
    }
    if (!r.update_available) {
        printf("NimbleChonk v%s is up to date (latest: %s).\n",
               r.current_version.c_str(), r.latest_version.c_str());
        return 0;
    }
    printf("Update available: v%s -> %s", r.current_version.c_str(), r.latest_version.c_str());
    if (!r.release_url.empty()) printf(" (%s)", r.release_url.c_str());
    printf("\n");
    if (check_only) return 10;

    if (!assume_yes) {
        if (!interactive_input()) {
            fprintf(stderr, "Non-interactive shell: pass --yes to apply update.\n");
            return 1;
        }
        printf("Pull and rebuild NimbleChonk now? [Y/n]: ");
        fflush(stdout);
        std::string ans;
        if (!std::getline(std::cin, ans)) return 1;
        if (!ans.empty() && (ans[0] == 'n' || ans[0] == 'N')) {
            printf("Update cancelled.\n");
            return 0;
        }
    }

    std::string err;
    if (!apply_git_update_and_rebuild(root_dir, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    printf("NimbleChonk updated successfully to %s.\n", r.latest_version.c_str());
    return 0;
}

void maybe_handle_startup_update(const NimbleConfig& cfg, const std::string& root_dir, int argc, char** argv) {
    if (is_offline_mode(cfg)) return;
    if (const char* already = std::getenv("NIMBLECHONK_UPDATED"); already && std::string(already) == "1") return;
    if (!cfg.updates.auto_update && !cfg.updates.check_on_startup) return;

    UpdateCheckResult r = check_latest_release(cfg.updates.repo, 2);
    if (!r.ok || !r.update_available) return;

    if (cfg.updates.auto_update) {
        fprintf(stderr, "[update] Auto-updating NimbleChonk v%s -> %s...\n",
                r.current_version.c_str(), r.latest_version.c_str());
        std::string err;
        if (!apply_git_update_and_rebuild(root_dir, err)) {
            fprintf(stderr, "[update] Auto-update skipped (%s); continuing with v%s.\n",
                    err.c_str(), r.current_version.c_str());
            return;
        }
#ifndef _WIN32
        setenv("NIMBLECHONK_UPDATED", "1", 1);
        std::string new_bin = root_dir + "/build/nimblechonk";
        std::vector<char*> new_argv;
        new_argv.reserve((size_t)argc + 1);
        new_argv.push_back(const_cast<char*>(new_bin.c_str()));
        for (int i = 1; i < argc; ++i) new_argv.push_back(argv[i]);
        new_argv.push_back(nullptr);
        fprintf(stderr, "[update] Restarting into %s...\n", r.latest_version.c_str());
        execv(new_bin.c_str(), new_argv.data());
        // If execv fails, continue running current binary
        fprintf(stderr, "[update] execv failed; continuing with current binary.\n");
#endif
    } else {
        fprintf(stderr, "[update] NimbleChonk %s is available (current v%s). Run `nimblechonk update` to upgrade.\n",
                r.latest_version.c_str(), r.current_version.c_str());
    }
}

} // namespace nc
