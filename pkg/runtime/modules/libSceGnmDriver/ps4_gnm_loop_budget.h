// SPDX-License-Identifier: GPL-2.0-or-later
// PS4Recomp - iteration budget for the loops of translated guest shaders.
//
// A guest loop that never ends on the host (wrong data or a translation error) hangs the GPU,
// and with it the whole Mac. Every invocation of a translated shader therefore gets a budget of
// loop iterations; a loop that finds it used up is left, and the shader is named in the log.
#pragma once

#include <stdint.h>
#include <stdio.h>

#include <algorithm>
#include <string>
#include <vector>

namespace ps4gnm {

// The budget of vertex stages, of helper functions and of work whose size is unknown (indirect
// dispatches). PS4_GNM_LOOP_BUDGET=<n> gives every shader n instead (0: no budget).
constexpr uint32_t kShaderLoopBudget = 1u << 16;

// Fragment and compute entry points read their budget from [[buffer(kLoopBudgetSlot)]], set per
// draw or dispatch so that all its invocations together get about kLoopBudgetPerWork iterations: a
// full-screen pass whose loop count is garbage then ends in milliseconds (1080p x 65536 iterations
// hung the GPU for 9 s), while a small pass keeps the long loops it legitimately runs (a 128x128
// lookup table integrated over 4096 samples, a few threads counting visible samples). No
// invocation gets more than kShaderLoopBudget: a loop runs its iterations one after another, so
// 2^22 of them in each of a few threads read garbage counts at once kept the GPU busy until macOS
// declared it hung and refused all further work.
constexpr uint32_t kLoopBudgetSlot = 26;
constexpr uint64_t kLoopBudgetPerWork = 1ull << 31;
constexpr uint32_t kLoopBudgetMin = 1024;
constexpr uint32_t kLoopBudgetMax = kShaderLoopBudget;

inline uint32_t LoopBudgetFor(uint64_t invocations) {
    if (!invocations) return kShaderLoopBudget;
    return (uint32_t)std::clamp<uint64_t>(kLoopBudgetPerWork / invocations, kLoopBudgetMin, kLoopBudgetMax);
}

// msl (as SPIRV-Cross writes it: braces on their own lines) with the budget added to every loop.
// log: also report an exhausted budget with os_log (compile with enableLogging). Loops with a
// threadgroup barrier count on their own: all threads run them in step, so they leave together,
// and a loop the threads run differently must not change when that happens.
// The budget is spent on the back edge (before the loop's `continue`s and at the end of its body), so
// that the compiler still sees which loops run once (EXEC waterfalls on a uniform value) and drops
// their back edge with the check: at the head, the check made Hogwarts Legacy's tile lighting three
// times as slow. A `break` inside a switch would not leave the loop: such a loop is checked at its
// head.
// per_draw: the entry point takes its budget from [[buffer(kLoopBudgetSlot)]] instead of `budget`.
inline std::string AddLoopBudget(const std::string& msl, uint32_t budget, bool log, uint64_t id, bool per_draw) {
    if (!budget) return msl;
    std::vector<std::string> lines;
    for (size_t at = 0; at < msl.size();) {
        size_t end = msl.find('\n', at);
        if (end == std::string::npos) end = msl.size();
        lines.push_back(msl.substr(at, end - at));
        at = end + 1;
    }
    auto code = [&](size_t i) {
        const size_t p = lines[i].find_first_not_of(' ');
        return p == std::string::npos ? std::string() : lines[i].substr(p);
    };
    std::vector<std::string> add(lines.size()); // appended after line i
    std::vector<std::string> before(lines.size());
    unsigned loops = 0; // numbered in source order, to name the one that ran out
    size_t function_open = 0; // the "{" in column 0 of the current top-level block
    bool declared[2] = {};
    bool in_entry = false;
    size_t entry_signature = 0; // its line, once the entry point reads the budget buffer
    const auto is_entry = [](const std::string& l) {
        return l.rfind("kernel ", 0) == 0 || l.rfind("fragment ", 0) == 0 || l.rfind("vertex ", 0) == 0;
    };
    for (size_t i = 0; i + 1 < lines.size(); ++i) {
        if (lines[i] == "{") {
            function_open = i;
            declared[0] = declared[1] = false;
            in_entry = per_draw && i > 0 && is_entry(lines[i - 1]);
            continue;
        }
        const std::string head = code(i);
        if (head != "do" && head.rfind("for (", 0) != 0 && head.rfind("while (", 0) != 0) continue;
        if (code(i + 1) != "{") continue; // the "while (...);" closing a do loop
        const std::string close = lines[i + 1].substr(0, lines[i + 1].find('{')) + "}";
        // a do loop closes with "} while (...);"
        const auto closes = [&](size_t k) { return lines[k].compare(0, close.size(), close) == 0; };
        bool sync = false, has_switch = false;
        size_t end = i + 2;
        for (; end < lines.size() && !closes(end); ++end) {
            if (lines[end].find("threadgroup_barrier(") != std::string::npos) sync = true;
            if (code(end).rfind("switch (", 0) == 0) has_switch = true;
        }
        const std::string var = sync ? "ps4SyncBudget" : "ps4LoopBudget";
        if (!declared[sync]) {
            const std::string init = in_entry ? "ps4LoopBudgetIn" : std::to_string(budget) + "u";
            add[function_open] += "    uint " + var + " = " + init + ";\n";
            declared[sync] = true;
            if (in_entry) entry_signature = function_open - 1;
        }
        const unsigned loop = loops++;
        std::string check = "if (" + var + " <= 1u) { ";
        if (log) {
            char msg[112];
            snprintf(msg, sizeof(msg), "shader loop budget exhausted (msl %016llx loop %u)",
                     (unsigned long long)id, loop);
            check += "if (" + var + " == 1u) { os_log_default.log(\"" + msg + "\"); } ";
        }
        check += var + " = 0u; break; } " + var + "--;\n";
        if (has_switch || end == lines.size()) {
            add[i + 1] += check;
            continue;
        }
        before[end] = check + before[end];
        // a nested loop, later in the source, replaces the check of the continues in it
        for (size_t k = i + 2; k < end; ++k) {
            if (code(k) == "continue;") before[k] = check;
        }
    }
    if (!loops) return msl;
    if (entry_signature) {
        std::string& sig = lines[entry_signature];
        const size_t open = sig.find('(');
        size_t close = std::string::npos;
        for (size_t k = open, depth = 0; open != std::string::npos && k < sig.size(); ++k) {
            if (sig[k] == '(') ++depth;
            if (sig[k] == ')' && --depth == 0) {
                close = k;
                break;
            }
        }
        if (close == std::string::npos) return AddLoopBudget(msl, budget, log, id, false);
        const std::string param =
            "constant uint& ps4LoopBudgetIn [[buffer(" + std::to_string(kLoopBudgetSlot) + ")]]";
        sig.insert(close, close == open + 1 ? param : ", " + param);
    }
    std::string out;
    out.reserve(msl.size() + 512);
    for (size_t i = 0; i < lines.size(); ++i) {
        out += before[i];
        out += lines[i];
        out += '\n';
        out += add[i];
        if (log && lines[i] == "#include <metal_stdlib>") out += "#include <metal_logging>\n";
    }
    return out;
}

} // namespace ps4gnm
