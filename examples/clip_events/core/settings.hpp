// What the application remembers between runs (JSON), and the CSV event log.
#pragma once

#include <string>
#include <vector>

namespace clipev {

struct SavedEvent {
    std::string prompt;
    std::string opposite;
};

struct Settings {
    float threshold = 0.05f;
    std::vector<std::string> streams{"0"};  ///< camera index, file or URL; at most 6
    std::vector<SavedEvent> events;
};

/// Missing file: defaults. A damaged file throws std::runtime_error (it is not overwritten silently).
Settings load_settings(const std::string& path);
/// Written to a temporary file first, so a crash cannot leave half a file.
void save_settings(const std::string& path, const Settings& s);

/// One CSV line; the texts are quoted and safe to open in a spreadsheet.
std::string csv_line(const std::string& start, const std::string& end, double seconds, float peak,
                     const std::string& prompt, const std::string& source);
const char* csv_header();

}  // namespace clipev
