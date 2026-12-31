// The Windows-only helpers of the window: cameras, file dialog, paths, local time.
#pragma once

#include <string>
#include <vector>

namespace clipev {

/// Names of the connected cameras, in the order of OpenCV's camera indices (Media Foundation).
std::vector<std::string> list_cameras();
/// Standard "open file" dialog, one or more files; empty when cancelled. `owner` is an HWND.
/// Opens in the folder the program was started from, later in the folder used last.
std::vector<std::string> pick_video_files(void* owner);
/// Folder of the running program, without a trailing separator.
std::string program_dir();
void make_dir(const std::string& path);
/// Unix time -> "2026-12-29 19:31:02" (local time).
std::string local_time(double unix_seconds);
void show_error(const std::string& text);
/// Command line as UTF-8.
std::vector<std::string> arguments();

}  // namespace clipev
