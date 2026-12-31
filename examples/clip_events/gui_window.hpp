// Window, Direct3D 11 device and Dear ImGui frame loop, plus one texture per video.
#pragma once

#include "pipeline/frame.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace clipev {

class GuiWindow {
public:
    GuiWindow(const char* title, int width, int height);  ///< throws std::runtime_error
    ~GuiWindow();
    GuiWindow(const GuiWindow&) = delete;
    GuiWindow& operator=(const GuiWindow&) = delete;

    /// Handle messages and begin a frame. false = the window was closed.
    bool begin();
    /// Draw and wait for the screen.
    void end();
    static constexpr int kVideos = 6;
    /// Upload a frame of video `slot` (only when it is another one); the result is an ImTextureID.
    uint64_t texture(int slot, const std::shared_ptr<const dxpipe::Frame>& frame);
    void forget(int slot);  ///< the video is gone: free its texture and frame
    /// Save the next drawn frame as a PNG.
    void screenshot(const std::string& path);
    void* handle() const;
    float scale() const;  ///< 1.0 at 96 dpi

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace clipev
