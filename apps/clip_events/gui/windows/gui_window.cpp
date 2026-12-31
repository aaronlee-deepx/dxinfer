#include "gui/gui_window.hpp"

#include <windows.h>
// after windows.h
#include <d3d11.h>

#include <imgui.h>
#include <imgui_impl_dx11.h>
#include <imgui_impl_win32.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace clipev {

namespace {

template <class T>
void release(T*& p)
{
    if (p) p->Release();
    p = nullptr;
}

void check(HRESULT hr, const char* what)
{
    if (FAILED(hr)) {
        char b[32];
        std::snprintf(b, sizeof(b), " (0x%08lX)", static_cast<unsigned long>(hr));
        throw std::runtime_error(std::string(what) + " failed" + b);
    }
}

}  // namespace

struct GuiWindow::Impl {
    HWND hwnd = nullptr;
    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    IDXGISwapChain* chain = nullptr;
    ID3D11RenderTargetView* target = nullptr;
    struct Video {
        ID3D11Texture2D* tex = nullptr;
        ID3D11ShaderResourceView* view = nullptr;
        int w = 0, h = 0;
        cv::Mat rgba;
        std::shared_ptr<const dxpipe::Frame> shown;
        void clear()
        {
            release(view);
            release(tex);
            shown.reset();
        }
    } videos[kVideos];
    UINT resize_w = 0, resize_h = 0;
    float scale = 1;
    bool closed = false, imgui = false;
    std::string shot;

    ~Impl()
    {
        if (imgui) {
            ImGui_ImplDX11_Shutdown();
            ImGui_ImplWin32_Shutdown();
            ImGui::DestroyContext();
        }
        for (Video& v : videos) v.clear();
        release(target);
        release(chain);
        release(ctx);
        release(dev);
        if (hwnd) DestroyWindow(hwnd);
    }

    void make_target()
    {
        ID3D11Texture2D* back = nullptr;
        check(chain->GetBuffer(0, IID_PPV_ARGS(&back)), "IDXGISwapChain::GetBuffer");
        const HRESULT hr = dev->CreateRenderTargetView(back, nullptr, &target);
        back->Release();
        check(hr, "CreateRenderTargetView");
    }

    void save_shot()
    {
        ID3D11Texture2D *back = nullptr, *copy = nullptr;
        check(chain->GetBuffer(0, IID_PPV_ARGS(&back)), "IDXGISwapChain::GetBuffer");
        D3D11_TEXTURE2D_DESC d;
        back->GetDesc(&d);
        d.Usage = D3D11_USAGE_STAGING;
        d.BindFlags = 0;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        d.MiscFlags = 0;
        D3D11_MAPPED_SUBRESOURCE map;
        if (SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &copy))) {
            ctx->CopyResource(copy, back);
            if (SUCCEEDED(ctx->Map(copy, 0, D3D11_MAP_READ, 0, &map))) {
                const cv::Mat rgba(static_cast<int>(d.Height), static_cast<int>(d.Width), CV_8UC4, map.pData, map.RowPitch);
                cv::Mat bgr;
                cv::cvtColor(rgba, bgr, cv::COLOR_RGBA2BGR);
                cv::imwrite(shot, bgr);
                ctx->Unmap(copy, 0);
            }
        }
        release(copy);
        release(back);
        shot.clear();
    }

    static LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM w, LPARAM l)
    {
        if (ImGui::GetCurrentContext() && ImGui_ImplWin32_WndProcHandler(h, msg, w, l)) return 1;
        auto* self = reinterpret_cast<Impl*>(GetWindowLongPtrW(h, GWLP_USERDATA));
        switch (msg) {
        case WM_SIZE:
            if (self && w != SIZE_MINIMIZED) {
                self->resize_w = LOWORD(l);
                self->resize_h = HIWORD(l);
            }
            return 0;
        case WM_GETMINMAXINFO:
            reinterpret_cast<MINMAXINFO*>(l)->ptMinTrackSize = POINT{900, 600};
            return 0;
        case WM_SYSCOMMAND:
            if ((w & 0xfff0) == SC_KEYMENU) return 0;  // Alt must not open the window menu
            break;
        case WM_CLOSE:
            if (self) self->closed = true;  // the application stops the camera first, then destroys the window
            return 0;
        }
        return DefWindowProcW(h, msg, w, l);
    }
};

GuiWindow::GuiWindow(const char* title, int width, int height) : impl_(new Impl)
{
    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc);
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = Impl::proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wc.lpszClassName = L"clip_events";
    RegisterClassExW(&wc);
    Impl& d = *impl_;
    d.scale = static_cast<float>(GetDpiForSystem()) / 96.f;
    RECT work = {};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    const int w = std::min(static_cast<int>(static_cast<float>(width) * d.scale), static_cast<int>(work.right - work.left));
    const int h = std::min(static_cast<int>(static_cast<float>(height) * d.scale), static_cast<int>(work.bottom - work.top));
    const std::wstring wide(title, title + std::strlen(title));  // ASCII
    d.hwnd = CreateWindowW(wc.lpszClassName, wide.c_str(), WS_OVERLAPPEDWINDOW, work.left + (work.right - work.left - w) / 2,
                           work.top + (work.bottom - work.top - h) / 2, w, h, nullptr, nullptr, wc.hInstance, nullptr);
    if (!d.hwnd) throw std::runtime_error("cannot create a window");
    SetWindowLongPtrW(d.hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(impl_.get()));

    DXGI_SWAP_CHAIN_DESC sd = {};
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = d.hwnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
    HRESULT hr = E_FAIL;
    for (D3D_DRIVER_TYPE type : {D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP}) {  // WARP: no GPU (remote desktop)
        hr = D3D11CreateDeviceAndSwapChain(nullptr, type, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &sd, &d.chain, &d.dev,
                                           nullptr, &d.ctx);
        if (SUCCEEDED(hr)) break;
    }
    check(hr, "D3D11CreateDeviceAndSwapChain");
    d.make_target();

    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // the layout is fixed
    const float px = 17.f * d.scale;
    const auto readable = [](const char* p) { return std::ifstream(p).good(); };
    if (readable("C:/Windows/Fonts/segoeui.ttf")) {
        io.Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf", px);
        if (readable("C:/Windows/Fonts/malgun.ttf")) {  // Korean file and camera names
            ImFontConfig c;
            c.MergeMode = true;
            c.OversampleH = 1;
            io.Fonts->AddFontFromFileTTF("C:/Windows/Fonts/malgun.ttf", px, &c, io.Fonts->GetGlyphRangesKorean());
        }
    }
    ImGui_ImplWin32_Init(d.hwnd);
    ImGui_ImplDX11_Init(d.dev, d.ctx);
    d.imgui = true;
    ShowWindow(d.hwnd, SW_SHOWDEFAULT);
    UpdateWindow(d.hwnd);
}

GuiWindow::~GuiWindow() = default;

bool GuiWindow::begin()
{
    Impl& d = *impl_;
    MSG msg;
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (d.closed) return false;
    if (d.resize_w && d.resize_h) {
        release(d.target);
        check(d.chain->ResizeBuffers(0, d.resize_w, d.resize_h, DXGI_FORMAT_UNKNOWN, 0), "ResizeBuffers");
        d.resize_w = d.resize_h = 0;
        d.make_target();
    }
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    return true;
}

void GuiWindow::end()
{
    Impl& d = *impl_;
    ImGui::Render();
    const float clear[4] = {0.06f, 0.07f, 0.08f, 1.f};
    d.ctx->OMSetRenderTargets(1, &d.target, nullptr);
    d.ctx->ClearRenderTargetView(d.target, clear);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    if (!d.shot.empty()) d.save_shot();
    const HRESULT hr = d.chain->Present(1, 0);
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) check(hr, "display device");
    // Present() does not wait while nothing is visible
    if (IsIconic(d.hwnd) || hr == DXGI_STATUS_OCCLUDED) Sleep(30);
}

uint64_t GuiWindow::texture(int slot, const std::shared_ptr<const dxpipe::Frame>& frame)
{
    Impl& d = *impl_;
    Impl::Video& v = d.videos[slot];
    if (!frame) return 0;
    if (frame != v.shown) {
        if (!v.tex || v.w != frame->width() || v.h != frame->height()) {
            v.clear();
            D3D11_TEXTURE2D_DESC t = {};
            t.Width = static_cast<UINT>(frame->width());
            t.Height = static_cast<UINT>(frame->height());
            t.MipLevels = t.ArraySize = 1;
            t.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            t.SampleDesc.Count = 1;
            t.Usage = D3D11_USAGE_DYNAMIC;
            t.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            t.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            check(d.dev->CreateTexture2D(&t, nullptr, &v.tex), "CreateTexture2D");
            check(d.dev->CreateShaderResourceView(v.tex, nullptr, &v.view), "CreateShaderResourceView");
            v.w = frame->width();
            v.h = frame->height();
        }
        // Convert in normal memory, then copy row by row: mapped texture memory is uncached, and cvtColor writing
        // straight into it took 48 ms per picture instead of about 1.
        v.rgba.create(frame->height(), frame->width(), CV_8UC4);
        const cv::Mat bgr(frame->height(), frame->width(), CV_8UC3, const_cast<uint8_t*>(frame->data()), frame->stride());
        cv::cvtColor(bgr, v.rgba, cv::COLOR_BGR2RGBA);
        D3D11_MAPPED_SUBRESOURCE map;
        check(d.ctx->Map(v.tex, 0, D3D11_MAP_WRITE_DISCARD, 0, &map), "Map");
        for (int y = 0; y < v.rgba.rows; ++y)
            std::memcpy(static_cast<uint8_t*>(map.pData) + static_cast<size_t>(y) * map.RowPitch, v.rgba.ptr(y), v.rgba.cols * 4u);
        d.ctx->Unmap(v.tex, 0);
        v.shown = frame;
    }
    return reinterpret_cast<uint64_t>(v.view);
}

void GuiWindow::forget(int slot) { impl_->videos[slot].clear(); }

void GuiWindow::screenshot(const std::string& path) { impl_->shot = path; }
void* GuiWindow::handle() const { return impl_->hwnd; }
float GuiWindow::scale() const { return impl_->scale; }

}  // namespace clipev
