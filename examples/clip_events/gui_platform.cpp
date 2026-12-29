#include "gui_platform.hpp"

#include <windows.h>
// after windows.h
#include <commdlg.h>
#include <mfapi.h>
#include <mfidl.h>
#include <shellapi.h>

#include <ctime>
#include <cwchar>

namespace clipev {

namespace {

std::string narrow(const wchar_t* w)
{
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return std::string();
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    s.resize(static_cast<size_t>(n) - 1);
    return s;
}

std::wstring widen(const std::string& s)
{
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return std::wstring();
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    w.resize(static_cast<size_t>(n) - 1);
    return w;
}

}  // namespace

std::vector<std::string> list_cameras()
{
    std::vector<std::string> names;
    if (FAILED(MFStartup(MF_VERSION, MFSTARTUP_LITE))) return names;
    IMFAttributes* attr = nullptr;
    if (SUCCEEDED(MFCreateAttributes(&attr, 1))) {
        attr->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
        IMFActivate** dev = nullptr;
        UINT32 n = 0;
        if (SUCCEEDED(MFEnumDeviceSources(attr, &dev, &n))) {
            for (UINT32 i = 0; i < n; ++i) {
                wchar_t* w = nullptr;
                UINT32 len = 0;
                const bool ok = SUCCEEDED(dev[i]->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &w, &len));
                names.push_back(ok ? narrow(w) : "Camera " + std::to_string(i));
                CoTaskMemFree(w);
                dev[i]->Release();
            }
            CoTaskMemFree(dev);
        }
        attr->Release();
    }
    MFShutdown();
    return names;
}

std::vector<std::string> pick_video_files(void* owner)
{
    std::vector<wchar_t> file(32768, L'\0');
    OPENFILENAMEW o = {};
    o.lStructSize = sizeof(o);
    o.hwndOwner = static_cast<HWND>(owner);
    o.lpstrFilter = L"Video files\0*.mp4;*.mov;*.avi;*.mkv;*.webm;*.m4v;*.wmv\0All files\0*.*\0";
    o.lpstrFile = file.data();
    o.nMaxFile = static_cast<DWORD>(file.size());
    o.Flags = OFN_FILEMUSTEXIST | OFN_HIDEREADONLY | OFN_NOCHANGEDIR | OFN_ALLOWMULTISELECT | OFN_EXPLORER;
    std::vector<std::string> out;
    if (!GetOpenFileNameW(&o)) return out;
    // one file: its path. Several: folder \0 name \0 name \0 \0
    const wchar_t* p = file.data();
    const std::string first = narrow(p);
    for (p += std::wcslen(p) + 1; *p; p += std::wcslen(p) + 1) out.push_back(first + "\\" + narrow(p));
    if (out.empty()) out.push_back(first);
    return out;
}

std::string program_dir()
{
    wchar_t w[4096];
    const DWORD n = GetModuleFileNameW(nullptr, w, 4096);
    const std::string p = narrow(n > 0 && n < 4096 ? w : L".\\x");
    return p.substr(0, p.find_last_of("\\/"));
}

void make_dir(const std::string& path) { CreateDirectoryW(widen(path).c_str(), nullptr); }

std::string local_time(double unix_seconds)
{
    const std::time_t t = static_cast<std::time_t>(unix_seconds);
    std::tm tm = {};
    localtime_s(&tm, &t);
    char b[32];
    std::strftime(b, sizeof(b), "%Y-%m-%d %H:%M:%S", &tm);
    return b;
}

void show_error(const std::string& text) { MessageBoxW(nullptr, widen(text).c_str(), L"CLIP events", MB_ICONERROR); }

std::vector<std::string> arguments()
{
    int n = 0;
    wchar_t** w = CommandLineToArgvW(GetCommandLineW(), &n);
    std::vector<std::string> v;
    for (int i = 0; w && i < n; ++i) v.push_back(narrow(w[i]));
    LocalFree(w);
    return v;
}

}  // namespace clipev
