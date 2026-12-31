#include "gui/gui_platform.hpp"

#include <windows.h>
// after windows.h
#include <mfapi.h>
#include <mfidl.h>
#include <shellapi.h>
#include <shobjidl.h>

#include <ctime>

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
    // the first time: the folder the program was started from; later in the same run: the folder used last
    static std::wstring folder = [] {
        std::vector<wchar_t> w(32768);
        const DWORD n = GetCurrentDirectoryW(static_cast<DWORD>(w.size()), w.data());
        return std::wstring(w.data(), n < w.size() ? n : 0);
    }();
    std::vector<std::string> out;
    const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    IFileOpenDialog* dlg = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg)))) {
        const COMDLG_FILTERSPEC types[] = {{L"Video files", L"*.mp4;*.mov;*.avi;*.mkv;*.webm;*.m4v;*.wmv"}, {L"All files", L"*.*"}};
        dlg->SetFileTypes(2, types);
        FILEOPENDIALOGOPTIONS opt = 0;
        dlg->GetOptions(&opt);
        dlg->SetOptions(opt | FOS_ALLOWMULTISELECT | FOS_FILEMUSTEXIST | FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR);
        IShellItem* dir = nullptr;
        if (SUCCEEDED(SHCreateItemFromParsingName(folder.c_str(), nullptr, IID_PPV_ARGS(&dir)))) {
            dlg->SetFolder(dir);  // unlike SetDefaultFolder, also when Windows remembers another one
            dir->Release();
        }
        IShellItemArray* items = nullptr;
        if (SUCCEEDED(dlg->Show(static_cast<HWND>(owner))) && SUCCEEDED(dlg->GetResults(&items))) {
            DWORD n = 0;
            items->GetCount(&n);
            for (DWORD i = 0; i < n; ++i) {
                IShellItem* item = nullptr;
                wchar_t* path = nullptr;
                if (FAILED(items->GetItemAt(i, &item))) continue;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                    out.push_back(narrow(path));
                    const std::wstring p = path;
                    folder = p.substr(0, p.find_last_of(L'\\') + 1);
                    CoTaskMemFree(path);
                }
                item->Release();
            }
            items->Release();
        }
        dlg->Release();
    }
    if (SUCCEEDED(com)) CoUninitialize();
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
