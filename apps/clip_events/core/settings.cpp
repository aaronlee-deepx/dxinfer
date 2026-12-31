#include "core/settings.hpp"

#include <rapidjson/document.h>
#include <rapidjson/prettywriter.h>
#include <rapidjson/stringbuffer.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace clipev {

namespace {

std::string text(const rapidjson::Value& o, const char* key)
{
    const auto it = o.FindMember(key);
    return it != o.MemberEnd() && it->value.IsString() ? std::string(it->value.GetString(), it->value.GetStringLength())
                                                       : std::string();
}

}  // namespace

Settings load_settings(const std::string& path)
{
    Settings s;
    std::ifstream f(path, std::ios::binary);
    if (!f) return s;
    const std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    rapidjson::Document d;
    d.Parse(raw.data(), raw.size());
    if (d.HasParseError() || !d.IsObject()) throw std::runtime_error("settings file is damaged: " + path);
    const auto t = d.FindMember("threshold");
    if (t != d.MemberEnd() && t->value.IsNumber()) s.threshold = t->value.GetFloat();
    const auto st = d.FindMember("streams");
    if (st != d.MemberEnd() && st->value.IsArray()) {
        s.streams.clear();
        for (const auto& v : st->value.GetArray())
            if (v.IsString() && v.GetStringLength() > 0 && s.streams.size() < 6) s.streams.push_back(v.GetString());
    } else if (!text(d, "source").empty()) {  // written by the version with one source
        s.streams = {text(d, "source")};
    }
    const auto ev = d.FindMember("events");
    if (ev != d.MemberEnd() && ev->value.IsArray())
        for (const auto& e : ev->value.GetArray()) {
            if (!e.IsObject() || s.events.size() >= 10) continue;
            SavedEvent v{text(e, "prompt"), text(e, "opposite")};
            if (!v.prompt.empty()) s.events.push_back(std::move(v));
        }
    return s;
}

void save_settings(const std::string& path, const Settings& s)
{
    rapidjson::StringBuffer b;
    rapidjson::PrettyWriter<rapidjson::StringBuffer> w(b);
    const auto str = [&w](const std::string& v) { w.String(v.data(), static_cast<rapidjson::SizeType>(v.size())); };
    w.StartObject();
    w.Key("threshold");
    w.Double(static_cast<double>(s.threshold));
    w.Key("streams");
    w.StartArray();
    for (const std::string& v : s.streams) str(v);
    w.EndArray();
    w.Key("events");
    w.StartArray();
    for (const SavedEvent& e : s.events) {
        w.StartObject();
        w.Key("prompt");
        str(e.prompt);
        w.Key("opposite");
        str(e.opposite);
        w.EndObject();
    }
    w.EndArray();
    w.EndObject();

    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << b.GetString() << "\n";
        if (!f.flush()) throw std::runtime_error("cannot write " + tmp);
    }
    std::remove(path.c_str());  // rename() does not replace an existing file on Windows
    if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot write " + path);
}

namespace {

std::string quoted(const std::string& s)
{
    std::string q = "\"";
    // a leading = + - @ would be run as a formula by spreadsheet programs
    if (!s.empty() && std::string("=+-@").find(s[0]) != std::string::npos) q += '\'';
    for (char c : s) {
        if (c == '"') q += '"';
        q += c == '\n' || c == '\r' ? ' ' : c;
    }
    return q + '"';
}

}  // namespace

const char* csv_header() { return "start,end,seconds,peak_score,prompt,source"; }

std::string csv_line(const std::string& start, const std::string& end, double seconds, float peak,
                     const std::string& prompt, const std::string& source)
{
    char n[64];
    std::snprintf(n, sizeof(n), "%.1f,%.3f", seconds, static_cast<double>(peak));
    return start + "," + end + "," + n + "," + quoted(prompt) + "," + quoted(source);
}

}  // namespace clipev
