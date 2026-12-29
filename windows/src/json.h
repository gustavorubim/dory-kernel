// Just enough JSON for the model's headers and the judge's requests.
#pragma once
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

struct Json {
    std::string text;                   // a string, or the letters of true, false and null
    double number = 0;
    bool is_number = false, is_array = false; // type information for opt-in chat request validation
    std::vector<Json> list;
    std::map<std::string, Json> map;

    const Json &operator[](const char *key) const {
        static const Json none;
        auto it = map.find(key);
        return it == map.end() ? none : it->second;
    }
    std::vector<int> ints() const {
        std::vector<int> v;
        for (const Json &j : list) v.push_back(int(j.number));
        return v;
    }

    static Json parse(const std::string &s) {
        const char *p = s.c_str();
        return value(p);
    }

private:
    static void space(const char *&p) { while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++; }
    static bool next(const char *&p, char c) {
        space(p);
        if (*p != c) return false;
        p++;
        return true;
    }
    static std::string string(const char *&p) {
        std::string s;
        for (; *p && *p != '"'; p++) s += *p == '\\' ? *++p : *p;       // enough for paths and names
        if (*p) p++;
        return s;
    }
    static Json value(const char *&p) {
        Json j;
        if (next(p, '{')) {
            while (*p && !next(p, '}')) {
                if (!next(p, '"')) break;
                std::string key = string(p);
                next(p, ':');
                j.map[key] = value(p);
                next(p, ',');
            }
        } else if (next(p, '[')) {
            j.is_array = true;
            while (*p && !next(p, ']')) {
                j.list.push_back(value(p));
                next(p, ',');
            }
        } else if (next(p, '"')) j.text = string(p);
        else if (*p >= 'a' && *p <= 'z') while (*p >= 'a' && *p <= 'z') j.text += *p++;
        else {
            char *end;
            j.number = strtod(p, &end);
            j.is_number = end != p;
            p = end == p ? p + (*p != 0) : end;
        }
        return j;
    }
};
