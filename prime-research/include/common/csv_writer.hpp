// csv_writer.hpp
//
// 実験結果の出力
//   - CsvWriter   : 列名を最初に決める CSV（RFC 4180 のエスケープ）。列数の不一致は例外。
//                   追記モードでは、既存のファイルのヘッダが一致することを確かめてから書き足す。
//   - JsonlWriter : 1 行 1 オブジェクトの JSON（JSON Lines）。実行環境や設定の記録に使う。
//
// 値の書式
//   - 整数（std::uint8_t を含む）: 10 進数
//   - 浮動小数点数: 往復で同じ値に戻る桁数（max_digits10）。ロケールに依存しない（常に '.'）。
//                   CSV では nan / inf / -inf、JSON では null
//   - bool: true / false
//   - 文字列: CSV では , " CR LF や前後の空白を含むときだけ "..." で囲み、" は "" にする
//
// 既定では 1 行ごとに flush する（長い実験が途中で止まっても、それまでの行は残る）。

#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace prime_research {

// ===========================================================================
// 値の書式
// ===========================================================================

namespace detail {

template <class T>
concept StringLike = std::convertible_to<const T&, std::string_view>;

template <std::floating_point T>
std::string format_floating(T v, bool json) {
    if (std::isnan(v)) return json ? "null" : "nan";
    if (std::isinf(v)) return json ? "null" : (v > 0 ? "inf" : "-inf");
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os.precision(std::numeric_limits<T>::max_digits10);
    os << v;
    return os.str();
}

template <class T>
std::string format_value(const T& v, bool json) {
    using U = std::remove_cvref_t<T>;
    if constexpr (std::is_same_v<U, bool>) {
        return v ? "true" : "false";
    } else if constexpr (std::is_same_v<U, char>) {
        return std::string(1, v);  // char は 1 文字の文字列として扱う（数値にはしない）
    } else if constexpr (std::integral<U>) {
        if constexpr (std::is_signed_v<U>) return std::to_string(static_cast<long long>(v));
        else return std::to_string(static_cast<unsigned long long>(v));
    } else if constexpr (std::floating_point<U>) {
        return format_floating(v, json);
    } else if constexpr (StringLike<U>) {
        return std::string(std::string_view(v));
    } else {
        static_assert(sizeof(U) == 0, "unsupported value type for CSV/JSONL output");
    }
}

}  // namespace detail

// RFC 4180 のエスケープ
inline std::string csv_escape(std::string_view s) {
    const bool needs = s.find_first_of(",\"\r\n") != std::string_view::npos ||
                       (!s.empty() && (s.front() == ' ' || s.back() == ' ' || s.front() == '\t' || s.back() == '\t'));
    if (!needs) return std::string(s);
    std::string o;
    o.reserve(s.size() + 2);
    o += '"';
    for (char c : s) {
        if (c == '"') o += '"';
        o += c;
    }
    o += '"';
    return o;
}

// ===========================================================================
// CsvWriter
// ===========================================================================

// CsvWriter の設定（クラスの外に置く：入れ子の構造体のメンバ初期化子は、同じクラスの既定引数に使えないため）
struct CsvWriterOptions {
    bool append = false;          // true なら既存のファイルに追記（ヘッダが一致すること）
    bool flush_each_row = true;   // 1 行ごとに flush する
    std::string line_end = "\n";  // RFC 4180 どおりにするなら "\r\n"
};

class CsvWriter {
public:
    using Options = CsvWriterOptions;

    CsvWriter() = default;
    CsvWriter(const std::filesystem::path& path, std::vector<std::string> header) : CsvWriter(path, std::move(header), Options{}) {}
    CsvWriter(const std::filesystem::path& path, std::vector<std::string> header, Options opt) {
        open(path, std::move(header), std::move(opt));
    }
    CsvWriter(const CsvWriter&) = delete;
    CsvWriter& operator=(const CsvWriter&) = delete;
    CsvWriter(CsvWriter&&) noexcept = default;
    CsvWriter& operator=(CsvWriter&&) noexcept = default;
    ~CsvWriter() {
        if (out_.is_open()) out_.flush();
    }

    void open(const std::filesystem::path& path, std::vector<std::string> header, Options opt = {}) {
        if (header.empty()) throw std::invalid_argument("CsvWriter: header must not be empty");
        path_ = path;
        header_ = std::move(header);
        opt_ = std::move(opt);
        rows_ = 0;
        if (path_.has_parent_path()) std::filesystem::create_directories(path_.parent_path());

        const std::string header_line = join(header_);
        bool write_header = true;
        if (opt_.append && std::filesystem::exists(path_) && std::filesystem::file_size(path_) > 0) {
            std::ifstream in(path_, std::ios::binary);
            std::string first;
            std::getline(in, first);
            if (!first.empty() && first.back() == '\r') first.pop_back();
            if (first != header_line)
                throw std::runtime_error("CsvWriter: header mismatch when appending to " + path_.string() +
                                         "\n  existing: " + first + "\n  new:      " + header_line);
            write_header = false;
        }
        out_.open(path_, std::ios::binary | (opt_.append ? std::ios::app : std::ios::trunc));
        if (!out_) throw std::runtime_error("CsvWriter: cannot open " + path_.string());
        if (write_header) write_line(header_line);
    }

    [[nodiscard]] bool is_open() const noexcept { return out_.is_open(); }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] const std::vector<std::string>& header() const noexcept { return header_; }
    [[nodiscard]] std::size_t rows_written() const noexcept { return rows_; }

    // 値を列の順に並べて 1 行書く（型は整数・浮動小数点数・bool・文字列）
    template <class... Ts>
    void write_row(const Ts&... values) {
        std::vector<std::string> cells;
        cells.reserve(sizeof...(Ts));
        (cells.push_back(detail::format_value(values, false)), ...);
        write_cells(cells);
    }

    // 書式済みの文字列を 1 行書く
    void write_cells(const std::vector<std::string>& cells) {
        if (!out_.is_open()) throw std::logic_error("CsvWriter: not open");
        if (cells.size() != header_.size())
            throw std::invalid_argument("CsvWriter: " + std::to_string(cells.size()) + " values for " +
                                        std::to_string(header_.size()) + " columns in " + path_.string());
        write_line(join(cells));
        ++rows_;
    }

    void flush() {
        out_.flush();
        check("flush");
    }
    void close() {
        if (out_.is_open()) {
            out_.flush();
            check("flush");
            out_.close();
        }
    }

private:
    static std::string join(const std::vector<std::string>& cells) {
        std::string line;
        for (std::size_t i = 0; i < cells.size(); ++i) {
            if (i) line += ',';
            line += csv_escape(cells[i]);
        }
        return line;
    }
    void write_line(const std::string& line) {
        out_ << line << opt_.line_end;
        if (opt_.flush_each_row) out_.flush();
        check("write");
    }
    void check(const char* what) const {
        if (!out_) throw std::runtime_error(std::string("CsvWriter: ") + what + " failed for " + path_.string());
    }

    std::filesystem::path path_;
    std::vector<std::string> header_;
    Options opt_;
    std::ofstream out_;
    std::size_t rows_ = 0;
};

// ===========================================================================
// JsonlWriter
// ===========================================================================

class JsonValue {
public:
    using Storage = std::variant<std::nullptr_t, bool, long long, unsigned long long, double, std::string>;

    JsonValue() : v_(nullptr) {}
    JsonValue(std::nullptr_t) : v_(nullptr) {}
    JsonValue(bool b) : v_(b) {}
    JsonValue(const char* s) : v_(std::string(s)) {}
    JsonValue(std::string s) : v_(std::move(s)) {}
    JsonValue(std::string_view s) : v_(std::string(s)) {}
    template <std::integral T>
        requires(!std::is_same_v<T, bool>)
    JsonValue(T x) {
        if constexpr (std::is_same_v<T, char>) v_ = std::string(1, x);
        else if constexpr (std::is_signed_v<T>) v_ = static_cast<long long>(x);
        else v_ = static_cast<unsigned long long>(x);
    }
    template <std::floating_point T>
    JsonValue(T x) : v_(static_cast<double>(x)) {}

    [[nodiscard]] std::string to_json() const {
        struct V {
            std::string operator()(std::nullptr_t) const { return "null"; }
            std::string operator()(bool b) const { return b ? "true" : "false"; }
            std::string operator()(long long x) const { return std::to_string(x); }
            std::string operator()(unsigned long long x) const { return std::to_string(x); }
            std::string operator()(double x) const { return detail::format_floating(x, true); }
            std::string operator()(const std::string& s) const { return quote(s); }
        };
        return std::visit(V{}, v_);
    }

    // RFC 8259 の文字列（制御文字は \uXXXX。UTF-8 はそのまま通す）
    static std::string quote(std::string_view s) {
        std::string o;
        o.reserve(s.size() + 2);
        o += '"';
        for (const char ch : s) {
            const auto c = static_cast<unsigned char>(ch);
            switch (c) {
                case '"': o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\b': o += "\\b"; break;
                case '\f': o += "\\f"; break;
                case '\n': o += "\\n"; break;
                case '\r': o += "\\r"; break;
                case '\t': o += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[7];
                        std::snprintf(buf, sizeof buf, "\\u%04x", c);
                        o += buf;
                    } else {
                        o += static_cast<char>(c);
                    }
            }
        }
        o += '"';
        return o;
    }

private:
    Storage v_;
};

class JsonlWriter {
public:
    JsonlWriter() = default;
    explicit JsonlWriter(const std::filesystem::path& path, bool append = false) { open(path, append); }
    JsonlWriter(const JsonlWriter&) = delete;
    JsonlWriter& operator=(const JsonlWriter&) = delete;
    JsonlWriter(JsonlWriter&&) noexcept = default;
    JsonlWriter& operator=(JsonlWriter&&) noexcept = default;

    void open(const std::filesystem::path& path, bool append = false) {
        path_ = path;
        if (path_.has_parent_path()) std::filesystem::create_directories(path_.parent_path());
        out_.open(path_, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
        if (!out_) throw std::runtime_error("JsonlWriter: cannot open " + path_.string());
    }
    [[nodiscard]] bool is_open() const noexcept { return out_.is_open(); }

    // キーは書いた順のまま。同じキーを 2 回渡さないこと（JSON として曖昧になる）
    void write(const std::vector<std::pair<std::string, JsonValue>>& fields) {
        if (!out_.is_open()) throw std::logic_error("JsonlWriter: not open");
        std::string line = "{";
        for (std::size_t i = 0; i < fields.size(); ++i) {
            if (i) line += ',';
            line += JsonValue::quote(fields[i].first);
            line += ':';
            line += fields[i].second.to_json();
        }
        line += "}\n";
        out_ << line;
        out_.flush();
        if (!out_) throw std::runtime_error("JsonlWriter: write failed for " + path_.string());
    }

private:
    std::filesystem::path path_;
    std::ofstream out_;
};

}  // namespace prime_research
