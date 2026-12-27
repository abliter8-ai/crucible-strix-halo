// SPDX-License-Identifier: Apache-2.0
// Crucible Rank-1 FITQ 2.0 Sharded Safetensors Reader, Validator, Tile Repacker & NemoChonk Mapper.
// Header-only C++20: zero external dependencies, leak-free error reporting (filenames only, never paths).
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "fitq2_swar.h"

#include "kernels/fitq2_types.h"

namespace crucible::fitq2_rt {

inline std::string SafeBaseName(const std::string& path) {
  const size_t pos = path.find_last_of("/\\");
  return pos == std::string::npos ? path : path.substr(pos + 1);
}

[[noreturn]] inline void Fitq2Fail(const std::string& file, const std::string& tensor, const std::string& reason) {
  throw std::runtime_error("fitq2 checkpoint error: " + SafeBaseName(file) +
                           (tensor.empty() ? "" : (" [" + tensor + "]")) + ": " + reason);
}

inline int32_t CodeIdFromV2Name(std::string_view name) noexcept {
  if (name == "t4") return fitq2::CODE_FQ4;
  if (name == "q3k2p5") return fitq2::CODE_FQ2P5;
  if (name == "q2k3p5") return fitq2::CODE_FQ3P5;
  if (name == "q3k4p5") return fitq2::CODE_FQ4P5;
  if (name == "q3k5") return fitq2::CODE_FQ5;
  if (name == "q3k5p5") return fitq2::CODE_FQ5P5;
  if (name == "q4k6") return fitq2::CODE_FQ6;
  for (const auto& m : fitq2::kCodeTable) {
    if (name == m.v2_name) return m.code_id;
  }
  return -1;
}

inline size_t SafetensorDtypeBytes(std::string_view dt) noexcept {
  if (dt == "BOOL" || dt == "I8" || dt == "U8" || dt == "F8_E4M3") return 1;
  if (dt == "F16" || dt == "BF16" || dt == "I16" || dt == "U16") return 2;
  if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
  if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
  return 0;
}

struct StTensorDesc {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
  std::string shard_file;
  uint64_t ByteSize() const noexcept { return end - begin; }
};

// Bounded JSON scanner for safetensors headers, model.safetensors.index.json, and fitq_manifest.json.
class JsonCursor {
 public:
  explicit JsonCursor(std::string_view src, std::string file_label = "json")
      : s_(src), file_(std::move(file_label)) {}

  void SkipWs() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
  }
  bool Peek(char c) {
    SkipWs();
    return i_ < s_.size() && s_[i_] == c;
  }
  void Expect(char c) {
    SkipWs();
    if (i_ >= s_.size() || s_[i_] != c) {
      Fitq2Fail(file_, "", std::string("expected '") + c + "' at byte " + std::to_string(i_));
    }
    ++i_;
  }
  void Sep(char close) {
    if (Peek(close)) return;
    Expect(',');
    if (Peek(close)) Fitq2Fail(file_, "", "trailing comma in JSON");
  }
  std::string ReadString() {
    Expect('"');
    std::string out;
    while (i_ < s_.size()) {
      const unsigned char c = static_cast<unsigned char>(s_[i_++]);
      if (c == '"') return out;
      if (c < 32) Fitq2Fail(file_, "", "control character in JSON string");
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        continue;
      }
      if (i_ >= s_.size()) Fitq2Fail(file_, "", "unterminated escape in JSON string");
      const char esc = s_[i_++];
      switch (esc) {
        case '"': case '\\': case '/': out.push_back(esc); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (i_ + 4 > s_.size()) Fitq2Fail(file_, "", "short unicode escape");
          uint32_t code = 0;
          for (int k = 0; k < 4; ++k) {
            const char h = s_[i_++];
            const int d = (h >= '0' && h <= '9') ? (h - '0')
                        : (h >= 'a' && h <= 'f') ? (h - 'a' + 10)
                        : (h >= 'A' && h <= 'F') ? (h - 'A' + 10) : -1;
            if (d < 0) Fitq2Fail(file_, "", "bad hex in unicode escape");
            code = (code << 4) | static_cast<uint32_t>(d);
          }
          if (code < 0x80u) out.push_back(static_cast<char>(code));
          else out.push_back('?');
          break;
        }
        default:
          Fitq2Fail(file_, "", "unsupported JSON string escape");
      }
    }
    Fitq2Fail(file_, "", "unterminated JSON string");
  }
  int64_t ReadInt64() {
    SkipWs();
    const size_t start = i_;
    if (i_ < s_.size() && s_[i_] == '-') ++i_;
    if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') Fitq2Fail(file_, "", "expected JSON integer");
    while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
    int64_t val = 0;
    const auto res = std::from_chars(s_.data() + start, s_.data() + i_, val);
    if (res.ec != std::errc{}) Fitq2Fail(file_, "", "JSON integer overflow");
    return val;
  }
  std::vector<int64_t> ReadIntArray() {
    std::vector<int64_t> arr;
    Expect('[');
    while (!Peek(']')) {
      arr.push_back(ReadInt64());
      Sep(']');
    }
    Expect(']');
    return arr;
  }
  void SkipValue(int depth = 0) {
    if (depth > 64) Fitq2Fail(file_, "", "JSON nesting > 64");
    SkipWs();
    if (i_ >= s_.size()) Fitq2Fail(file_, "", "unexpected EOF in JSON");
    const char c = s_[i_];
    if (c == '"') {
      (void)ReadString();
      return;
    }
    if (c == '{' || c == '[') {
      const char close = (c == '{') ? '}' : ']';
      ++i_;
      while (!Peek(close)) {
        if (c == '{') {
          (void)ReadString();
          Expect(':');
        }
        SkipValue(depth + 1);
        Sep(close);
      }
      Expect(close);
      return;
    }
    while (i_ < s_.size() && s_[i_] != ',' && s_[i_] != '}' && s_[i_] != ']' &&
           s_[i_] != ' ' && s_[i_] != '\n' && s_[i_] != '\r' && s_[i_] != '\t') {
      ++i_;
    }
  }

 private:
  std::string_view s_;
  std::string file_;
  size_t i_ = 0;
};

struct ManifestTensorEntry {
  int32_t code_id = -1;
  int64_t rows = 0;  // out_features (N)
  int64_t cols = 0;  // in_features (K)
  std::string shard;
};

// Sharded mmap-backed safetensors directory reader supporting:
//  1) model.safetensors.index.json (GPTQModel EXL3-FITQ 2.0 or HF sharded packs)
//  2) model.safetensors (single-file packs)
//  3) fitq_manifest.json (standalone FITQ 2.0 packs)
//  4) Optional sidecar overlay files (e.g. mtp-s125-bf16-overlay.safetensors).
class Fitq2Checkpoint {
 public:
  explicit Fitq2Checkpoint(const std::string& dir) : dir_(dir) {
    struct stat sb {};
    if (stat((dir + "/fitq_manifest.json").c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
      LoadFitqManifest(dir + "/fitq_manifest.json");
    }
    if (stat((dir + "/model.safetensors.index.json").c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
      LoadIndexJson(dir + "/model.safetensors.index.json");
    } else if (stat((dir + "/consolidated.safetensors.index.json").c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
      LoadIndexJson(dir + "/consolidated.safetensors.index.json");
    } else if (stat((dir + "/model.safetensors").c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
      MapShardFile("model.safetensors", dir + "/model.safetensors", /*wins=*/false);
    } else if (shard_of_.empty()) {
      Fitq2Fail(dir, "", "no model.safetensors.index.json, model.safetensors, or fitq_manifest.json found");
    }

    if (!NamesEndingWith(".fitq").empty()) {
      kind_ = Fitq2ContainerKind::kExl3Fitq2;
    } else if (!manifest_tensors_.empty()) {
      kind_ = Fitq2ContainerKind::kManifestFitq2;
    }
  }

  Fitq2Checkpoint(const Fitq2Checkpoint&) = delete;
  Fitq2Checkpoint& operator=(const Fitq2Checkpoint&) = delete;

  ~Fitq2Checkpoint() {
    for (auto& [key, m] : maps_) {
      if (m.base && m.size) munmap(const_cast<uint8_t*>(m.base), m.size);
      if (m.fd >= 0) close(m.fd);
    }
  }

  Fitq2ContainerKind Kind() const noexcept { return kind_; }
  const std::string& Dir() const noexcept { return dir_; }
  int32_t BlockSize() const noexcept { return block_size_; }

  void AddSidecarOverlay(const std::string& path, bool wins = true) {
    const std::string key = "sidecar:" + SafeBaseName(path);
    MapShardFile(key, path, wins);
  }

  bool Has(const std::string& name) const {
    return shard_of_.find(name) != shard_of_.end();
  }

  bool HasManifestStem(const std::string& stem) const {
    return manifest_tensors_.find(stem) != manifest_tensors_.end();
  }

  const std::unordered_map<std::string, ManifestTensorEntry>& ManifestTensors() const noexcept {
    return manifest_tensors_;
  }

  void PreloadAllShards() {
    std::lock_guard<std::mutex> lk(shard_mu_);
    std::vector<std::string> shards;
    std::unordered_set<std::string> seen;
    for (const auto& [tname, shard] : shard_of_) {
      (void)tname;
      if (shard.rfind("sidecar:", 0) == 0) continue;
      if (seen.insert(shard).second) shards.push_back(shard);
    }
    std::sort(shards.begin(), shards.end());
    for (const std::string& shard : shards) {
      EnsureShardLoaded(shard);
    }
  }

  const StTensorDesc& Info(const std::string& name) {
    const auto sit = shard_of_.find(name);
    if (sit == shard_of_.end()) Fitq2Fail(dir_, name, "tensor missing from checkpoint index");
    if (const auto tit = tensors_.find(name); tit != tensors_.end() && tit->second.shard_file == sit->second) {
      return tit->second;
    }
    {
      std::lock_guard<std::mutex> lk(shard_mu_);
      EnsureShardLoaded(sit->second);
    }
    const auto tit = tensors_.find(name);
    if (tit == tensors_.end()) Fitq2Fail(sit->second, name, "tensor listed in index but absent from shard header");
    return tit->second;
  }

  const uint8_t* Data(const std::string& name, size_t* out_bytes = nullptr) {
    const StTensorDesc& ti = Info(name);
    if (out_bytes) *out_bytes = static_cast<size_t>(ti.ByteSize());
    const auto mit = maps_.find(ti.shard_file);
    if (mit == maps_.end()) Fitq2Fail(ti.shard_file, name, "shard not mapped");
    return mit->second.base + ti.begin;
  }

  std::vector<std::string> NamesEndingWith(std::string_view suffix) const {
    std::vector<std::string> out;
    for (const auto& [name, shard] : shard_of_) {
      (void)shard;
      if (name.size() >= suffix.size() &&
          std::string_view(name).substr(name.size() - suffix.size()) == suffix) {
        out.push_back(name);
      }
    }
    std::sort(out.begin(), out.end());
    return out;
  }

  std::vector<std::string> AllFitq2LinearStems() const {
    std::vector<std::string> stems;
    if (kind_ == Fitq2ContainerKind::kExl3Fitq2) {
      for (const std::string& fitq_name : NamesEndingWith(".fitq")) {
        stems.push_back(fitq_name.substr(0, fitq_name.size() - 5));
      }
    } else if (kind_ == Fitq2ContainerKind::kManifestFitq2) {
      stems.reserve(manifest_tensors_.size());
      for (const auto& [stem, e] : manifest_tensors_) {
        (void)e;
        stems.push_back(stem);
      }
      std::sort(stems.begin(), stems.end());
    }
    return stems;
  }

  uint64_t TotalUniqueShardBytes() const {
    std::unordered_set<std::string> uniq;
    for (const auto& [t, s] : shard_of_) {
      (void)t;
      if (s.rfind("sidecar:", 0) != 0) uniq.insert(s);
    }
    uint64_t total = 0;
    for (const std::string& s : uniq) {
      struct stat sb {};
      const std::string p = dir_ + "/" + s;
      if (stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
        total += static_cast<uint64_t>(sb.st_size);
      }
    }
    return total;
  }

 private:
  struct ShardMap {
    const uint8_t* base = nullptr;
    size_t size = 0;
    int fd = -1;
  };

  static std::string SlurpFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) Fitq2Fail(path, "", "cannot open file: " + std::string(std::strerror(errno)));
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
  }

  static void ValidatePlainFilename(const std::string& parent, const std::string& name) {
    if (name.empty() || name == "." || name == ".." ||
        name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find('\0') != std::string::npos) {
      Fitq2Fail(parent, "", "shard filename must be a plain filename without path separators");
    }
  }

  void LoadIndexJson(const std::string& index_path) {
    const std::string text = SlurpFile(index_path);
    JsonCursor jc(text, index_path);
    jc.Expect('{');
    bool saw_map = false;
    while (!jc.Peek('}')) {
      const std::string key = jc.ReadString();
      jc.Expect(':');
      if (key == "weight_map") {
        saw_map = true;
        jc.Expect('{');
        while (!jc.Peek('}')) {
          const std::string tname = jc.ReadString();
          jc.Expect(':');
          const std::string shard = jc.ReadString();
          ValidatePlainFilename(index_path, shard);
          shard_of_[tname] = shard;
          jc.Sep('}');
        }
        jc.Expect('}');
      } else {
        jc.SkipValue();
      }
      jc.Sep('}');
    }
    jc.Expect('}');
    if (!saw_map) Fitq2Fail(index_path, "", "missing weight_map in index json");
  }

  void LoadFitqManifest(const std::string& manifest_path) {
    const std::string text = SlurpFile(manifest_path);
    JsonCursor jc(text, manifest_path);
    jc.Expect('{');
    std::unordered_set<std::string> shards_to_map;
    while (!jc.Peek('}')) {
      const std::string key = jc.ReadString();
      jc.Expect(':');
      if (key == "block_size") {
        block_size_ = static_cast<int32_t>(jc.ReadInt64());
      } else if (key == "signs_shard") {
        const std::string s = jc.ReadString();
        ValidatePlainFilename(manifest_path, s);
        shards_to_map.insert(s);
      } else if (key == "tensors") {
        jc.Expect('{');
        while (!jc.Peek('}')) {
          const std::string stem = jc.ReadString();
          jc.Expect(':');
          jc.Expect('{');
          ManifestTensorEntry entry{};
          std::string fmt;
          std::string code_str;
          while (!jc.Peek('}')) {
            const std::string fk = jc.ReadString();
            jc.Expect(':');
            if (fk == "format") fmt = jc.ReadString();
            else if (fk == "code") code_str = jc.ReadString();
            else if (fk == "shape") {
              const auto sh = jc.ReadIntArray();
              if (sh.size() == 2) {
                entry.rows = sh[0];
                entry.cols = sh[1];
              }
            } else if (fk == "shard") {
              entry.shard = jc.ReadString();
              ValidatePlainFilename(manifest_path, entry.shard);
              shards_to_map.insert(entry.shard);
            } else {
              jc.SkipValue();
            }
            jc.Sep('}');
          }
          jc.Expect('}');
          if (fmt == "fitq") {
            entry.code_id = CodeIdFromV2Name(code_str);
            if (entry.code_id < 0) Fitq2Fail(manifest_path, stem, "unknown FITQ 2.0 code '" + code_str + "'");
            manifest_tensors_[stem] = entry;
          } else if (fmt == "plain8") {
            entry.code_id = fitq2::CODE_PLAIN8;
            manifest_tensors_[stem] = entry;
          }
          jc.Sep('}');
        }
        jc.Expect('}');
      } else {
        jc.SkipValue();
      }
      jc.Sep('}');
    }
    jc.Expect('}');
    for (const std::string& s : shards_to_map) {
      EnsureShardLoaded(s);
    }
  }

  void EnsureShardLoaded(const std::string& shard_name) {
    if (maps_.find(shard_name) != maps_.end()) return;
    MapShardFile(shard_name, dir_ + "/" + shard_name, /*wins=*/false);
  }

  void MapShardFile(const std::string& shard_key, const std::string& full_path, bool wins) {
    if (maps_.find(shard_key) != maps_.end()) return;
    const int fd = open(full_path.c_str(), O_RDONLY);
    if (fd < 0) Fitq2Fail(full_path, "", "cannot open shard: " + std::string(std::strerror(errno)));
    struct stat sb {};
    if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 8) {
      close(fd);
      Fitq2Fail(full_path, "", "invalid or truncated safetensors shard");
    }
    const size_t file_size = static_cast<size_t>(sb.st_size);
    void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
      const int e = errno;
      close(fd);
      Fitq2Fail(full_path, "", "mmap failed: " + std::string(std::strerror(e)));
    }
    const auto* base = static_cast<const uint8_t*>(mapped);
    maps_[shard_key] = ShardMap{base, file_size, fd};

    uint64_t hlen = 0;
    for (int b = 0; b < 8; ++b) hlen |= static_cast<uint64_t>(base[b]) << (8 * b);
    if (hlen > file_size - 8) Fitq2Fail(full_path, "", "safetensors header exceeds shard size");
    const uint64_t data0 = 8 + hlen;
    const uint64_t payload = file_size - data0;

    JsonCursor jc(std::string_view(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen)), full_path);
    jc.Expect('{');
    while (!jc.Peek('}')) {
      const std::string tname = jc.ReadString();
      jc.Expect(':');
      if (tname == "__metadata__") {
        jc.SkipValue();
      } else {
        StTensorDesc td{};
        td.shard_file = shard_key;
        std::vector<int64_t> offs;
        unsigned seen = 0;
        jc.Expect('{');
        while (!jc.Peek('}')) {
          const std::string fk = jc.ReadString();
          jc.Expect(':');
          if (fk == "dtype") {
            td.dtype = jc.ReadString();
            seen |= 1u;
          } else if (fk == "shape") {
            td.shape = jc.ReadIntArray();
            seen |= 2u;
          } else if (fk == "data_offsets") {
            offs = jc.ReadIntArray();
            seen |= 4u;
          } else {
            jc.SkipValue();
          }
          jc.Sep('}');
        }
        jc.Expect('}');
        if (seen != 7u || offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0] ||
            static_cast<uint64_t>(offs[1]) > payload) {
          Fitq2Fail(full_path, tname, "malformed safetensors entry or out-of-bounds data_offsets");
        }
        uint64_t expected = SafetensorDtypeBytes(td.dtype);
        if (!expected) Fitq2Fail(full_path, tname, "unsupported dtype " + td.dtype);
        for (int64_t d : td.shape) {
          if (d < 0) Fitq2Fail(full_path, tname, "negative dimension");
          if (d > 0 && expected > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d)) {
            Fitq2Fail(full_path, tname, "tensor byte count overflow");
          }
          expected *= static_cast<uint64_t>(d);
        }
        if (expected != static_cast<uint64_t>(offs[1] - offs[0])) {
          Fitq2Fail(full_path, tname, "shape*dtype byte count does not match data_offsets");
        }
        td.begin = data0 + static_cast<uint64_t>(offs[0]);
        td.end = data0 + static_cast<uint64_t>(offs[1]);
        if (wins || shard_of_.find(tname) == shard_of_.end() || shard_of_[tname] == shard_key) {
          shard_of_[tname] = shard_key;
          tensors_[tname] = std::move(td);
        }
      }
      jc.Sep('}');
    }
    jc.Expect('}');
  }

  mutable std::mutex shard_mu_;
  std::string dir_;
  Fitq2ContainerKind kind_ = Fitq2ContainerKind::kNone;
  int32_t block_size_ = 128;
  std::unordered_map<std::string, std::string> shard_of_;
  std::unordered_map<std::string, StTensorDesc> tensors_;
  std::map<std::string, ShardMap> maps_;
  std::unordered_map<std::string, ManifestTensorEntry> manifest_tensors_;
};

// Host-validated FITQ 2.0 linear tensor bundle ready for GPU upload or zero-copy execution.
struct LoadedFitq2Linear {
  std::string stem;
  int32_t code_id = 0;
  int32_t in_features = 0;   // K (multiple of 128)
  int32_t out_features = 0;  // N (multiple of 128)
  int32_t words_u32 = 0;     // u32 words per 16x16 tile (64 when plain8 is tiled)
  int32_t centre_x2 = 0;
  float unit = 1.0f;
  Fitq2TileOrder tile_order = Fitq2TileOrder::kInputMajor;

  // Raw mapped payload pointer (points directly into shard mmap when zero_copy is used):
  const uint32_t* raw_trellis_u32 = nullptr;  // Non-null when code_id != CODE_PLAIN8 or tiled plain8
  const uint8_t* raw_plain8_u8 = nullptr;     // Non-null when code_id == CODE_PLAIN8 in [N, K] row-major
  size_t raw_bytes = 0;

  // Validated normalized per-channel vectors:
  std::vector<uint16_t> suh_f16;   // [K], FP16 exact +-1.0
  std::vector<uint16_t> svh_f16;   // [N], FP16 exact +-1.0 (or 0.0 for padded dead rows)
  std::vector<float> fitq_srow;    // [N], FP32 positive finite scales (> 0)
  std::vector<uint32_t> repacked;  // Optional [N/16, K/16, words_u32] output-major tile words
};

// Repacks GPTQModel input-major [K/16, N/16, words_u32] tiles (or U8 [N, K] plain8) into
// Crucible column-streaming output-major [N/16, K/16, words_u32] tiles so one Wave32 streaming
// output tile tn across tk = 0..K/16-1 reads strictly sequential 128-bit cache lines.
inline std::vector<uint32_t> RepackFitq2TilesToOutputMajor(
    int32_t code_id, int32_t in_features, int32_t out_features,
    const uint32_t* src_trellis_u32, const uint8_t* src_plain8_u8) {
  const int idx = fitq2::code_index_from_id(code_id);
  if (idx < 0) Fitq2Fail("repack", "", "invalid FITQ 2.0 code_id " + std::to_string(code_id));
  const fitq2::CodeMeta meta = fitq2::kCodeTable[idx];
  const int tk_count = in_features / 16;
  const int tn_count = out_features / 16;
  const int w = meta.words_u32;
  std::vector<uint32_t> dst(static_cast<size_t>(tn_count) * static_cast<size_t>(tk_count) * static_cast<size_t>(w));
  if (code_id == fitq2::CODE_PLAIN8 && src_plain8_u8 != nullptr) {
    for (int tn = 0; tn < tn_count; ++tn) {
      for (int tk = 0; tk < tk_count; ++tk) {
        uint32_t* out_tile = dst.data() + (static_cast<size_t>(tn) * tk_count + tk) * 64u;
        for (int f = 0; f < 16; ++f) {
          const uint8_t* row_ptr = src_plain8_u8 + static_cast<size_t>(16 * tn + f) * in_features + 16 * tk;
          std::memcpy(out_tile + 4 * f, row_ptr, 16);
        }
      }
    }
  } else {
    for (int tk = 0; tk < tk_count; ++tk) {
      for (int tn = 0; tn < tn_count; ++tn) {
        const uint32_t* src_tile = src_trellis_u32 + (static_cast<size_t>(tk) * tn_count + tn) * w;
        uint32_t* dst_tile = dst.data() + (static_cast<size_t>(tn) * tk_count + tk) * w;
        std::memcpy(dst_tile, src_tile, static_cast<size_t>(w) * sizeof(uint32_t));
      }
    }
  }
  return dst;
}

// Loads and strictly validates a single FITQ 2.0 linear stem from either an EXL3-FITQ2 checkpoint
// (<stem>.{fitq,trellis,suh,svh,fitq_srow}) or a standalone fitq_manifest.json checkpoint.
inline LoadedFitq2Linear LoadAndValidateFitq2Linear(
    Fitq2Checkpoint& ck, const std::string& stem, bool repack_output_major = false) {
  LoadedFitq2Linear out{};
  out.stem = stem;

  if (ck.Has(stem + ".fitq")) {
    // 1. Validate <stem>.fitq scalar int32 marker
    const auto& fitq_ti = ck.Info(stem + ".fitq");
    const bool scalar_shape = fitq_ti.shape.empty() || (fitq_ti.shape.size() == 1 && fitq_ti.shape[0] == 1);
    if (fitq_ti.dtype != "I32" || !scalar_shape || fitq_ti.ByteSize() != 4) {
      Fitq2Fail(fitq_ti.shard_file, stem + ".fitq", "expected I32 scalar marker");
    }
    std::memcpy(&out.code_id, ck.Data(stem + ".fitq"), sizeof(int32_t));
    const int code_idx = fitq2::code_index_from_id(out.code_id);
    if (code_idx < 0) {
      Fitq2Fail(fitq_ti.shard_file, stem + ".fitq", "unknown FITQ 2.0 code_id " + std::to_string(out.code_id));
    }
    const fitq2::CodeMeta meta = fitq2::kCodeTable[code_idx];
    out.words_u32 = meta.words_u32;
    out.centre_x2 = meta.centre_x2;
    out.unit = fitq2::bits_to_f32(meta.unit_bits);

    // 2. Validate <stem>.trellis
    const auto& tr_ti = ck.Info(stem + ".trellis");
    if (out.code_id == fitq2::CODE_PLAIN8) {
      if (tr_ti.dtype != "U8" || tr_ti.shape.size() != 2) {
        Fitq2Fail(tr_ti.shard_file, stem + ".trellis", "plain8 .trellis must be U8 [O, I]");
      }
      out.out_features = static_cast<int32_t>(tr_ti.shape[0]);
      out.in_features = static_cast<int32_t>(tr_ti.shape[1]);
      out.raw_plain8_u8 = ck.Data(stem + ".trellis", &out.raw_bytes);
    } else {
      if ((tr_ti.dtype != "I16" && tr_ti.dtype != "U16" && tr_ti.dtype != "U32") || tr_ti.shape.size() != 3) {
        Fitq2Fail(tr_ti.shard_file, stem + ".trellis", "trellis must be 3D I16 [I/16, O/16, 2*words_u32]");
      }
      out.in_features = static_cast<int32_t>(tr_ti.shape[0] * 16);
      out.out_features = static_cast<int32_t>(tr_ti.shape[1] * 16);
      const int64_t expected_inner = (tr_ti.dtype == "U32") ? meta.words_u32 : (2 * meta.words_u32);
      if (tr_ti.shape[2] != expected_inner) {
        Fitq2Fail(tr_ti.shard_file, stem + ".trellis",
                  "trellis inner dim " + std::to_string(tr_ti.shape[2]) + " != expected " +
                  std::to_string(expected_inner) + " for code " + meta.v2_name);
      }
      out.raw_trellis_u32 = reinterpret_cast<const uint32_t*>(ck.Data(stem + ".trellis", &out.raw_bytes));
    }

    if (out.in_features <= 0 || out.out_features <= 0 ||
        (out.in_features % 128) != 0 || (out.out_features % 128) != 0) {
      Fitq2Fail(tr_ti.shard_file, stem, "FITQ 2.0 dimensions must be positive multiples of 128");
    }

    // 3. Validate <stem>.suh (F16 [I/128, 128] or [I], exact +-1.0)
    const auto& suh_ti = ck.Info(stem + ".suh");
    const int64_t suh_elems = (suh_ti.shape.size() == 2) ? (suh_ti.shape[0] * suh_ti.shape[1])
                            : (suh_ti.shape.size() == 1) ? suh_ti.shape[0] : -1;
    if ((suh_ti.dtype != "F16" && suh_ti.dtype != "BF16") || suh_elems != out.in_features ||
        (suh_ti.shape.size() == 2 && suh_ti.shape[1] != 128)) {
      Fitq2Fail(suh_ti.shard_file, stem + ".suh", "expected F16 [I/128, 128] matching in_features");
    }
    const auto* suh_raw = reinterpret_cast<const uint16_t*>(ck.Data(stem + ".suh"));
    out.suh_f16.resize(static_cast<size_t>(out.in_features));
    for (int i = 0; i < out.in_features; ++i) {
      const float v = (suh_ti.dtype == "F16") ? Fp16BitsToF32(suh_raw[i]) : Bf16BitsToF32(suh_raw[i]);
      if (v != 1.0f && v != -1.0f) {
        Fitq2Fail(suh_ti.shard_file, stem + ".suh", "suh must contain exact +-1.0 sign values");
      }
      out.suh_f16[static_cast<size_t>(i)] = (v > 0.0f) ? uint16_t(0x3C00u) : uint16_t(0xBC00u);
    }

    // 4. Validate <stem>.svh (F16 [O/128, 128] or [O], exact +-1.0 or 0.0 for dead/padded channels)
    const auto& svh_ti = ck.Info(stem + ".svh");
    const int64_t svh_elems = (svh_ti.shape.size() == 2) ? (svh_ti.shape[0] * svh_ti.shape[1])
                            : (svh_ti.shape.size() == 1) ? svh_ti.shape[0] : -1;
    if ((svh_ti.dtype != "F16" && svh_ti.dtype != "BF16") || svh_elems != out.out_features ||
        (svh_ti.shape.size() == 2 && svh_ti.shape[1] != 128)) {
      Fitq2Fail(svh_ti.shard_file, stem + ".svh", "expected F16 [O/128, 128] matching out_features");
    }
    const auto* svh_raw = reinterpret_cast<const uint16_t*>(ck.Data(stem + ".svh"));
    out.svh_f16.resize(static_cast<size_t>(out.out_features));
    for (int i = 0; i < out.out_features; ++i) {
      const float v = (svh_ti.dtype == "F16") ? Fp16BitsToF32(svh_raw[i]) : Bf16BitsToF32(svh_raw[i]);
      if (v != 1.0f && v != -1.0f && v != 0.0f) {
        Fitq2Fail(svh_ti.shard_file, stem + ".svh", "svh must contain exact +-1.0 (or 0.0 for dead rows)");
      }
      out.svh_f16[static_cast<size_t>(i)] = (v > 0.0f) ? uint16_t(0x3C00u)
                                          : (v < 0.0f) ? uint16_t(0xBC00u) : uint16_t(0x0000u);
    }

    // 5. Validate <stem>.fitq_srow (F32 [O] normal positive >= 2^-126, or legacy F16 [O] > 0)
    const auto& sr_ti = ck.Info(stem + ".fitq_srow");
    if (sr_ti.shape.size() != 1 || sr_ti.shape[0] != out.out_features ||
        (sr_ti.dtype != "F32" && sr_ti.dtype != "F16")) {
      Fitq2Fail(sr_ti.shard_file, stem + ".fitq_srow", "expected F32 [O] (or legacy F16 [O])");
    }
    out.fitq_srow.resize(static_cast<size_t>(out.out_features));
    if (sr_ti.dtype == "F32") {
      const auto* sr_ptr = reinterpret_cast<const float*>(ck.Data(stem + ".fitq_srow"));
      constexpr float kMinNormalF32 = 1.1754943508222875e-38f;  // 2^-126
      for (int i = 0; i < out.out_features; ++i) {
        const float s = sr_ptr[i];
        if (!std::isfinite(s) || !(s >= kMinNormalF32)) {
          Fitq2Fail(sr_ti.shard_file, stem + ".fitq_srow",
                    "fitq_srow[" + std::to_string(i) + "] is non-finite or < 2^-126");
        }
        out.fitq_srow[static_cast<size_t>(i)] = s;
      }
    } else {
      const auto* sr_ptr = reinterpret_cast<const uint16_t*>(ck.Data(stem + ".fitq_srow"));
      for (int i = 0; i < out.out_features; ++i) {
        const float s = Fp16BitsToF32(sr_ptr[i]);
        if (!std::isfinite(s) || !(s > 0.0f)) {
          Fitq2Fail(sr_ti.shard_file, stem + ".fitq_srow", "legacy F16 fitq_srow <= 0 or non-finite");
        }
        out.fitq_srow[static_cast<size_t>(i)] = s;
      }
    }
  } else if (ck.HasManifestStem(stem)) {
    // Standalone FITQ 2.0 container (fitq_manifest.json)
    const ManifestTensorEntry me = ck.ManifestTensors().at(stem);
    out.code_id = me.code_id;
    const int code_idx = fitq2::code_index_from_id(out.code_id);
    if (code_idx < 0) Fitq2Fail(ck.Dir(), stem, "invalid manifest code_id");
    const fitq2::CodeMeta meta = fitq2::kCodeTable[code_idx];
    out.words_u32 = meta.words_u32;
    out.centre_x2 = meta.centre_x2;
    out.unit = fitq2::bits_to_f32(meta.unit_bits);
    out.out_features = static_cast<int32_t>(me.rows);
    out.in_features = static_cast<int32_t>(me.cols);
    if (out.in_features <= 0 || out.out_features <= 0 ||
        (out.in_features % 128) != 0 || (out.out_features % 128) != 0) {
      Fitq2Fail(ck.Dir(), stem, "manifest tensor dims must be positive multiples of 128");
    }
    if (out.code_id == fitq2::CODE_PLAIN8) {
      const auto& q_ti = ck.Info(stem + ".q");
      if (q_ti.dtype != "U8" || q_ti.shape != std::vector<int64_t>{out.out_features, out.in_features}) {
        Fitq2Fail(q_ti.shard_file, stem + ".q", "expected U8 [N, K]");
      }
      out.raw_plain8_u8 = ck.Data(stem + ".q", &out.raw_bytes);
    } else {
      const auto& st_ti = ck.Info(stem + ".streams");
      if (st_ti.dtype != "U32" || st_ti.shape.size() != 3 ||
          st_ti.shape[0] != out.in_features / 16 || st_ti.shape[1] != out.out_features / 16 ||
          st_ti.shape[2] != meta.words_u32) {
        Fitq2Fail(st_ti.shard_file, stem + ".streams", "unexpected .streams shape/dtype");
      }
      out.raw_trellis_u32 = reinterpret_cast<const uint32_t*>(ck.Data(stem + ".streams", &out.raw_bytes));
    }

    // Shared input signs ("signs" U32 [ceil(max_K/32)], bit 1 -> -1.0, bit 0 -> +1.0)
    const auto& in_s = ck.Info("signs");
    if (in_s.dtype != "U32" || in_s.ByteSize() * 8 < static_cast<uint64_t>(out.in_features)) {
      Fitq2Fail(in_s.shard_file, "signs", "shared U32 signs vector too short for in_features");
    }
    const auto* in_bits = reinterpret_cast<const uint32_t*>(ck.Data("signs"));
    out.suh_f16.resize(static_cast<size_t>(out.in_features));
    for (int k = 0; k < out.in_features; ++k) {
      const bool neg = ((in_bits[k >> 5] >> (k & 31)) & 1u) != 0u;
      out.suh_f16[static_cast<size_t>(k)] = neg ? uint16_t(0xBC00u) : uint16_t(0x3C00u);
    }

    // Output signs (<stem>.out_signs U32 [ceil(N/32)])
    const auto& os_ti = ck.Info(stem + ".out_signs");
    if (os_ti.dtype != "U32" || os_ti.ByteSize() * 8 < static_cast<uint64_t>(out.out_features)) {
      Fitq2Fail(os_ti.shard_file, stem + ".out_signs", "U32 out_signs too short for out_features");
    }
    const auto* out_bits = reinterpret_cast<const uint32_t*>(ck.Data(stem + ".out_signs"));
    out.svh_f16.resize(static_cast<size_t>(out.out_features));
    for (int n = 0; n < out.out_features; ++n) {
      const bool neg = ((out_bits[n >> 5] >> (n & 31)) & 1u) != 0u;
      out.svh_f16[static_cast<size_t>(n)] = neg ? uint16_t(0xBC00u) : uint16_t(0x3C00u);
    }

    // Row scales (<stem>.s_row F32 [N])
    const auto& sr_ti = ck.Info(stem + ".s_row");
    if (sr_ti.dtype != "F32" || sr_ti.shape != std::vector<int64_t>{out.out_features}) {
      Fitq2Fail(sr_ti.shard_file, stem + ".s_row", "expected F32 [N]");
    }
    const auto* sr_ptr = reinterpret_cast<const float*>(ck.Data(stem + ".s_row"));
    out.fitq_srow.assign(sr_ptr, sr_ptr + out.out_features);
    for (int n = 0; n < out.out_features; ++n) {
      if (!std::isfinite(out.fitq_srow[static_cast<size_t>(n)]) || !(out.fitq_srow[static_cast<size_t>(n)] > 0.0f)) {
        Fitq2Fail(sr_ti.shard_file, stem + ".s_row", "non-positive or non-finite s_row");
      }
    }
  } else {
    Fitq2Fail(ck.Dir(), stem, "FITQ 2.0 linear stem not found in checkpoint");
  }

  if (repack_output_major) {
    out.repacked = RepackFitq2TilesToOutputMajor(
        out.code_id, out.in_features, out.out_features, out.raw_trellis_u32, out.raw_plain8_u8);
    out.tile_order = Fitq2TileOrder::kOutputMajor;
  }
  return out;
}

// Reconstructs the unrotated dense weight matrix W [out_features, in_features] row-major in FP32:
//   W = diag(svh) * H_out * diag(unit * fitq_srow) * Wr^T * H_in * diag(suh)
// Used for reconstructing trunk/GDP/DSA/head projections into Crucible's GroupedMatrix/LosslessMatrix
// while routed MoE experts execute directly in compressed FITQ 2.0 tile format.
inline void DequantizeFitq2Strip128(
    const LoadedFitq2Linear& lin, const float* suh_f32, int strip, float* strip_fp32) {
  const int K = lin.in_features;
  const int N = lin.out_features;
  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const int nb = strip * 128;
  const int tn0 = nb / 16;
  const float centre = 0.5f * static_cast<float>(lin.centre_x2);

  for (int r = 0; r < 128; ++r) {
    const int n = nb + r;
    const int tn = tn0 + (r >> 4);
    const int f = r & 15;
    const float row_scale = lin.unit * lin.fitq_srow[static_cast<size_t>(n)];
    float* dst_row = strip_fp32 + static_cast<size_t>(r) * K;
    for (int tk = 0; tk < tk_count; ++tk) {
      uint32_t r4[4];
      if (lin.tile_order == Fitq2TileOrder::kOutputMajor && !lin.repacked.empty()) {
        const uint32_t* tile = lin.repacked.data() + (static_cast<size_t>(tn) * tk_count + tk) * lin.words_u32;
        fitq2::decode_row_by_id(lin.code_id, tile, f, r4);
      } else if (lin.code_id == fitq2::CODE_PLAIN8 && lin.raw_plain8_u8 != nullptr) {
        std::memcpy(r4, lin.raw_plain8_u8 + static_cast<size_t>(n) * K + static_cast<size_t>(tk) * 16, 16);
      } else {
        const uint32_t* tile = lin.raw_trellis_u32 + (static_cast<size_t>(tk) * tn_count + tn) * lin.words_u32;
        fitq2::decode_row_by_id(lin.code_id, tile, f, r4);
      }
      float* d = dst_row + static_cast<size_t>(tk) * 16;
      for (int i = 0; i < 4; ++i) {
        const uint32_t w = r4[i];
        d[4 * i + 0] = (static_cast<float>((w >> 0) & 0xFFu) - centre) * row_scale;
        d[4 * i + 1] = (static_cast<float>((w >> 8) & 0xFFu) - centre) * row_scale;
        d[4 * i + 2] = (static_cast<float>((w >> 16) & 0xFFu) - centre) * row_scale;
        d[4 * i + 3] = (static_cast<float>((w >> 24) & 0xFFu) - centre) * row_scale;
      }
    }
    for (int b = 0; b < K; b += 128) {
      fitq2::hadamard128_f32(dst_row + b);
      for (int j = 0; j < 128; ++j) {
        dst_row[b + j] *= suh_f32[b + j];
      }
    }
  }

  float svh_blk[128];
  for (int j = 0; j < 128; ++j) svh_blk[j] = Fp16BitsToF32(lin.svh_f16[static_cast<size_t>(nb + j)]);
  float col_buf[128];
  for (int k = 0; k < K; ++k) {
    for (int j = 0; j < 128; ++j) {
      col_buf[j] = strip_fp32[static_cast<size_t>(j) * K + k];
    }
    fitq2::hadamard128_f32(col_buf);
    for (int j = 0; j < 128; ++j) {
      strip_fp32[static_cast<size_t>(j) * K + k] = col_buf[j] * svh_blk[j];
    }
  }
}

inline void DequantizeFitq2ToUnrotatedFp32(const LoadedFitq2Linear& lin, float* out_w_row_major) {
  const int K = lin.in_features;
  const int N = lin.out_features;
  const int n_strips = N / 128;
  std::vector<float> suh_f32(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) suh_f32[static_cast<size_t>(k)] = Fp16BitsToF32(lin.suh_f16[static_cast<size_t>(k)]);

  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int nt = std::min(n_strips, std::min(hw, 16));
  if (nt <= 1) {
    for (int strip = 0; strip < n_strips; ++strip) {
      DequantizeFitq2Strip128(lin, suh_f32.data(), strip,
                              out_w_row_major + static_cast<size_t>(strip) * 128 * K);
    }
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  for (int t = 0; t < nt; ++t) {
    pool.emplace_back([&, t]() {
      for (int strip = t; strip < n_strips; strip += nt) {
        DequantizeFitq2Strip128(lin, suh_f32.data(), strip,
                                out_w_row_major + static_cast<size_t>(strip) * 128 * K);
      }
    });
  }
  for (auto& th : pool) th.join();
}

inline std::vector<uint16_t> DequantizeFitq2ToUnrotatedBf16(const LoadedFitq2Linear& lin) {
  const int K = lin.in_features;
  const int N = lin.out_features;
  const int n_strips = N / 128;
  const size_t count = static_cast<size_t>(N) * static_cast<size_t>(K);
  std::vector<uint16_t> out_bf16(count);
  std::vector<float> suh_f32(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) suh_f32[static_cast<size_t>(k)] = Fp16BitsToF32(lin.suh_f16[static_cast<size_t>(k)]);

  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int nt = std::min(n_strips, std::min(hw, 16));
  auto worker = [&](int t) {
    std::vector<float> strip_fp32(static_cast<size_t>(128) * static_cast<size_t>(K));
    for (int strip = t; strip < n_strips; strip += nt) {
      DequantizeFitq2Strip128(lin, suh_f32.data(), strip, strip_fp32.data());
      uint16_t* dst = out_bf16.data() + static_cast<size_t>(strip) * 128 * K;
      for (size_t i = 0; i < strip_fp32.size(); ++i) {
        dst[i] = F32ToBf16Bits(strip_fp32[i]);
      }
    }
  };
  if (nt <= 1) {
    worker(0);
    return out_bf16;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  for (int t = 0; t < nt; ++t) pool.emplace_back(worker, t);
  for (auto& th : pool) th.join();
  return out_bf16;
}

// Maps Crucible's 72-sublayer Megatron layer index (`kPattern`) to HuggingFace 40-block index (`0..39`),
// matching `HYBRID_PATTERN` in `build_fitq2_recipes.py` and `schema.h`.
inline int NemoMegatronSublayerToHfBlock(int meg_layer) noexcept {
  static constexpr char kPattern[] =
      "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
  if (meg_layer < 0 || meg_layer >= 72) return -1;
  int hf_block = -1;
  for (int i = 0; i < 72; ++i) {
    const char ch = kPattern[i];
    if (ch == 'M' || ch == '*') ++hf_block;
    const int ml = (ch == 'E') ? (i - 1) : i;
    if (ml == meg_layer) return hf_block;
  }
  return -1;
}

// Translates a Crucible Megatron NemoChonk suffix (after `layers.<idx>.` or `mtp_layers.0.`) to
// candidate HuggingFace / ExLlamaV3 / Strata FITQ 2.0 suffixes.
inline std::vector<std::string> NemoChonkHfSuffixCandidates(const std::string& meg_suffix) {
  std::vector<std::string> out;
  auto push_pair = [&](const char* a, const char* b) {
    out.emplace_back(a);
    if (b) out.emplace_back(b);
  };
  if (meg_suffix == "attention.wq") push_pair("mixer.q_proj", "self_attn.q_proj");
  else if (meg_suffix == "attention.wk") push_pair("mixer.k_proj", "self_attn.k_proj");
  else if (meg_suffix == "attention.wv") push_pair("mixer.v_proj", "self_attn.v_proj");
  else if (meg_suffix == "attention.wo_gate") push_pair("mixer.o_gate_proj", nullptr);
  else if (meg_suffix == "attention.wo") push_pair("mixer.o_proj", "self_attn.o_proj");
  else if (meg_suffix == "attention.w_decay") push_pair("mixer.decay_proj", nullptr);
  else if (meg_suffix == "attention.w_beta") push_pair("mixer.beta_proj", nullptr);
  else if (meg_suffix == "ffn.ffn.w1") push_pair("ffn.w1", "mlp.w1");
  else if (meg_suffix == "ffn.ffn.w2") push_pair("ffn.w2", "mlp.w2");
  else if (meg_suffix == "shared_experts.w1") push_pair("ffn.shared_w1", "ffn.shared_experts.w1");
  else if (meg_suffix == "shared_experts.w2") push_pair("ffn.shared_w2", "ffn.shared_experts.w2");
  else if (meg_suffix == "routed_expert_down_proj") push_pair("ffn.routed_expert_down_proj", nullptr);
  else if (meg_suffix == "routed_expert_up_proj") push_pair("ffn.routed_expert_up_proj", nullptr);
  else if (meg_suffix.rfind("attention.indexer.", 0) == 0) {
    out.push_back("mixer.indexer_" + meg_suffix.substr(18));
    out.push_back("mixer." + meg_suffix.substr(10));
    out.push_back(meg_suffix);
  } else if (meg_suffix.rfind("experts.", 0) == 0) {
    out.push_back("ffn." + meg_suffix);
  }
  out.push_back(meg_suffix);
  return out;
}

// Resolves Crucible's internal NemoChonk Megatron stem (e.g. "layers.5.experts.0.w1", "output",
// "layers.0.attention.wq", "mtp_layers.0.experts.0.w1") against either Megatron-named or
// HuggingFace Mistral-5 FITQ 2.0 checkpoints ("model.language_model.layers.<b_idx>.ffn.experts...").
inline std::string ResolveNemoChonkFitq2Stem(const Fitq2Checkpoint& ck, const std::string& nemo_stem) {
  auto exists = [&](const std::string& s) {
    return ck.Has(s + ".fitq") || ck.HasManifestStem(s);
  };
  auto check_prefixed = [&](const std::string& rel) -> std::string {
    if (exists(rel)) return rel;
    for (const char* pfx : {"model.language_model.", "language_model.model.", "model.", "language_model."}) {
      const std::string cand = std::string(pfx) + rel;
      if (exists(cand)) return cand;
    }
    return "";
  };

  const bool is_hf_layout =
      ck.Has("model.language_model.embed_tokens.weight") ||
      ck.Has("language_model.model.embed_tokens.weight") ||
      ck.Has("model.embed_tokens.weight") ||
      ck.Has("embed_tokens.weight") ||
      ck.Has("model.language_model.layers.0.mixer.A_log") ||
      ck.Has("layers.0.mixer.A_log");
  if (!(is_hf_layout && nemo_stem.rfind("layers.", 0) == 0)) {
    if (std::string hit = check_prefixed(nemo_stem); !hit.empty()) return hit;
  }

  if (nemo_stem.rfind("layers.", 0) == 0) {
    const size_t dot2 = nemo_stem.find('.', 7);
    if (dot2 != std::string::npos) {
      int meg_layer = -1;
      const auto rc = std::from_chars(nemo_stem.data() + 7, nemo_stem.data() + dot2, meg_layer);
      if (rc.ec == std::errc{} && rc.ptr == nemo_stem.data() + dot2) {
        const int hf_block = NemoMegatronSublayerToHfBlock(meg_layer);
        if (hf_block >= 0) {
          const std::string meg_sfx = nemo_stem.substr(dot2 + 1);
          for (const std::string& sfx : NemoChonkHfSuffixCandidates(meg_sfx)) {
            const std::string rel = "layers." + std::to_string(hf_block) + "." + sfx;
            if (std::string hit = check_prefixed(rel); !hit.empty()) return hit;
          }
        }
      }
    }
  } else if (nemo_stem.rfind("mtp_layers.0.", 0) == 0) {
    const std::string rest = nemo_stem.substr(13);
    for (const std::string& sfx : NemoChonkHfSuffixCandidates(rest)) {
      for (const char* m_pfx : {"mtp.", "mtp.layers.0.", "mtp_layers.0."}) {
        if (std::string hit = check_prefixed(std::string(m_pfx) + sfx); !hit.empty()) return hit;
      }
    }
  }
  if (nemo_stem == "mtp_linear") {
    if (std::string hit = check_prefixed("mtp.fc"); !hit.empty()) return hit;
  }

  if (nemo_stem == "output") {
    for (const char* alt : {"lm_head", "language_model.lm_head", "model.lm_head", "model.language_model.lm_head"}) {
      if (exists(alt)) return alt;
    }
  }
  return "";
}

inline bool IsFitq2CheckpointDir(const std::string& dir) noexcept {
  struct stat sb {};
  if (stat((dir + "/fitq_manifest.json").c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) return true;
  for (const char* idx_name : {"model.safetensors.index.json", "consolidated.safetensors.index.json"}) {
    const std::string idx_path = dir + "/" + idx_name;
    if (stat(idx_path.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
      std::ifstream f(idx_path);
      if (f) {
        std::string head(65536, '\0');
        f.read(head.data(), static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<size_t>(f.gcount()));
        if (head.find(".fitq\"") != std::string::npos || head.find(".fitq_srow\"") != std::string::npos) {
          return true;
        }
      }
    }
  }
  const std::string single_path = dir + "/model.safetensors";
  if (stat(single_path.c_str(), &sb) == 0 && S_ISREG(sb.st_mode) && sb.st_size > 16) {
    std::ifstream f(single_path, std::ios::binary);
    if (f) {
      uint64_t hlen = 0;
      f.read(reinterpret_cast<char*>(&hlen), 8);
      if (f && hlen > 0 && hlen <= (64ULL << 20)) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(hlen, 65536ULL));
        std::string head(n, '\0');
        f.read(head.data(), static_cast<std::streamsize>(n));
        if (head.find(".fitq\"") != std::string::npos || head.find(".fitq_srow\"") != std::string::npos) {
          return true;
        }
      }
    }
  }
  return false;
}

}  // namespace crucible::fitq2_rt
