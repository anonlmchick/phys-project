#include "planetary/artifact_io.hpp"
#include <filesystem>
#include <fstream>
#include <system_error>
#include <unistd.h>
#include <cstring>
#include <iostream>
#include <memory>

namespace fs = std::filesystem;
using namespace planetary::archive;

int failures = 0;
#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::cerr << "FAIL: " #cond << " at line " << __LINE__ << "\n";                              \
      failures++;                                                                                  \
    }                                                                                              \
  } while (0)

class TempDirGuard {
private:
  fs::path path_;
  bool active_ = true;

public:
  explicit TempDirGuard(const fs::path &p) : path_(p) {}
  ~TempDirGuard() {
    if (active_) {
      std::error_code ec;
      fs::remove_all(path_, ec);
    }
  }
  TempDirGuard(const TempDirGuard &) = delete;
  TempDirGuard &operator=(const TempDirGuard &) = delete;
  TempDirGuard(TempDirGuard &&other) noexcept
      : path_(std::move(other.path_)), active_(other.active_) {
    other.active_ = false;
  }
  TempDirGuard &operator=(TempDirGuard &&other) noexcept {
    if (this != &other) {
      if (active_) {
        std::error_code ec;
        fs::remove_all(path_, ec);
      }
      path_ = std::move(other.path_);
      active_ = other.active_;
      other.active_ = false;
    }
    return *this;
  }
  const fs::path &path() const { return path_; }
};

int main(int argc, char **argv) {
  try {
    fs::path base = fs::temp_directory_path();
    if (argc > 1)
      base = argv[1];
    std::string tmpl = (base / "archive_test_XXXXXX").string();
    std::vector<char> tmp(tmpl.begin(), tmpl.end());
    tmp.push_back('\0');
    char *dir = mkdtemp(tmp.data());
    if (!dir)
      return 1;
    fs::path testdir(dir);
    TempDirGuard guard(testdir);

    std::vector<std::uint8_t> abc = {'a', 'b', 'c'};
    CHECK(sha256(abc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    std::vector<std::pair<std::string, std::string>> kv1 = {{"seed", "1"}, {"key", "value"}};
    std::vector<std::pair<std::string, std::string>> kv2 = {{"key", "value"}, {"seed", "1"}};
    std::string pk1 = physics_key(kv1), pk2 = physics_key(kv2);
    CHECK(pk1 == pk2);
    kv1[0].second = "2";
    CHECK(physics_key(kv1) != pk1);
    std::vector<std::pair<std::string, std::string>> concatenation1 = {{"a", "bc"},
                                                                       {"key", "value"}};
    std::vector<std::pair<std::string, std::string>> concatenation2 = {{"ab", "c"},
                                                                       {"key", "value"}};
    CHECK(physics_key(concatenation1) != physics_key(concatenation2));
    std::vector<std::pair<std::string, std::string>> dup = {{"a", "1"}, {"a", "2"}};
    bool rejected = false;
    try {
      physics_key(dup);
    } catch (...) {
      rejected = true;
    }
    CHECK(rejected);

    fs::path f1 = testdir / "f1.bin";
    std::vector<std::uint8_t> data1 = {1, 2, 3, 4, 5};
    publish_bytes(f1, data1);
    CHECK(read_bytes(f1, 10) == data1);
    std::vector<std::uint8_t> data2 = {9, 8};
    publish_bytes(f1, data2);
    CHECK(read_bytes(f1, 10) == data2);

    bool too_big = false;
    try {
      read_bytes(f1, 1);
    } catch (...) {
      too_big = true;
    }
    CHECK(too_big);

    fs::path link = testdir / "link";
    fs::create_symlink(f1, link);
    bool symlink_rejected = false;
    try {
      read_bytes(link, 10);
    } catch (...) {
      symlink_rejected = true;
    }
    CHECK(symlink_rejected);

    fs::path dirpath = testdir / "subdir";
    fs::create_directory(dirpath);
    fs::path inside = dirpath / "keep.txt";
    {
      std::ofstream(inside) << "keep";
    }
    bool overwrite_dir = false;
    try {
      publish_bytes(dirpath, data1);
    } catch (...) {
      overwrite_dir = true;
    }
    CHECK(overwrite_dir);
    CHECK(fs::is_directory(dirpath));
    CHECK(fs::is_regular_file(inside));

    std::vector<std::string> top_entries;
    for (auto &p : fs::directory_iterator(testdir)) {
      top_entries.push_back(p.path().filename().string());
    }
    CHECK(top_entries.size() == 3);
    bool found_f1 = false, found_link = false, found_subdir = false;
    for (const auto &name : top_entries) {
      if (name == "f1.bin" && fs::is_regular_file(testdir / name))
        found_f1 = true;
      if (name == "link" && fs::is_symlink(testdir / name))
        found_link = true;
      if (name == "subdir" && fs::is_directory(testdir / name))
        found_subdir = true;
    }
    CHECK(found_f1);
    CHECK(found_link);
    CHECK(found_subdir);

    return failures ? 1 : 0;
  } catch (const std::exception &e) {
    std::cerr << "Unexpected exception: " << e.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "Unknown exception\n";
    return 1;
  }
}
