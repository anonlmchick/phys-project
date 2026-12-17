#include "planetary/artifact_io.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <openssl/evp.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace planetary::archive {

namespace {

[[noreturn]] void throw_errno(const std::string &context) {
  throw std::runtime_error(context + ": " + std::strerror(errno));
}

class Fd {
public:
  explicit Fd(int fd = -1) : fd_(fd) {}
  ~Fd() {
    if (fd_ >= 0)
      ::close(fd_);
  }
  Fd(const Fd &) = delete;
  Fd &operator=(const Fd &) = delete;
  Fd(Fd &&other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
  Fd &operator=(Fd &&other) noexcept {
    if (this != &other) {
      if (fd_ >= 0)
        ::close(fd_);
      fd_ = other.fd_;
      other.fd_ = -1;
    }
    return *this;
  }
  int get() const { return fd_; }
  int release() {
    int fd = fd_;
    fd_ = -1;
    return fd;
  }

private:
  int fd_;
};

void write_all(int fd, const std::uint8_t *data, std::size_t size, const std::string &context) {
  std::size_t written = 0;
  while (written < size) {
    ssize_t n = ::write(fd, data + written, size - written);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      throw_errno(context + " write");
    }
    if (n == 0) {
      throw std::runtime_error(context + " short write");
    }
    written += static_cast<std::size_t>(n);
  }
}

void fsync_fd(int fd, const std::string &context) {
  while (::fsync(fd) != 0) {
    if (errno == EINTR)
      continue;
    throw_errno(context + " fsync");
  }
}

void fsync_dir(const std::filesystem::path &dir, const std::string &context) {
  Fd fd(::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (fd.get() < 0)
    throw_errno(context + " open directory");
  fsync_fd(fd.get(), context);
}

std::string make_temp_path(const std::filesystem::path &dir, Fd &fd) {
  std::string pattern = (dir / ".artifact_io_XXXXXX").string();
  std::vector<char> buf(pattern.begin(), pattern.end());
  buf.push_back('\0');
  int tmp_fd = ::mkostemp(buf.data(), O_CLOEXEC);
  if (tmp_fd < 0)
    throw_errno("mkostemp");
  fd = Fd(tmp_fd);
  return std::string(buf.data());
}

std::string to_hex(const unsigned char *data, unsigned int len) {
  static constexpr char hex_chars[] = "0123456789abcdef";
  std::string result;
  result.reserve(len * 2);
  for (unsigned int i = 0; i < len; ++i) {
    result.push_back(hex_chars[data[i] >> 4]);
    result.push_back(hex_chars[data[i] & 0x0F]);
  }
  return result;
}

}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path &path, std::size_t max_size) {
  Fd fd(::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
  if (fd.get() < 0)
    throw_errno("open " + path.string());

  struct stat st;
  if (::fstat(fd.get(), &st) != 0)
    throw_errno("fstat " + path.string());
  if (!S_ISREG(st.st_mode)) {
    throw std::runtime_error("not a regular file: " + path.string());
  }
  if (st.st_size < 0) {
    throw std::runtime_error("negative file size: " + path.string());
  }
  if (static_cast<std::uint64_t>(st.st_size) > max_size) {
    throw std::runtime_error("file exceeds max_size: " + path.string());
  }

  std::vector<std::uint8_t> buffer(static_cast<std::size_t>(st.st_size));
  std::size_t total = 0;
  while (total < buffer.size()) {
    ssize_t n = ::read(fd.get(), buffer.data() + total, buffer.size() - total);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      throw_errno("read " + path.string());
    }
    if (n == 0) {
      throw std::runtime_error("short read: " + path.string());
    }
    total += static_cast<std::size_t>(n);
  }

  std::array<std::uint8_t, 1> extra;
  ssize_t n;
  do {
    n = ::read(fd.get(), extra.data(), 1);
  } while (n < 0 && errno == EINTR);
  if (n != 0) {
    throw std::runtime_error("file size changed during read: " + path.string());
  }

  return buffer;
}

void publish_bytes(const std::filesystem::path &path, std::span<const std::uint8_t> data) {
  auto dir = path.parent_path();
  if (dir.empty())
    dir = ".";
  if (!std::filesystem::is_directory(dir)) {
    throw std::runtime_error("not a directory: " + dir.string());
  }

  Fd fd;
  std::string tmp_path = make_temp_path(dir, fd);

  try {
    write_all(fd.get(), data.data(), data.size(), "publish temp");
    fsync_fd(fd.get(), "publish temp");
    fd = Fd();

    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
      throw_errno("rename " + tmp_path + " -> " + path.string());
    }

    tmp_path.clear();
    fsync_dir(dir, "publish directory");
  } catch (...) {
    if (!tmp_path.empty())
      ::unlink(tmp_path.c_str());
    throw;
  }
}

std::string sha256(std::span<const std::uint8_t> data) {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!ctx)
    throw std::runtime_error("EVP_MD_CTX_new failed");

  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int digest_len = 0;

  if (EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
    throw std::runtime_error("EVP_DigestInit_ex failed");
  }
  if (!data.empty()) {
    if (EVP_DigestUpdate(ctx.get(), data.data(), data.size()) != 1) {
      throw std::runtime_error("EVP_DigestUpdate failed");
    }
  }
  if (EVP_DigestFinal_ex(ctx.get(), digest, &digest_len) != 1) {
    throw std::runtime_error("EVP_DigestFinal_ex failed");
  }
  if (digest_len != 32) {
    throw std::runtime_error("unexpected SHA-256 digest length");
  }

  return to_hex(digest, digest_len);
}

std::string physics_key(std::span<const std::pair<std::string, std::string>> fields) {
  std::vector<std::pair<std::string, std::string>> sorted(fields.begin(), fields.end());

  std::sort(sorted.begin(), sorted.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

  for (std::size_t i = 0; i < sorted.size(); ++i) {
    if (sorted[i].first.empty()) {
      throw std::runtime_error("empty field name in physics_key");
    }
    if (i > 0 && sorted[i].first == sorted[i - 1].first) {
      throw std::runtime_error("duplicate field name: " + sorted[i].first);
    }
  }

  const std::string domain_separator = "planetary::archive::physics_key::v1";

  std::vector<std::uint8_t> encoding;
  auto append_str = [&](const std::string &s) {
    std::uint64_t len = s.size();
    for (int i = 0; i < 8; ++i) {
      encoding.push_back(static_cast<std::uint8_t>((len >> (i * 8)) & 0xFF));
    }
    encoding.insert(encoding.end(), s.begin(), s.end());
  };

  append_str(domain_separator);
  for (const auto &[name, value] : sorted) {
    append_str(name);
    append_str(value);
  }

  return sha256(encoding);
}

}
