#include "planetary/archive.hpp"
#include "planetary/manifest.hpp"
#include "planetary/run_view.hpp"

#ifdef PLANETARY_HAS_CUDA
#include <ostream>
namespace planetary {
void print_device(std::ostream &);
}
#endif

#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <locale>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using namespace planetary::archive;

namespace {

void print_help() {
  std::cout << "planetary - CLI archive inspection and frame export\n\n"
            << "Usage:\n"
            << "  planetary --help\n"
            << "  planetary inspect <run-dir> [--json]\n"
            << "  planetary device\n"
            << "  planetary replay <run-dir> --frame <index>\n\n"
            << "Commands:\n"
            << "  inspect   Verify run archive and display manifest summary.\n"
            << "  device    Print CUDA device properties and driver/runtime versions.\n"
            << "  replay    Export a single saved frame as CSV to stdout.\n"
            << "            This is CLI-only archive extraction; no solver,\n"
            << "            rendering, interpolation, or GUI involved.\n\n"
            << "Options:\n"
            << "  --json    Output machine-readable JSON manifest (inspect only).\n"
            << "  --frame N Zero-based unsigned frame index (replay only).\n";
}

void print_manifest_summary(const Manifest &m) {
  std::cout << "run_id: " << m.run_id << '\n'
            << "physics_key: " << m.physics_key << '\n'
            << "frame count: " << m.frames.size() << '\n'
            << "coverage: " << (m.last_time - m.first_time) << " seconds\n"
            << "precision: " << m.precision << '\n'
            << "device: " << m.device << '\n';
}

void print_frame_csv(const Frame &frame, bool attributes) {
  std::cout.imbue(std::locale::classic());
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  std::cout << "id,x_m,y_m,z_m,active";
  if (attributes) {
    std::cout << ",step,time_s,body,material,layer,mass_kg,rho_kg_m3,h_m,u_j_kg,speed_m_s";
  }
  std::cout << "\n";
  for (const auto &p : frame.particles) {
    std::cout << p.id << ',' << p.x[0] << ',' << p.x[1] << ',' << p.x[2] << ','
              << (p.active ? "true" : "false");
    if (attributes) {
      double speed = std::hypot(p.v[0], p.v[1], p.v[2]);
      std::cout << ',' << frame.step << ',' << frame.time << ',' << p.body << ',' << p.material
                << ',' << p.layer << ',' << p.mass << ',' << p.rho << ',' << p.h << ',' << p.u
                << ',' << speed;
    }
    std::cout << '\n';
  }
}

std::uint64_t parse_frame_index(const char *str) {
  std::uint64_t index = 0;
  auto [ptr, ec] = std::from_chars(str, str + std::strlen(str), index);
  if (ec != std::errc() || ptr != str + std::strlen(str)) {
    throw std::invalid_argument("invalid frame index");
  }
  return index;
}

int run_device() {
#ifdef PLANETARY_HAS_CUDA
  planetary::print_device(std::cout);
  return 0;
#else
  throw std::runtime_error("CUDA support is disabled at compile time");
#endif
}

int run_inspect(int argc, char *argv[]) {
  if (argc != 2 && argc != 3) {
    throw std::invalid_argument("inspect expects: <run-dir> [--json]");
  }

  fs::path dir = argv[1];
  bool json_output = false;
  if (argc == 3) {
    if (std::string_view(argv[2]) == "--json") {
      json_output = true;
    } else {
      throw std::invalid_argument("expected --json");
    }
  }

  Manifest manifest = verify_run(dir);

  if (json_output) {
    auto bytes = encode_manifest(manifest);
    std::cout.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  } else {
    print_manifest_summary(manifest);
  }

  return 0;
}

int run_replay(int argc, char *argv[]) {
  bool attributes = false;
  int eff_argc = argc;
  if (argc >= 1 && std::string_view(argv[argc - 1]) == "--attributes") {
    attributes = true;
    eff_argc = argc - 1;
  }
  if (eff_argc != 4) {
    throw std::invalid_argument("replay expects: <run-dir> --frame <index> [--attributes]");
  }

  fs::path dir = argv[1];
  if (std::string_view(argv[2]) != "--frame") {
    throw std::invalid_argument("expected --frame");
  }

  std::uint64_t frame_index = parse_frame_index(argv[3]);

  Manifest manifest = verify_run(dir);

  if (frame_index >= manifest.frames.size()) {
    throw std::runtime_error("frame index out of range");
  }

  Frame frame = load_verified_frame(dir, manifest.frames[frame_index]);
  print_frame_csv(frame, attributes);

  return 0;
}

}

int main(int argc, char *argv[]) {
  try {
    if (argc < 2) {
      throw std::invalid_argument("missing command");
    }

    std::string_view cmd = argv[1];

    if (cmd == "--help" || cmd == "-h") {
      if (argc != 2) {
        throw std::invalid_argument("--help takes no arguments");
      }
      print_help();
      return 0;
    }

    if (cmd == "device") {
      if (argc != 2) {
        throw std::invalid_argument("device takes no arguments");
      }
      return run_device();
    }

    if (cmd == "inspect") {
      return run_inspect(argc - 1, argv + 1);
    }

    if (cmd == "replay") {
      return run_replay(argc - 1, argv + 1);
    }

    throw std::invalid_argument("unknown command: " + std::string(cmd));

  } catch (const std::invalid_argument &e) {
    std::cerr << "error: " << e.what() << '\n';
    print_help();
    return 2;
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
