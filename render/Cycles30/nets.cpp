#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <array>
#include <memory>
#include <cstdint>
using namespace std;
namespace {
constexpr int B = 8;
constexpr float dx = .0207f;
struct Cell {
  float d = 0, b = 0, fe = 0, u = 0, lay = 0, grain = 0;
  int v = -1;
};
struct Tile {
  int x, y, z;
  Cell a[512];
};
struct Field {
  vector<unique_ptr<Tile>> tiles;
  Tile *map[128 * 128 * 48] = {};
  static int offset(int x, int y, int z) { return x + 128 * y + 16384 * z; }
  Tile *add(int x, int y, int z) {
    auto &p = map[offset(x, y, z)];
    if (!p) {
      tiles.emplace_back(make_unique<Tile>());
      p = tiles.back().get();
      p->x = x * B;
      p->y = y * B;
      p->z = z * B;
    }
    return p;
  }
  Cell &at(int x, int y, int z) {
    static Cell empty;
    auto p = map[offset(x >> 3, y >> 3, z >> 3)];
    return p ? p->a[(x & 7) + 8 * (y & 7) + 64 * (z & 7)] : empty;
  }
};
struct Particle {
  float x, y, z, vx, vy, vz, u, rho;
};
struct Const {
  float mass, b, fe, layer, grain;
};
struct Vert {
  float x, y, z, b, fe, u, layer, grain, section, density;
};
struct Face {
  int a, b, c;
};
constexpr int X0 = 590, Y0 = 590, Z0 = 190;
constexpr int of[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
                          {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
float smooth(float a, float b, float t) {
  float v = clamp((t - a) / (b - a), 0.f, 1.f);
  return v * v * (3 - 2 * v);
}
}

extern "C" int nets(const Particle *p, const Const *pc, int n, float time, int cut, Vert *verts,
                    Face *faces, int *nf, float *density) {
  auto fs = make_unique<Field>();
  auto &f = *fs;
  float early = 1 - smooth(2850, 3530, time), late = smooth(4500, 12600, time);
  float level = 1115 + early * 412 + late * 102;
  for (int i = 0; i < n; i++) {
    const auto &a = p[i];
    const auto &w = pc[i];
    float r2 = a.x * a.x + a.y * a.y + a.z * a.z;
    if (a.rho < 190 || a.x < -9.8f || a.x > 6.6f || a.y < -9.8f || a.y > 6.6f || fabs(a.z) > 2.4f ||
        (cut && a.z > .38))
      continue;
    float outer = smooth(1.4, 2.2, sqrt(r2)) * smooth(4820, 9200, time);
    float rad = .223f + early * (.097f - .05f * w.b) + late * .053f;
    rad += (.165f - rad) * outer;
    float inv = dx * dx / (rad * rad), len = rad / dx;
    float weight = w.mass * 1.56668147f / (rad * rad * rad);
    float px = a.x / dx + X0, py = a.y / dx + Y0, pz = a.z / dx + Z0;
    int lx = int(px - len), hx = int(px + len), ly = int(py - len), hy = int(py + len),
        lz = int(pz - len), hz = int(pz + len);
    for (int z = lz; z <= hz; ++z) {
      float zz = 1.f - (z - pz) * (z - pz) * inv;
      if (zz <= 0)
        continue;
      for (int y = ly; y <= hy; y++) {
        float yy = zz - (y - py) * (y - py) * inv;
        if (yy <= 0)
          continue;
        float rx = sqrtf(yy / inv);
        int x1 = int(px - rx) + 1, x2 = int(px + rx);
        for (int j = x1 >> 3; j <= x2 >> 3; j++) {
          auto *tile = f.add(j, y >> 3, z >> 3)->a + 8 * (y & 7) + 64 * (z & 7);
          int xa = max(x1, j * 8), xb = min(x2, j * 8 + 7);
          for (int x = xa; x <= xb; x++) {
            float q = yy - (x - px) * (x - px) * inv;
            float h = q * q * q * weight;
            Cell &c = tile[x & 7];
            c.d += h;
            c.b += h * w.b;
            c.fe += h * w.fe;
            c.u += h * max(a.u, 0.f);
            c.lay += h * w.layer;
            c.grain += h * w.grain;
          }
        }
      }
    }
  }
  int nv = 0, nt = 0;
  vector<array<int, 4>> todo;
  for (auto &tp : f.tiles) {
    const auto &tile = *tp;
    for (int k = 0; k < 512; k++) {
      int z = tile.z + (k >> 6);
      if (cut && z > Z0)
        break;
      int x = tile.x + (k & 7), y = tile.y + ((k >> 3) & 7);
      const Cell *cell[8];
      float q[8];
      int mask = 0;
      for (int c = 0; c < 8; c++) {
        const auto &o = of[c];
        const auto &a = f.at(x + o[0], y + o[1], z + o[2]);
        cell[c] = &a;
        q[c] = (cut && z + o[2] > Z0) ? -max(a.d - level, 1.f) : a.d - level;
        if (q[c] > 0)
          mask |= 1 << c;
      }
      if (mask == 0 || mask == 255)
        continue;
      float s = 0, xx = 0, yy = 0, zz = 0;
      int bits = 0;
      for (int c = 0; c < 7; c++)
        for (int e = 1; e <= 4; e *= 2) {
          if (c & e)
            continue;
          int d = c | e;
          if ((q[c] > 0) == (q[d] > 0))
            continue;
          float r = q[c] / (q[c] - q[d]);
          s++;
          xx += of[c][0] + (e == 1 ? r : 0);
          yy += of[c][1] + (e == 2 ? r : 0);
          zz += of[c][2] + (e == 4 ? r : 0);
          if (c == 0)
            bits |= e;
        }
      xx /= s;
      yy /= s;
      zz /= s;
      float den = 0, b = 0, fe = 0, u = 0, lay = 0, grain = 0;
      for (int c = 0; c < 8; c++) {
        float t = (c & 1 ? xx : 1 - xx) * (c & 2 ? yy : 1 - yy) * (c & 4 ? zz : 1 - zz);
        auto &a = *cell[c];
        den += a.d * t;
        b += a.b * t;
        fe += a.fe * t;
        u += a.u * t;
        lay += a.lay * t;
        grain += a.grain * t;
      }
      if (nv >= 230000)
        return -1;
      verts[nv] = {(x - X0 + xx) * dx,
                   (y - Y0 + yy) * dx,
                   (z - Z0 + zz) * dx,
                   b / den,
                   fe / den,
                   u / den,
                   lay / den,
                   grain / den,
                   (float)(cut && z == Z0),
                   den};
      tp->a[k].v = nv++;
      if (bits)
        todo.push_back({x, y, z, bits + (mask & 1) * 8});
    }
  }
  auto face = [&](int a, int b, int c, int d, int side) {
    if (min(min(a, b), min(c, d)) < 0 || nt >= 459998)
      return;
    if (!side)
      swap(b, d);
    faces[nt++] = {a, b, c};
    faces[nt++] = {a, c, d};
  };
  for (auto r : todo) {
    int x = r[0], y = r[1], z = r[2], h = r[3], a = f.at(x, y, z).v;
    int b = f.at(x - 1, y, z).v, c = f.at(x, y - 1, z).v, d = f.at(x, y, z - 1).v;
    if (h & 1)
      face(a, c, f.at(x, y - 1, z - 1).v, d, h & 8);
    if (h & 2)
      face(a, d, f.at(x - 1, y, z - 1).v, b, h & 8);
    if (h & 4)
      face(a, b, f.at(x - 1, y - 1, z).v, c, h & 8);
  }
  for (int i = 0; i < n; i++) {
    float x = p[i].x / dx + X0, y = p[i].y / dx + Y0, z = p[i].z / dx + Z0;
    if (x < 1 || x >= 1022 || y < 1 || y >= 1022 || z < 1 || z >= 382) {
      density[i] = 0;
      continue;
    }
    float a = x - int(x), b = y - int(y), c = z - int(z), d = 0;
    for (int k = 0; k < 8; k++)
      d += f.at(int(x) + of[k][0], int(y) + of[k][1], int(z) + of[k][2]).d * (k & 1 ? a : 1 - a) *
           (k & 2 ? b : 1 - b) * (k & 4 ? c : 1 - c);
    density[i] = d / level;
  }
  *nf = nt;
  return nv;
}
