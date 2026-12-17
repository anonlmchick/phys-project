#pragma once
#include <cstdint>
#include <array>
#include <string_view>
#include "planetary/eos.hpp"

namespace planetary {

enum class MaterialId : std::uint32_t {
  iron = 1,
  olivine = 2,
  basalt = 3,
  water = 4,
  ice = 5,
  granite = 6
};

struct MaterialRecord {
  MaterialId id;
  std::string_view name;
  eos::Tillotson eos;
};

constexpr std::string_view baseline_material_table_version = "1.0.0";

constexpr std::array<MaterialRecord, 6> baseline_materials = {
    {{MaterialId::iron,
      "iron",
      {7860.0, 0.5, 1.5, 5.0, 5.0, 9.5e6, 1.42e6, 8.45e6, 1.28e11, 1.05e11, 0.0}},
     {MaterialId::olivine,
      "olivine",
      {3500.0, 0.5, 1.4, 5.0, 5.0, 5.5e8, 4.5e6, 1.5e7, 1.31e11, 4.9e10, 0.0}},
     {MaterialId::basalt,
      "basalt",
      {2700.0, 0.5, 1.5, 5.0, 5.0, 4.87e8, 4.72e6, 1.82e7, 2.67e10, 2.67e10, 0.0}},
     {MaterialId::water,
      "water",
      {1000.0, 0.5, 0.9, 5.0, 5.0, 2.0e6, 4.0e5, 2.0e6, 2.0e10, 1.0e10, 0.0}},
     {MaterialId::ice,
      "ice",
      {917.0, 0.3, 0.1, 5.0, 10.0, 1.0e7, 7.73e5, 3.04e6, 9.47e9, 9.47e9, 0.0}},
     {MaterialId::granite,
      "granite",
      {2700.0, 0.5, 1.3, 5.0, 5.0, 1.6e7, 3.5e6, 1.8e7, 1.8e10, 1.8e10, 0.0}}}};

constexpr const MaterialRecord *find_material(MaterialId id) {
  for (const auto &mat : baseline_materials) {
    if (mat.id == id) {
      return &mat;
    }
  }
  return nullptr;
}

}
