cmake_minimum_required(VERSION 3.25)
project(planetary LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(PLANETARY_ENABLE_CUDA "Build GPU solvers" ON)
include(CTest)

if(PLANETARY_ENABLE_CUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

function(planetary_test target name source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/include)
    if(ARGN)
        target_link_libraries(${target} PRIVATE ${ARGN})
    endif()
    add_test(NAME ${name} COMMAND ${target})
endfunction()

add_subdirectory(archive)

add_library(planetary_prem STATIC
    src/prem.cpp
    src/earth_seed.cpp
    src/love_reference.cpp
    src/dipole.cpp
    src/eos_fit.cpp
)
target_include_directories(planetary_prem PUBLIC include)

add_library(planetary_impact STATIC
    src/impact_orbit.cpp
    src/theia.cpp
    src/impact_seed.cpp
    src/rotating_seed.cpp
)
target_link_libraries(planetary_impact PUBLIC planetary_prem)

add_executable(planetary src/main.cpp)
target_link_libraries(planetary PRIVATE planetary_archive)
add_executable(planetary_impact_calibrate src/impact_calibrate.cpp)
target_link_libraries(planetary_impact_calibrate PRIVATE planetary_impact)

if(BUILD_TESTING)
    planetary_test(test_prem prem.reference tests/prem.cpp planetary_prem)
    planetary_test(test_earth_seed prem.seed tests/earth_seed.cpp planetary_prem)
    planetary_test(test_love_reference prem.love_reference tests/love_reference.cpp planetary_prem)
    planetary_test(test_dipole magnetism.earth_calibration tests/dipole.cpp planetary_prem)
    planetary_test(test_materials eos.materials tests/materials.cpp)
    planetary_test(test_eos_fit eos.calibration tests/eos_fit.cpp planetary_prem)
    planetary_test(test_eos_fit_stable eos.calibration_stable tests/eos_fit_stable.cpp planetary_prem)
    planetary_test(test_impact_orbit impact.orbit tests/impact_orbit.cpp planetary_impact)
    planetary_test(test_Theia_profile impact.theia_profile tests/theia.cpp planetary_impact)
    planetary_test(test_impact_seed impact.seed tests/impact_seed.cpp planetary_impact)
    set(seed_dir "${CMAKE_CURRENT_SOURCE_DIR}/prem/rotating")
    foreach(size IN ITEMS 10000 20000)
        add_test(NAME impact.crust_${size} COMMAND test_impact_seed "${seed_dir}/earth-${size}.txt" ${size})
    endforeach()
endif()

if(NOT PLANETARY_ENABLE_CUDA)
    return()
endif()

add_library(planetary_gravity STATIC src/gravity.cu src/gravity_tree.cu src/orbit.cu)
target_include_directories(planetary_gravity PUBLIC include)
add_library(planetary_density STATIC src/density.cu)
target_include_directories(planetary_density PUBLIC include)
add_library(planetary_hydro STATIC
    src/hydro.cu
    src/hydro_step.cu
    src/hydro_simulation.cu
    src/relaxation.cu
    src/fof.cu
    src/balance.cu
    src/timestep.cu
)
target_link_libraries(planetary_hydro PUBLIC planetary_density planetary_gravity)

target_sources(planetary PRIVATE src/device_command.cu)
target_compile_definitions(planetary PRIVATE PLANETARY_HAS_CUDA=1)
target_link_libraries(planetary PRIVATE planetary_gravity)

function(impact_program name)
    add_executable(planetary_impact_${name} src/impact_${name}.cu)
    target_link_libraries(planetary_impact_${name} PRIVATE ${ARGN})
endfunction()

impact_program(series planetary_archive planetary_impact planetary_hydro)
impact_program(run planetary_archive planetary_impact planetary_hydro)
impact_program(balance planetary_hydro planetary_archive)
impact_program(fragments planetary_hydro planetary_archive)
impact_program(matter planetary_archive planetary_prem planetary_gravity)
impact_program(relax planetary_hydro planetary_impact)
impact_program(preflight planetary_impact planetary_hydro)

if(BUILD_TESTING)
    planetary_test(test_gravity gravity.cuda tests/gravity.cu planetary_gravity)
    planetary_test(test_gravity_tree gravity.tree tests/gravity_tree.cu planetary_gravity)
    planetary_test(test_orbit orbit.restart tests/orbit.cu planetary_gravity planetary_archive)
    planetary_test(test_sph_kernel sph.kernel tests/sph_kernel.cu)
    planetary_test(test_sph_pair sph.pair tests/sph_pair.cu)
    planetary_test(test_eos sph.eos tests/eos.cu)
    planetary_test(test_density sph.density tests/density.cu planetary_density)
    planetary_test(test_hydro_simulation sph.simulation tests/hydro_simulation.cu planetary_hydro)
    planetary_test(sph.timestep sph.timestep tests/timestep.cu planetary_hydro)
    foreach(name IN ITEMS hydro hydro_step relaxation fof balance pair_graph)
        planetary_test(test_${name} sph.${name} tests/${name}.cu planetary_hydro)
    endforeach()
    set_tests_properties(sph.fof PROPERTIES FAIL_REGULAR_EXPRESSION "FAIL")
    set_tests_properties(sph.simulation PROPERTIES LABELS sph TIMEOUT 60)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        set(relax $<TARGET_FILE:planetary_impact_relax>)
        set(tests "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        add_test(NAME earth.t2_pulse COMMAND Python3::Interpreter "${tests}/t2_earth.py" ${relax})
        add_test(NAME earth.t2_spin COMMAND Python3::Interpreter "${tests}/t2_spin.py" ${relax} "${seed_dir}/earth-1440.txt")
        add_test(NAME earth.shell_seed COMMAND Python3::Interpreter "${tests}/shell_seed.py" "${seed_dir}")
        add_test(NAME impact.isolated_theia COMMAND Python3::Interpreter "${tests}/isolated_theia.py" ${relax} "${seed_dir}/theia-2000.txt")
    endif()
endif()
