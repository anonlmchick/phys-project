find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(json-c CONFIG REQUIRED)

add_library(planetary_archive STATIC
    src/archive.cpp
    src/artifact_io.cpp
    src/manifest.cpp
    src/run_view.cpp
    src/run_writer.cpp
    src/run_catalog.cpp
)
target_include_directories(planetary_archive PUBLIC include)
target_link_libraries(planetary_archive PUBLIC OpenSSL::Crypto json-c::json-c)

if(BUILD_TESTING)
    planetary_test(archive_test archive.snapshot tests/archive.cpp planetary_archive)
    planetary_test(archive_io_test archive.io tests/artifact_io.cpp planetary_archive)
    planetary_test(archive_manifest_test archive.manifest tests/manifest.cpp planetary_archive)
    planetary_test(archive_run_view_test archive.verify_run tests/run_view.cpp planetary_archive)
    planetary_test(archive_catalog_test archive.catalog tests/run_catalog.cpp planetary_archive)
endif()
