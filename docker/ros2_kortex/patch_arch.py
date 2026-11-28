"""Let ros2_kortex (its jazzy and main branches) build on arm64 (aarch64) Linux.

As released, two CMake files fetch Kinova's prebuilt C++ Kortex library for Linux
x86-64 only and stop on any other processor:

    kortex_api/CMakeLists.txt      API 2.8.0, linux_x86-64_gcc_5.4.zip (headers)
    kortex_driver/CMakeLists.txt   API 2.5.0, linux_x86-64_x86_gcc.zip (the library linked)

Kinova publishes an arm64 build of 2.8.0 (linux_aarch64_gcc_7.4.zip; 2.5.0 has
none), so on aarch64 both files take that one, which also makes headers and
library the same version. On x86-64 nothing changes.

    python3 patch_arch.py <path to ros2_kortex>

Fails loudly if a file no longer looks as expected (upstream changed). The choice is
made before project(), where CMake has not set the processor variables yet, so it asks
the host (cmake_host_system_information): for native builds, not cross-compiling.
"""

import re
import sys
from pathlib import Path

AARCH64_URL = ("https://artifactory.kinovaapps.com/artifactory/generic-public/"
               "kortex/API/2.8.0/linux_aarch64_gcc_7.4.zip")
AARCH64_MD5 = "5c0998d099310f0cf7f9a4039cf1cafd"   # checked 2026-11-13

DECLARE = re.compile(r"(FetchContent_Declare\(\s*kinova_binary_api\s*\n\s*)URL (\S+)\s*\n\s*URL_HASH MD5=(\w+)")
CHECK = 'if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")'


def patch(path: Path) -> None:
    text = path.read_text()
    if "KORTEX_API_URL" in text:
        print(f"{path}: already patched")
        return
    m = DECLARE.search(text)
    if not m or text.count(CHECK) != 1 or text.count("include(FetchContent)") != 1:
        sys.exit(f"{path}: not the layout this patch expects; upstream changed")
    x86_url, x86_md5 = m.group(2), m.group(3)
    text = DECLARE.sub(lambda m: m.group(1) + "URL ${KORTEX_API_URL}\n  URL_HASH MD5=${KORTEX_API_MD5}",
                       text, count=1)
    choose = ("include(FetchContent)\n"
              "# Patched (gen3/docker/ros2_kortex/patch_arch.py): Kinova's arm64 build on aarch64.\n"
              # before project() both CMAKE_SYSTEM_PROCESSOR and
              # CMAKE_HOST_SYSTEM_PROCESSOR are still empty; this query is not
              # (checked in ros:jazzy, CMake 3.28, and ros:lyrical, CMake 4.2). A native build: host = target.
              "cmake_host_system_information(RESULT KORTEX_HOST_PLATFORM QUERY OS_PLATFORM)\n"
              'if(KORTEX_HOST_PLATFORM MATCHES "^(aarch64|arm64)$")\n'
              f"  set(KORTEX_API_URL {AARCH64_URL})\n"
              f"  set(KORTEX_API_MD5 {AARCH64_MD5})\n"
              "else()\n"
              f"  set(KORTEX_API_URL {x86_url})\n"
              f"  set(KORTEX_API_MD5 {x86_md5})\n"
              "endif()")
    text = text.replace("include(FetchContent)", choose, 1)
    text = text.replace(CHECK, 'if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND '
                               'CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|aarch64)$")', 1)
    path.write_text(text)
    print(f"{path}: patched (x86-64 keeps {x86_url.rsplit('/', 2)[-2]}/{x86_url.rsplit('/', 1)[-1]})")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for package in ("kortex_api", "kortex_driver"):
        patch(root / package / "CMakeLists.txt")
