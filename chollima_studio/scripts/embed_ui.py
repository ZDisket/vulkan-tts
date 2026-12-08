#!/usr/bin/env python3
"""Embed frontend/dist/index.html into src/embedded_ui.hpp."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "frontend" / "dist" / "index.html").read_bytes()
out = ROOT / "src" / "embedded_ui.hpp"

lines = [
    "#pragma once",
    "#include <cstddef>",
    "#include <cstdint>",
    "#include <string_view>",
    "namespace studio {",
    f"inline constexpr unsigned char kEmbeddedIndexHtml[{len(src)}] = {{",
]
for i in range(0, len(src), 24):
    chunk = src[i : i + 24]
    lines.append("  " + ",".join(str(b) for b in chunk) + ",")
lines.append("};")
lines.append("inline std::string_view embedded_index_html() noexcept {")
lines.append(f"  return std::string_view(reinterpret_cast<const char*>(kEmbeddedIndexHtml), {len(src)});")
lines.append("}")
lines.append("} // namespace studio")

out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Embedded {len(src)} bytes -> {out}")
