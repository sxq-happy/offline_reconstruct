"""Add explicit Windows type/header declarations to a local upstream BTC checkout.

Upstream BTC source is intentionally not redistributed by this repository.
Run after obtaining it separately under _deps/btc_descriptor.
"""
from pathlib import Path


def prepare(header: Path) -> bool:
    source = header.read_text(encoding="utf-8")
    updated = source
    for include in ("chrono", "cstdint"):
        declaration = f"#include <{include}>"
        if declaration not in updated:
            updated = updated.replace("#define BTC_H", f"#define BTC_H\n{declaration}", 1)
    aliases = []
    if "using uint = unsigned int;" not in updated:
        aliases.append("using uint = unsigned int;")
    if "using int64 = std::int64_t;" not in updated:
        aliases.append("using int64 = std::int64_t;")
    if aliases:
        if "#define HASH_P" not in updated:
            raise ValueError("Unrecognized BTC header; review upstream compatibility")
        updated = updated.replace("#define HASH_P", "\n".join(aliases) + "\n\n#define HASH_P", 1)
    if updated != source:
        header.write_text(updated, encoding="utf-8")
        return True
    return False


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "_deps/btc_descriptor/include/btc.h"
    print("BTC declarations updated" if prepare(target) else "BTC declarations already present")
