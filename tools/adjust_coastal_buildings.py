"""Remove starting coastal buildings from states that lost sea access."""
import re

from build_map import GAME, OUT, blocks, read, write

STATE_HISTORY = r'^\s*"?s:(STATE_\w+)"?\s*=\s*\{'
COASTAL = re.compile(r'\bbuilding\s*=\s*"?building_(?:port|shipyard|military_shipyard|naval_fortification|fishing_wharf|whaling_station)"?\b')


def remove_coastal_buildings(body):
    for match in reversed(list(re.finditer(r"(?m)^[ \t]*create_building\s*=\s*\{", body))):
        depth = 1
        for brace in re.finditer(r"[{}]", body[match.end():]):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                end = match.end() + brace.end()
                if COASTAL.search(body, match.end(), end):
                    body = body[:match.start()] + body[end:].removeprefix("\n")
                break
    return body


def main():
    inland = set()
    for file in (OUT / "state_regions").glob("*.txt"):
        for state, body in blocks(file.read_text(encoding="utf-8-sig"), r"^(STATE_\w+)\s*=\s*\{"):
            if not re.search(r"(?m)^\s*naval_exit_id\s*=", body):
                inland.add(state)

    changes = 0
    for file in sorted((GAME / "common/history/buildings").glob("*.txt")):
        path = file.relative_to(GAME)
        source = read(path)
        parts = blocks(source, STATE_HISTORY)
        if not parts:
            continue
        prefix = source[:source.index(parts[0][1])]
        result = prefix + "".join(remove_coastal_buildings(body) if state in inland else body for state, body in parts)
        if result != source:
            write(path, result)
            changes += 1
    print(f"Adjusted coastal starting buildings in {changes} history files.")


if __name__ == "__main__":
    main()
