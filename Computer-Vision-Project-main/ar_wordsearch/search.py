from dataclasses import dataclass, field

from .reader import read_grid, rotate_index

DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
LOW_SCORE, CLOSE = 0.80, 0.08


@dataclass
class Match:
    word: str
    found: bool = False
    doubtful: bool = False
    start: tuple = None
    direction: tuple = None
    cells: list = field(default_factory=list)
    paths: list = field(default_factory=list)    # B2: كل المسارات الممكنة
    index: int = 0                              # المسار المعروض حاليا


def load_words(path):
    with open(path, encoding="utf-8-sig") as f:
        return [w.strip().upper() for w in f if w.strip()]


def lines(n_rows, n_cols, length):
    for r in range(n_rows):
        for c in range(n_cols):
            for dr, dc in DIRS:
                er, ec = r + (length - 1) * dr, c + (length - 1) * dc
                if 0 <= er < n_rows and 0 <= ec < n_cols:
                    yield (dr, dc), [(r + i * dr, c + i * dc) for i in range(length)]


def is_uncertain(cands):
    return cands[0][1] < LOW_SCORE or (len(cands) > 1 and cands[0][1] - cands[1][1] < CLOSE)


def find(cands, word, max_errors=0):
    best = None
    for direction, cells in lines(len(cands), len(cands[0]), len(word)):
        errors, total = 0, 0.0
        for (r, c), ch in zip(cells, word):
            options = cands[r][c]
            if options[0][0] == ch:
                total += options[0][1]
                continue
            score = dict(options).get(ch)
            if score is None or not is_uncertain(options) or options[0][1] - score > 0.12:
                break
            errors += 1
            total += score
            if errors > max_errors:
                break
        else:
            key = (errors, -total)
            if best is None or key < best[0]:
                best = (key, direction, cells)
    if best is None:
        return Match(word)
    (errors, _), direction, cells = best
    return Match(word, True, errors > 0, cells[0], direction, cells)


def solve(cands, words, mode="line"):
    if mode == "free":
        from .freepath import solve_free
        return solve_free(cands, words)
    results = [find(cands, w) for w in words]
    for i, m in enumerate(results):
        if not m.found:                 
            results[i] = find(cands, m.word, 1 if len(m.word) < 6 else 2)
    return results


def solve_grid(grid, words, mode="line"):
    best = None
    for turns in range(4):
        cands = read_grid(grid, turns)
        results = solve(cands, words, mode)
        exact = sum(m.found and not m.doubtful for m in results)
        total = sum(m.found for m in results)
        conf = sum(c[0][1] for row in cands for c in row)
        key = (exact, total, conf)
        if best is None or key > best[0]:
            best = (key, turns, cands, results)
    _, turns, cands, results = best
    return turns, cands, results


def to_grid_cell(cell, n, turns):
    return rotate_index(*cell, n, -turns)
