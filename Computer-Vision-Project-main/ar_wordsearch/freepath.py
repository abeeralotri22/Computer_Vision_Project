"""B2: كلمات بمسار حر (أسلوب «وصلة»): كل حرف تال هو أي خلية من الجيران الثمانية للسابق، دون تكرار خلية.

Backtracking يمد المسار حرفا بحرف، و Trie لكل كلمات القائمة يقطع المسار فور ألا تبدأ به أي كلمة.
نفس منطق التسامح في search.py: يُسمح باستبدال حرف في خلية غير مؤكدة بأحد مرشحيها (حتى خطأين).
"""
from collections import defaultdict

from .search import Match, is_uncertain

NEIGHBORS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
MAX_NODES = 8_000            # حد أمان (~30ms): أكثر من 50 ضعف ما تحتاجه شبكة عادية، ويمنع الانفجار بحروف مكررة
SUBSTITUTE_GAP = 0.12


class Trie:
    def __init__(self, words):
        self.children, self.word = [{}], [None]
        for word in words:
            node = 0
            for ch in word:
                nxt = self.children[node].get(ch)
                if nxt is None:
                    self.children.append({})
                    self.word.append(None)
                    nxt = self.children[node][ch] = len(self.children) - 1
                node = nxt
            self.word[node] = word


def letter_options(cands):
    """{حرف: (كلفة، score)}: المرشح الأول مجانا، والبدائل (بخطأ واحد) فقط في الخلايا غير المؤكدة."""
    options = {cands[0][0]: (0, cands[0][1])}
    if is_uncertain(cands):
        for letter, score in cands[1:]:
            if cands[0][1] - score <= SUBSTITUTE_GAP:
                options[letter] = (1, score)
    return options


def allowed_errors(word):
    return 1 if len(word) < 6 else 2


def turns(path):
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    return sum(s != t for s, t in zip(steps, steps[1:]))


def search(cands, words, max_errors, max_nodes=MAX_NODES):
    """كل مسارات الكلمات: {word: [(errors, turns, -score, path)]} و flag إن قُطع البحث."""
    rows, cols = len(cands), len(cands[0])
    options = [[letter_options(cell) for cell in row] for row in cands]
    trie = Trie(words)
    hits, state = defaultdict(list), {"nodes": 0, "cut": False}
    used = [[False] * cols for _ in range(rows)]

    def extend(r, c, node, errors, score, path):
        state["nodes"] += 1
        if state["nodes"] > max_nodes:
            state["cut"] = True
            return
        word = trie.word[node]
        if word is not None and errors <= min(max_errors, allowed_errors(word)):
            hits[word].append((errors, turns(path), -score, list(path)))
        for dr, dc in NEIGHBORS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or used[nr][nc]:
                continue
            for letter, (cost, s) in options[nr][nc].items():
                child = trie.children[node].get(letter)
                if child is None or errors + cost > max_errors:
                    continue
                used[nr][nc] = True
                path.append((nr, nc))
                extend(nr, nc, child, errors + cost, score + s, path)
                path.pop()
                used[nr][nc] = False

    for r in range(rows):
        for c in range(cols):
            for letter, (cost, s) in options[r][c].items():
                child = trie.children[0].get(letter)
                if child is not None and cost <= max_errors:
                    used[r][c] = True
                    extend(r, c, child, cost, s, [(r, c)])
                    used[r][c] = False
    return hits, state["cut"]


def distinct(paths, word):
    """مسار الكلمة المتناظرة (Palindrome) يظهر مرتين (ذهابا وإيابا): نحتفظ بواحد."""
    seen, out = set(), []
    for item in paths:
        path = item[3]
        key = frozenset([tuple(path), tuple(reversed(path))]) if word == word[::-1] else tuple(path)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def solve_free(cands, words):
    exact, _ = search(cands, words, 0)
    missing = [w for w in words if not exact.get(w)]
    tolerant, _ = search(cands, missing, 2) if missing else ({}, False)
    results = []
    for word in words:
        hits = exact.get(word) or tolerant.get(word)
        if not hits:
            results.append(Match(word))
            continue
        hits = distinct(sorted(hits, key=lambda h: h[:3]), word)     # الأقل أخطاء، ثم الأقل انعطافا
        paths = [h[3] for h in hits]
        match = Match(word, True, hits[0][0] > 0, paths[0][0], None, paths[0])
        match.paths, match.index = paths, 0
        results.append(match)
    return results
