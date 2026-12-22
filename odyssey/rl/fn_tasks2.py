#!/usr/bin/env python3
"""fn_tasks2.py (2026-12-16): second, harder batch of original function-writing tasks for the RL stage (algorithms: dynamic
programming, grids and graphs, intervals, strings, number theory, simulation, parsing). Same contract as fn_tasks.py: each family
is written here (docstring, reference implementation, input generator), parameterised, with hidden tests computed by the reference;
nothing is taken from a benchmark. fn_tasks.make_tasks then draws from both batches."""
import random
import fn_tasks as F
_ints, WORDS = F._ints, F.WORDS
def N(r, *names): return r.choice(names)


def g_lis(r):
    strict = r.random() < 0.5; inc = r.random() < 0.6
    def f(nums):
        best = [1] * len(nums)
        for i in range(len(nums)):
            for j in range(i):
                ok = (nums[j] < nums[i] if strict else nums[j] <= nums[i]) if inc else (nums[j] > nums[i] if strict else nums[j] >= nums[i])
                if ok: best[i] = max(best[i], best[j] + 1)
        return max(best, default=0)
    return N(r, "longest_run_length", "longest_chain", "subsequence_length", "best_subsequence"), "nums", f"Return the length of the longest {'strictly ' if strict else 'non-strictly '}{'increasing' if inc else 'decreasing'} subsequence of nums (elements need not be adjacent). Return 0 for an empty list.", f, lambda: (_ints(r, 0, 9, r.randint(0, 8)),)
def g_subarray(r):
    kind = r.choice(["max", "min", "k"]); k = r.randint(2, 4)
    def f(nums):
        if kind == "k": return max((sum(nums[i:i + k]) for i in range(len(nums) - k + 1)), default=None)
        best = None
        for i in range(len(nums)):
            s = 0
            for j in range(i, len(nums)):
                s += nums[j]
                if best is None or (s > best if kind == "max" else s < best): best = s
        return best
    d = {"max": "Return the largest sum of a non-empty contiguous block of nums, or None if nums is empty.", "min": "Return the smallest sum of a non-empty contiguous block of nums, or None if nums is empty.", "k": f"Return the largest sum of {k} consecutive elements of nums, or None if nums has fewer than {k} elements."}[kind]
    return N(r, "block_sum", "best_block", "contiguous_sum", "window_total"), "nums", d, f, lambda: (_ints(r, -9, 9, r.randint(0, 8)),)
def g_window(r):
    k = r.randint(2, 4); kind = r.choice(["max", "count"]); t = r.randint(5, 15)
    def f(nums):
        w = [nums[i:i + k] for i in range(len(nums) - k + 1)]
        return [max(x) for x in w] if kind == "max" else sum(1 for x in w if sum(x) > t)
    d = f"Consider every block of {k} consecutive elements of nums, from left to right. " + ("Return the list of the largest element of each block." if kind == "max" else f"Return how many blocks have a sum greater than {t}.")
    return N(r, "window_scan", "sliding_blocks", "block_stats"), "nums", d, f, lambda: (_ints(r, 0, 9, r.randint(0, 9)),)
def g_twosum(r):
    kind = r.choice(["idx", "exists", "count"])
    def f(nums, target):
        pairs = [(i, j) for i in range(len(nums)) for j in range(i + 1, len(nums)) if nums[i] + nums[j] == target]
        return (list(pairs[0]) if pairs else None) if kind == "idx" else bool(pairs) if kind == "exists" else len({tuple(sorted((nums[i], nums[j]))) for i, j in pairs})
    d = {"idx": "Return [i, j] with i < j for the first pair of positions (smallest i, then smallest j) whose elements add up to target, or None if there is none.", "exists": "Return True if two elements at different positions of nums add up to target, otherwise False.", "count": "Return the number of distinct unordered pairs of values {a, b}, taken from two different positions of nums, with a + b equal to target."}[kind]
    return N(r, "pair_for_target", "find_pair", "target_pairs"), "nums, target", d, f, lambda: (_ints(r, 0, 9, r.randint(0, 7)), r.randint(3, 14))
def g_intervals(r):
    kind = r.choice(["merge", "length", "maxoverlap"])
    def f(iv):
        iv = sorted([list(x) for x in iv]); m = []
        for a, b in iv:
            if m and a <= m[-1][1]: m[-1][1] = max(m[-1][1], b)
            else: m.append([a, b])
        if kind == "merge": return m
        if kind == "length": return sum(b - a for a, b in m)
        pts = sorted([(a, 1) for a, b in iv] + [(b, -1) for a, b in iv]); cur = best = 0
        for _, d in pts: cur += d; best = max(best, cur)
        return best
    def gen():
        out = []
        for _ in range(r.randint(0, 5)):
            a = r.randint(0, 12); out.append([a, a + r.randint(1, 5)])
        return (out,)
    d = "Each element of intervals is [start, end] with start < end. " + {"merge": "Merge all intervals that overlap or touch and return the merged intervals sorted by start.", "length": "Return the total length covered by the union of the intervals.", "maxoverlap": "Return the largest number of intervals that overlap at one point; intervals that only touch at an endpoint do not overlap."}[kind]
    return N(r, "combine_intervals", "interval_summary", "ranges_tool"), "intervals", d, f, gen
def g_grid(r):
    kind = r.choice(["count", "largest", "path"]); diag = r.random() < 0.3
    def nb(i, j): return [(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and (diag or a == 0 or b == 0)]
    def f(grid):
        R, C = len(grid), len(grid[0]) if grid else 0
        if kind == "path":
            if not R or grid[0][0] == 1 or grid[R - 1][C - 1] == 1: return -1
            dist = {(0, 0): 0}; q = [(0, 0)]
            while q:
                i, j = q.pop(0)
                for a, b in nb(i, j):
                    if 0 <= a < R and 0 <= b < C and grid[a][b] == 0 and (a, b) not in dist: dist[(a, b)] = dist[(i, j)] + 1; q.append((a, b))
            return dist.get((R - 1, C - 1), -1)
        seen = set(); sizes = []
        for i in range(R):
            for j in range(C):
                if grid[i][j] == 1 and (i, j) not in seen:
                    st = [(i, j)]; seen.add((i, j)); n = 0
                    while st:
                        x, y = st.pop(); n += 1
                        for a, b in nb(x, y):
                            if 0 <= a < R and 0 <= b < C and grid[a][b] == 1 and (a, b) not in seen: seen.add((a, b)); st.append((a, b))
                    sizes.append(n)
        return len(sizes) if kind == "count" else max(sizes, default=0)
    adj = "horizontally, vertically or diagonally" if diag else "horizontally or vertically"
    d = {"count": f"grid is a list of rows of 0s and 1s. A group is a maximal set of 1-cells connected {adj}. Return the number of groups.", "largest": f"grid is a list of rows of 0s and 1s. A group is a maximal set of 1-cells connected {adj}. Return the size of the largest group (0 if there is none).",
         "path": f"grid is a non-empty list of rows of 0s (free) and 1s (wall). Moving {adj} between free cells, return the smallest number of moves from the top-left cell to the bottom-right cell, or -1 if it cannot be reached."}[kind]
    def gen(): R_, C_ = r.randint(1, 4), r.randint(1, 4); return ([[int(r.random() < 0.4) for _ in range(C_)] for _ in range(R_)],)
    return N(r, "grid_groups", "explore_grid", "cells_tool", "map_scan"), "grid", d, f, gen
def g_lcs(r):
    kind = r.choice(["edit", "lcs", "prefix"])
    def f(a, b):
        if kind == "prefix":
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
            return a[:n]
        D = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a) + 1):
            for j in range(len(b) + 1):
                if kind == "edit": D[i][j] = i + j if i == 0 or j == 0 else min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
                else: D[i][j] = 0 if i == 0 or j == 0 else D[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(D[i - 1][j], D[i][j - 1])
        return D[-1][-1]
    d = {"edit": "Return the smallest number of single-character insertions, deletions and replacements that turn string a into string b.", "lcs": "Return the length of the longest sequence of characters that appears in both a and b in the same order (not necessarily adjacent).", "prefix": "Return the longest string that both a and b start with."}[kind]
    def gen(): w = r.choice(WORDS).lower(); return (w, r.choice([r.choice(WORDS).lower(), w[:-1] + "s", w[1:], w]))
    return N(r, "compare_strings", "string_distance", "common_part"), "a, b", d, f, gen
def g_coins(r):
    coins = sorted(r.sample([1, 2, 3, 4, 5, 6, 7, 9, 10], r.randint(2, 3))); kind = r.choice(["min", "ways"])
    def f(amount):
        if kind == "min":
            best = [0] + [None] * amount
            for a in range(1, amount + 1):
                c = [best[a - x] + 1 for x in coins if x <= a and best[a - x] is not None]; best[a] = min(c) if c else None
            return -1 if best[amount] is None else best[amount]
        ways = [1] + [0] * amount
        for x in coins:
            for a in range(x, amount + 1): ways[a] += ways[a - x]
        return ways[amount]
    d = f"Coins of the values {coins} are available in unlimited number. " + ("Return the smallest number of coins that add up to amount, or -1 if amount cannot be formed." if kind == "min" else "Return the number of different multisets of coins that add up to amount (the order of the coins does not matter).")
    return N(r, "coin_count", "change_for", "pay_amount"), "amount", d, f, lambda: (r.randint(0, 30),)
def g_steps(r):
    steps = sorted(r.sample([1, 2, 3, 4, 5], r.randint(2, 3)))
    def f(n):
        w = [1] + [0] * n
        for i in range(1, n + 1): w[i] = sum(w[i - s] for s in steps if s <= i)
        return w[n]
    return N(r, "ways_to_climb", "stair_ways", "count_routes"), "n", f"A staircase has n steps. In one move you may go up by any of {steps} steps. Return the number of different sequences of moves that reach exactly the top (1 for n = 0).", f, lambda: (r.randint(0, 14),)
def g_bits(r):
    kind = r.choice(["ones", "hamming", "pow", "trail"]); b = r.choice([2, 3, 4])
    def f(*a):
        if kind == "ones": return bin(a[0]).count("1")
        if kind == "hamming": return bin(a[0] ^ a[1]).count("1")
        if kind == "pow":
            n = a[0]
            if n < 1: return False
            while n % b == 0: n //= b
            return n == 1
        n = a[0]; c = 0
        while n and n % 2 == 0: n //= 2; c += 1
        return c
    sig = "a, b" if kind == "hamming" else "n"
    d = {"ones": "Return the number of 1 bits in the binary representation of the non-negative integer n.", "hamming": "Return the number of bit positions in which the binary representations of the non-negative integers a and b differ.", "pow": f"Return True if the integer n is a power of {b} (1, {b}, {b * b}, ...), otherwise False.", "trail": "Return the number of trailing zero bits of the positive integer n (0 for n = 0)."}[kind]
    return N(r, "bit_count", "bit_info", "binary_check"), sig, d, f, (lambda: (r.randint(0, 255), r.randint(0, 255))) if kind == "hamming" else (lambda: (r.choice([0, 1, b, b * b, b ** 3, r.randint(1, 200)]),))
def g_primes(r):
    kind = r.choice(["count", "factors", "largest", "nth"])
    def isp(n): return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))
    def f(n):
        if kind == "count": return sum(1 for k in range(2, n) if isp(k))
        if kind == "nth":
            c = 0; k = 1
            while c < n: k += 1; c += isp(k)
            return k
        fs = []; d = 2; m = n
        while m > 1:
            while m % d == 0: fs.append(d); m //= d
            d += 1
        return fs if kind == "factors" else (fs[-1] if fs else None)
    d = {"count": "Return how many prime numbers are smaller than n.", "factors": "Return the prime factors of the integer n >= 2 in non-decreasing order, each repeated as often as it divides n.", "largest": "Return the largest prime factor of the integer n, or None if n is smaller than 2.", "nth": "Return the n-th prime number (the first is 2); n is a positive integer."}[kind]
    return N(r, "prime_tool", "about_primes", "prime_query"), "n", d, f, (lambda: (r.randint(1, 15),)) if kind == "nth" else (lambda: (r.randint(1 if kind == "largest" else 2, 120),))
def g_roman(r):
    V = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    def to(n):
        s = ""
        for v, c in V:
            while n >= v: s += c; n -= v
        return s
    if r.random() < 0.5: return N(r, "to_numeral", "write_roman", "numeral_of"), "n", "Return the Roman numeral for the integer n (1 <= n <= 3999), using the subtractive forms IV, IX, XL, XC, CD and CM.", to, lambda: (r.choice([r.randint(1, 40), r.randint(1, 3999), 4, 9, 14, 40, 90, 400, 1994]),)
    def fr(s):
        m = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}; t = 0
        for i, c in enumerate(s): t += -m[c] if i + 1 < len(s) and m[s[i + 1]] > m[c] else m[c]
        return t
    return N(r, "read_numeral", "from_roman", "numeral_value"), "s", "Return the integer written by the Roman numeral s (a valid numeral between I and MMMCMXCIX).", fr, lambda: (to(r.choice([r.randint(1, 40), r.randint(1, 3999), 4, 9, 14, 40, 90, 400, 1994])),)
def g_substr(r):
    kind = r.choice(["norepeat", "palin", "count"])
    def f(s):
        if kind == "norepeat": return max((j - i for i in range(len(s) + 1) for j in range(i, len(s) + 1) if len(set(s[i:j])) == j - i), default=0)
        if kind == "palin": return max((j - i for i in range(len(s) + 1) for j in range(i, len(s) + 1) if s[i:j] == s[i:j][::-1]), default=0)
        return sum(1 for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1])
    d = {"norepeat": "Return the length of the longest contiguous part of s in which no character occurs twice.", "palin": "Return the length of the longest contiguous part of s that reads the same forwards and backwards (0 for the empty string).", "count": "Return the number of non-empty contiguous parts of s (counted by position) that read the same forwards and backwards."}[kind]
    return N(r, "substring_scan", "best_substring", "inside_string"), "s", d, f, lambda: (r.choice(["".join(r.choice("abc") for _ in range(r.randint(0, 8))), r.choice(WORDS).lower()]),)
def g_brackets(r):
    kind = r.choice(["valid", "fix", "depth"])
    def f(s):
        pair = {")": "(", "]": "[", "}": "{"}; st = []; bad = 0; depth = 0
        for c in s:
            if c in "([{": st.append(c); depth = max(depth, len(st))
            elif c in pair:
                if st and st[-1] == pair[c]: st.pop()
                else:
                    if kind == "valid": return False
                    bad += 1
        return (not st) if kind == "valid" else (bad + len(st)) if kind == "fix" else depth
    if kind == "fix":
        def f2(s):
            o = bad = 0
            for c in s:
                if c == "(": o += 1
                elif o: o -= 1
                else: bad += 1
            return o + bad
        return N(r, "repairs_needed", "min_removals", "balance_cost"), "s", "s consists of the characters ( and ). Return the smallest number of characters that must be removed so that the brackets are balanced.", f2, lambda: ("".join(r.choice("()") for _ in range(r.randint(0, 8))),)
    d = {"valid": "s consists of the characters ()[]{}. Return True if every bracket is closed by a bracket of the same kind in the correct order, otherwise False.", "depth": "s is a correctly nested string of the characters ()[]{}. Return the deepest nesting level (0 for the empty string)."}[kind]
    def gen():
        if kind == "depth" or r.random() < 0.5:
            def mk(d_):
                if d_ == 0 or r.random() < 0.3: return ""
                o, c = r.choice(["()", "[]", "{}"]); return o + mk(d_ - 1) + c + mk(d_ - 1)
            return (mk(3),)
        return ("".join(r.choice("()[]{}") for _ in range(r.randint(1, 6))),)
    return N(r, "check_brackets", "bracket_info", "nesting"), "s", d, f, gen
def g_matrix2(r):
    kind = r.choice(["spiral", "rotate", "border", "sym"])
    def f(m):
        if kind == "rotate": return [list(x) for x in zip(*m[::-1])]
        if kind == "sym": return all(m[i][j] == m[j][i] for i in range(len(m)) for j in range(len(m)))
        if kind == "border": return sum(m[i][j] for i in range(len(m)) for j in range(len(m[0])) if i in (0, len(m) - 1) or j in (0, len(m[0]) - 1))
        out = []; g = [list(x) for x in m]
        while g:
            out += g.pop(0); g = [list(x) for x in zip(*g)][::-1]
        return out
    d = {"spiral": "Return the elements of the matrix m (a non-empty list of rows of equal length) in clockwise spiral order, starting at the top-left corner.", "rotate": "Return the matrix m (a non-empty list of rows of equal length) rotated by 90 degrees clockwise.", "border": "Return the sum of the elements on the outer border of the matrix m (a non-empty list of rows of equal length); each border element counts once.", "sym": "Return True if the square matrix m equals its transpose, otherwise False."}[kind]
    def gen():
        R_ = r.randint(1, 3); C_ = R_ if kind == "sym" else r.randint(1, 4); m = [[r.randint(0, 9) for _ in range(C_)] for _ in range(R_)]
        if kind == "sym" and r.random() < 0.5:
            for i in range(R_):
                for j in range(i): m[i][j] = m[j][i]
        return (m,)
    return N(r, "walk_matrix", "matrix_view", "table_shape"), "m", d, f, gen
def g_sortkey(r):
    kind = r.choice(["len", "digits", "parity", "absdesc", "last"])
    f = {"len": lambda xs: sorted(xs, key=lambda w: (len(w), w)), "digits": lambda xs: sorted(xs, key=lambda n: (sum(int(c) for c in str(n)), n)), "parity": lambda xs: [x for x in xs if x % 2 == 0] + [x for x in xs if x % 2],
         "absdesc": lambda xs: sorted(xs, key=lambda n: (-abs(n), n)), "last": lambda xs: sorted(xs, key=lambda w: (w[-1], w))}[kind]
    d = {"len": "Return the words sorted by length, words of equal length in alphabetical order.", "digits": "Return the non-negative integers sorted by the sum of their decimal digits, ties broken by the smaller number first.", "parity": "Return a list with all even numbers of nums first and then all odd numbers, each group in its original order.",
         "absdesc": "Return the integers sorted by absolute value from largest to smallest; of two numbers with the same absolute value the negative one comes first.", "last": "Return the non-empty lower-case words sorted by their last letter, ties broken alphabetically."}[kind]
    gen = (lambda: ([r.choice(WORDS).lower() for _ in range(r.randint(0, 6))],)) if kind in ("len", "last") else (lambda: (_ints(r, 0, 120, r.randint(0, 7)),)) if kind == "digits" else (lambda: (_ints(r, -9, 9, r.randint(0, 7)),))
    return N(r, "custom_order", "arrange", "sorted_view", "reorder"), "words" if kind in ("len", "last") else "nums", d, f, gen
def g_topk(r):
    k = r.randint(1, 3)
    def f(items):
        c = {}
        for x in items: c[x] = c.get(x, 0) + 1
        return [x for x, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
    return N(r, "most_common_values", "top_values", "frequent_items"), "items", f"Return the {k} most frequent value{'s' if k > 1 else ''} of items as a list, most frequent first; ties are broken by the smaller value first. If there are fewer distinct values, return all of them.", f, lambda: (_ints(r, 0, 5, r.randint(0, 9)),)
def g_stack(r):
    kind = r.choice(["rpn", "next", "wait"])
    def f(x):
        if kind == "rpn":
            st = []
            for t in x.split():
                if t in "+-*":
                    b, a = st.pop(), st.pop(); st.append(a + b if t == "+" else a - b if t == "-" else a * b)
                else: st.append(int(t))
            return st[-1]
        out = []
        for i, v in enumerate(x):
            j = next((k for k in range(i + 1, len(x)) if x[k] > v), None)
            out.append((-1 if j is None else x[j]) if kind == "next" else (0 if j is None else j - i))
        return out
    def rp():
        def e(d_):
            if d_ == 0 or r.random() < 0.3: return str(r.randint(0, 9))
            return f"{e(d_ - 1)} {e(d_ - 1)} {r.choice('+-*')}"
        return (e(3),)
    d = {"rpn": "expr is an arithmetic expression in postfix (reverse Polish) notation: non-negative integers and the operators + - *, separated by spaces. Return its value.", "next": "For each element of nums return the first element to its right that is greater than it, or -1 if there is none. Return these values as a list.", "wait": "For each element of nums return how many positions to the right the first greater element is, or 0 if there is none. Return these values as a list."}[kind]
    return N(r, "evaluate", "look_right", "stack_task"), "expr" if kind == "rpn" else "nums", d, f, rp if kind == "rpn" else (lambda: (_ints(r, 0, 9, r.randint(0, 7)),))
def g_dates(r):
    kind = r.choice(["leap", "doy", "dim"])
    def leap(y): return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    def dim(y, m): return [31, 29 if leap(y) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    if kind == "leap": return N(r, "is_leap", "leap_check", "long_year"), "year", "Return True if year is a leap year in the Gregorian calendar (divisible by 4, except century years, which must be divisible by 400), otherwise False.", leap, lambda: (r.choice([1900, 2000, 2024, 2023, 2100, 1996, r.randint(1600, 2400)]),)
    if kind == "dim": return N(r, "month_length", "days_in", "length_of_month"), "year, month", "Return the number of days of the given month (1 to 12) in the given year of the Gregorian calendar.", dim, lambda: (r.choice([1900, 2000, 2024, 2023]), r.randint(1, 12))
    return N(r, "day_number", "ordinal_day", "day_in_year"), "year, month, day", "Return the number of the given date within its year in the Gregorian calendar (1 for 1 January).", (lambda y, m, d_: sum(dim(y, k) for k in range(1, m)) + d_), lambda: (r.choice([1900, 2000, 2024, 2023]), r.randint(1, 12), r.randint(1, 28))
def g_format(r):
    kind = r.choice(["thousands", "ordinal", "pad", "clock"]); w = r.randint(3, 6)
    def f(n):
        if kind == "thousands": return f"{n:,}"
        if kind == "ordinal": return str(n) + ("th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))
        if kind == "pad": return str(n).rjust(w, "0")
        return f"{n // 3600:02d}:{n % 3600 // 60:02d}:{n % 60:02d}"
    d = {"thousands": "Return the non-negative integer n as a string with commas between groups of three digits, for example 1234567 -> '1,234,567'.", "ordinal": "Return the positive integer n as an English ordinal string such as '1st', '2nd', '3rd', '4th', '11th', '22nd'.", "pad": f"Return the non-negative integer n as a string padded on the left with zeros to at least {w} characters.", "clock": "n is a number of seconds (0 <= n < 360000). Return it as 'HH:MM:SS' with two digits each."}[kind]
    gen = {"thousands": lambda: (r.choice([0, 999, 1000, r.randint(0, 10 ** r.randint(1, 9))]),), "ordinal": lambda: (r.choice([1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 101, 111, r.randint(1, 500)]),), "pad": lambda: (r.randint(0, 10 ** r.randint(1, 7)),), "clock": lambda: (r.choice([0, 59, 60, 3599, 3600, r.randint(0, 359999)]),)}[kind]
    return N(r, "format_number", "as_text", "render"), "n", d, f, gen
def g_listops(r):
    kind = r.choice(["flatten", "dedupe", "movavg", "pairs", "zip"]); k = r.randint(2, 3); fill = r.randint(0, 1)
    def flat(x): return [z for y in x for z in (flat(y) if isinstance(y, list) else [y])]
    f = {"flatten": flat, "dedupe": lambda xs: [x for i, x in enumerate(xs) if i == 0 or x != xs[i - 1]], "movavg": lambda xs: [round(sum(xs[i:i + k]) / k, 2) for i in range(len(xs) - k + 1)],
         "pairs": lambda xs: [xs[i] + xs[i + 1] for i in range(len(xs) - 1)], "zip": lambda a, b: [[a[i] if i < len(a) else fill, b[i] if i < len(b) else fill] for i in range(max(len(a), len(b)))]}[kind]
    d = {"flatten": "data is a list whose elements are integers or lists of the same kind, nested to any depth. Return a flat list of all the integers in their original order.", "dedupe": "Return nums with every run of equal adjacent elements reduced to a single element.", "movavg": f"Return the averages of every {k} consecutive elements of nums, each rounded to 2 decimal places.",
         "pairs": "Return the list of sums of adjacent elements of nums (first plus second, second plus third, and so on).", "zip": f"Return the list of pairs [a[i], b[i]] for every position of the longer list; a missing element is replaced by {fill}."}[kind]
    def nest(d_): return [nest(d_ - 1) if d_ and r.random() < 0.35 else r.randint(0, 9) for _ in range(r.randint(0, 3))]
    gen = (lambda: (nest(3),)) if kind == "flatten" else (lambda: (_ints(r, 0, 9, r.randint(0, 5)), _ints(r, 0, 9, r.randint(0, 5)))) if kind == "zip" else (lambda: (_ints(r, 0, 4 if kind == "dedupe" else 9, r.randint(0, 8)),))
    return N(r, "list_tool", "process_list", "reshape"), "data" if kind == "flatten" else "a, b" if kind == "zip" else "nums", d, f, gen
def g_dictops(r):
    kind = r.choice(["invert", "merge", "group"]); by = r.choice(["first", "len"])
    def f(*a):
        if kind == "invert":
            o = {}
            for k_, v in a[0].items(): o.setdefault(v, []).append(k_)
            return {k_: sorted(v) for k_, v in o.items()}
        if kind == "merge":
            o = dict(a[0])
            for k_, v in a[1].items(): o[k_] = o.get(k_, 0) + v
            return o
        o = {}
        for w in a[0]: o.setdefault(w[0] if by == "first" else len(w), []).append(w)
        return o
    d = {"invert": "mapping maps strings to integers. Return a dictionary from each integer to the sorted list of the strings mapped to it.", "merge": "a and b map strings to integers. Return a dictionary with every key of a or b; a key present in both gets the sum of its two values.", "group": f"Return a dictionary that groups the non-empty words by their {'first letter' if by == 'first' else 'length'}; each group keeps the words in their original order."}[kind]
    def dg(): return {r.choice("abcdef"): r.randint(0, 3) for _ in range(r.randint(0, 4))}
    gen = (lambda: (dg(),)) if kind == "invert" else (lambda: (dg(), dg())) if kind == "merge" else (lambda: ([r.choice(WORDS).lower() for _ in range(r.randint(0, 6))],))
    return N(r, "dict_tool", "regroup", "table_op"), "mapping" if kind == "invert" else "a, b" if kind == "merge" else "words", d, f, gen
def g_numth(r):
    kind = r.choice(["powmod", "droot", "isqrt", "choose", "happy"]); m = r.choice([7, 11, 13, 1000])
    def f(*a):
        if kind == "powmod": return pow(a[0], a[1], m)
        if kind == "droot":
            n = a[0]
            while n > 9: n = sum(int(c) for c in str(n))
            return n
        if kind == "isqrt":
            n = a[0]; k = 0
            while (k + 1) * (k + 1) <= n: k += 1
            return k
        if kind == "choose":
            n, k = a
            if k < 0 or k > n: return 0
            v = 1
            for i in range(k): v = v * (n - i) // (i + 1)
            return v
        n = a[0]; seen = set()
        while n != 1 and n not in seen: seen.add(n); n = sum(int(c) ** 2 for c in str(n))
        return n == 1
    d = {"powmod": f"Return the remainder of base raised to the power exp when divided by {m}; base and exp are non-negative integers.", "droot": "Repeatedly replace the non-negative integer n by the sum of its decimal digits until one digit is left, and return that digit.", "isqrt": "Return the largest integer whose square is not greater than the non-negative integer n.",
         "choose": "Return the number of ways to choose k elements from n distinct elements (0 if k is negative or larger than n); n is a non-negative integer.", "happy": "Starting from the positive integer n, repeatedly replace the number by the sum of the squares of its decimal digits. Return True if this process reaches 1, and False if it enters a cycle that does not contain 1."}[kind]
    gen = {"powmod": lambda: (r.randint(0, 20), r.randint(0, 30)), "droot": lambda: (r.randint(0, 99999),), "isqrt": lambda: (r.choice([0, 1, 15, 16, 17, r.randint(0, 5000)]),), "choose": lambda: (r.randint(0, 12), r.randint(-1, 13)), "happy": lambda: (r.randint(1, 200),)}[kind]
    return N(r, "number_fact", "compute", "integer_tool"), {"powmod": "base, exp", "choose": "n, k"}.get(kind, "n"), d, f, gen
def g_search(r):
    kind = r.choice(["lower", "count", "peak"])
    def f(*a):
        if kind == "lower": return next((i for i, v in enumerate(a[0]) if v >= a[1]), len(a[0]))
        if kind == "count": return sum(1 for v in a[0] if v == a[1])
        x = a[0]; return next(i for i in range(len(x)) if (i == 0 or x[i] >= x[i - 1]) and (i == len(x) - 1 or x[i] >= x[i + 1]))
    d = {"lower": "nums is sorted in non-decreasing order. Return the index of the first element that is greater than or equal to x, or the length of nums if there is none.", "count": "nums is sorted in non-decreasing order. Return how many times x occurs in nums.", "peak": "Return the smallest index i of the non-empty list nums such that nums[i] is not smaller than its neighbours (an end element has only one neighbour)."}[kind]
    gen = (lambda: (_ints(r, 0, 9, r.randint(1, 7)),)) if kind == "peak" else (lambda: (sorted(_ints(r, 0, 12, r.randint(0, 8))), r.randint(0, 13)))
    return N(r, "locate", "search_sorted", "find_position"), "nums" if kind == "peak" else "nums, x", d, f, gen
def g_sim(r):
    kind = r.choice(["robot", "bank", "ttt"])
    if kind == "robot":
        dist = r.random() < 0.5
        def f(moves):
            x = y = 0
            for c in moves: x += (c == "R") - (c == "L"); y += (c == "U") - (c == "D")
            return abs(x) + abs(y) if dist else [x, y]
        return N(r, "follow_moves", "robot_walk", "final_place"), "moves", "A robot starts at (0, 0). moves is a string of the letters U, D, L, R: U increases y by 1, D decreases y by 1, R increases x by 1, L decreases x by 1. " + ("Return the number of grid steps between the final position and the start (|x| + |y|)." if dist else "Return the final position as [x, y]."), f, lambda: ("".join(r.choice("UDLR") for _ in range(r.randint(0, 9))),)
    if kind == "bank":
        def f(ops):
            b = 0; rej = 0
            for o in ops:
                if b + o < 0: rej += 1
                else: b += o
            return [b, rej]
        return N(r, "run_account", "apply_operations", "ledger"), "ops", "An account starts with balance 0. Each integer in ops is applied in order: a positive number is a deposit, a negative number a withdrawal; a withdrawal that would make the balance negative is rejected and changes nothing. Return [final balance, number of rejected withdrawals].", f, lambda: (_ints(r, -9, 9, r.randint(0, 8)),)
    def f(b):
        L = [[(i, j) for j in range(3)] for i in range(3)] + [[(i, j) for i in range(3)] for j in range(3)] + [[(i, i) for i in range(3)], [(i, 2 - i) for i in range(3)]]
        for p in "XO":
            if any(all(b[i][j] == p for i, j in ln) for ln in L): return p
        return None
    def gen():
        b = [[r.choice("XO.") for _ in range(3)] for _ in range(3)]
        if r.random() < 0.5:
            i = r.randrange(3); p = r.choice("XO"); b[i] = [p] * 3
        return (["".join(x) for x in b],)
    return N(r, "winner", "line_owner", "board_result"), "board", "board is a list of three strings of length three over the characters 'X', 'O' and '.'. Return 'X' if X has three in a row, column or diagonal, otherwise 'O' if O has, otherwise None.", f, gen
def g_parse(r):
    kind = r.choice(["kv", "sumint", "snake", "camel"])
    def f(s):
        if kind == "kv": return {p.split("=")[0]: int(p.split("=")[1]) for p in s.split(";") if p}
        if kind == "sumint":
            t = 0; cur = ""
            for c in s + " ":
                if c.isdigit(): cur += c
                else:
                    if cur: t += int(cur)
                    cur = ""
            return t
        if kind == "snake": return "".join("_" + c.lower() if c.isupper() else c for c in s).lstrip("_")
        p = s.split("_"); return p[0] + "".join(x[:1].upper() + x[1:] for x in p[1:])
    d = {"kv": "s has the form 'key=value;key=value;...' (possibly empty) with integer values. Return the dictionary from keys to integer values.", "sumint": "Return the sum of all maximal runs of digits in s, each read as a non-negative integer (0 if there are none).", "snake": "Convert the camelCase identifier s to snake_case: every upper-case letter becomes an underscore followed by its lower-case form.", "camel": "Convert the snake_case identifier s to camelCase: remove each underscore and write the following letter in upper case."}[kind]
    gen = {"kv": lambda: (";".join(f"{r.choice('abcxyz')}{i}={r.randint(-9, 99)}" for i in range(r.randint(0, 4))),), "sumint": lambda: ("".join(r.choice(["ab", " ", str(r.randint(0, 120)), "x", "-"]) for _ in range(r.randint(0, 7))),),
           "snake": lambda: (r.choice(WORDS).lower() + "".join(r.choice(WORDS).capitalize() for _ in range(r.randint(0, 3))),), "camel": lambda: ("_".join(r.choice(WORDS).lower() for _ in range(r.randint(1, 4))),)}[kind]
    return N(r, "parse_text", "convert_name", "read_fields"), "s", d, f, gen
def g_valid(r):
    kind = r.choice(["ip", "pwd", "isbn"]); mn = r.randint(6, 10)
    def f(s):
        if kind == "ip":
            p = s.split("."); return len(p) == 4 and all(x.isdigit() and (x == "0" or not x.startswith("0")) and int(x) <= 255 for x in p)
        if kind == "pwd": return len(s) >= mn and any(c.isdigit() for c in s) and any(c.isupper() for c in s) and any(c.islower() for c in s)
        return len(s) == 10 and s[:9].isdigit() and (s[9].isdigit() or s[9] == "X") and sum((10 - i) * (10 if c == "X" else int(c)) for i, c in enumerate(s)) % 11 == 0
    d = {"ip": "Return True if s is a dotted IPv4 address: exactly four decimal numbers from 0 to 255 separated by dots, without leading zeros (a single 0 is allowed), otherwise False.", "pwd": f"Return True if s has at least {mn} characters and contains at least one digit, one upper-case letter and one lower-case letter, otherwise False.",
         "isbn": "s is a candidate ISBN-10: ten characters, the first nine digits and the last a digit or 'X' (worth 10). It is valid when the sum of the characters' values multiplied by 10, 9, ..., 1 is divisible by 11. Return True if s is valid, otherwise False."}[kind]
    def isbn():
        d9 = [r.randint(0, 9) for _ in range(9)]; c = (11 - sum((10 - i) * v for i, v in enumerate(d9)) % 11) % 11; good = "".join(map(str, d9)) + ("X" if c == 10 else str(c))
        return (r.choice([good, good, good[:9] + str(r.randint(0, 9)), good[:8]]),)
    gen = {"ip": lambda: (r.choice([".".join(str(r.randint(0, 300)) for _ in range(4)), ".".join(str(r.randint(0, 255)) for _ in range(r.choice([3, 4, 4, 5]))), "01.2.3.4", "1.2.3.a", "0.0.0.0"]),),
           "pwd": lambda: ("".join(r.choice(["a", "B", "7", "x", "Q", "3"]) for _ in range(r.randint(3, 12))),), "isbn": isbn}[kind]
    return N(r, "is_valid", "check_format", "validate"), "s", d, f, gen
def g_knap(r):
    kind = r.choice(["knap", "subset", "split"])
    def f(*a):
        if kind == "knap":
            items, cap = a; best = [0] * (cap + 1)
            for w, v in items:
                for c in range(cap, w - 1, -1): best[c] = max(best[c], best[c - w] + v)
            return best[cap]
        nums = a[0]; t = a[1] if kind == "subset" else (sum(nums) // 2 if sum(nums) % 2 == 0 else -1)
        if t < 0: return False
        reach = {0}
        for x in nums: reach |= {s + x for s in reach}
        return t in reach
    d = {"knap": "items is a list of [weight, value] pairs with positive weights; each item may be taken at most once. Return the largest total value of items whose total weight does not exceed capacity.", "subset": "Return True if some subset of the non-negative integers in nums (possibly empty) adds up exactly to target, otherwise False.", "split": "Return True if the non-negative integers in nums can be divided into two groups with equal sums (a group may be empty), otherwise False."}[kind]
    gen = {"knap": lambda: ([[r.randint(1, 6), r.randint(1, 9)] for _ in range(r.randint(0, 5))], r.randint(0, 12)), "subset": lambda: (_ints(r, 0, 9, r.randint(0, 6)), r.randint(0, 20)), "split": lambda: (_ints(r, 0, 9, r.randint(0, 6)),)}[kind]
    return N(r, "best_selection", "can_form", "choose_items"), {"knap": "items, capacity", "subset": "nums, target", "split": "nums"}[kind], d, f, gen
def g_graph(r):
    kind = r.choice(["comp", "path", "deg", "cycle"])
    def f(n, edges, *a):
        adj = {i: set() for i in range(n)}
        for u, v in edges: adj[u].add(v); adj[v].add(u)
        if kind == "deg": return [len(adj[i]) for i in range(n)]
        def reach(s):
            seen = {s}; st = [s]
            while st:
                x = st.pop()
                for y in adj[x]:
                    if y not in seen: seen.add(y); st.append(y)
            return seen
        if kind == "path": return a[1] in reach(a[0])
        comps = []; seen = set()
        for i in range(n):
            if i not in seen: c = reach(i); seen |= c; comps.append(c)
        if kind == "comp": return len(comps)
        return any(sum(len(adj[x]) for x in c) // 2 >= len(c) for c in comps)
    d = "An undirected graph has the vertices 0 to n - 1 and the given edges (pairs [u, v] of different vertices, no pair twice). " + {"comp": "Return the number of connected components.", "path": "Return True if vertex b can be reached from vertex a, otherwise False.", "deg": "Return the list of the degrees of the vertices 0 to n - 1.", "cycle": "Return True if the graph contains a cycle, otherwise False."}[kind]
    def gen():
        n = r.randint(1, 6); ps = [[u, v] for u in range(n) for v in range(u + 1, n)]; e = r.sample(ps, r.randint(0, min(len(ps), 6)))
        return (n, e, r.randrange(n), r.randrange(n)) if kind == "path" else (n, e)
    return N(r, "graph_query", "network_info", "connections"), "n, edges, a, b" if kind == "path" else "n, edges", d, f, gen


F.FAMILIES += [g_lis, g_subarray, g_window, g_twosum, g_intervals, g_grid, g_lcs, g_coins, g_steps, g_bits, g_primes, g_roman, g_substr, g_brackets, g_matrix2, g_sortkey, g_topk, g_stack, g_dates, g_format, g_listops, g_dictops, g_numth, g_search, g_sim, g_parse, g_valid, g_knap, g_graph]
make_tasks = F.make_tasks

if __name__ == "__main__":
    import collections, sys
    ts = make_tasks(int(sys.argv[1]) if len(sys.argv) > 1 else 6000, 7); c = collections.Counter(t["family"] for t in ts); print(len(ts), "tasks;", len(c), "families;", c.most_common(60))
    for t in random.Random(3).sample(ts, 3): print(t["prompt"]); print("   hidden:", t["tests"][:2])
