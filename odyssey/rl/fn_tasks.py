#!/usr/bin/env python3
"""fn_tasks.py (2026-12-16): function-writing tasks with hidden tests for the RL stage. Every task is written here (name pool,
docstring, reference implementation, input generator) and is parameterised, so there are thousands of distinct tasks; none is taken
from HumanEval, MBPP or any other benchmark, and the five textbook functions that HumanEval also asks for by the same definition
(is_prime, fib, gcd, factorial, plain palindrome test) are left out on purpose. A task is a prompt in the usual 'signature +
docstring with two examples' form, plus 8 hidden (arguments, expected value) pairs computed by the reference implementation.
make_tasks(n, seed) -> list of at most n dicts (the task space is finite; generation stops when it is exhausted): name, prompt, examples, tests [(args tuple, expected)], family."""
import random


def _ints(r, lo=-9, hi=20, n=None): return [r.randint(lo, hi) for _ in range(n if n is not None else r.randint(0, 7))]
WORDS = ["river", "stone", "apple", "cloud", "green", "level", "radar", "banana", "tiger", "mirror", "letter", "noon", "window", "planet", "coffee", "silver", "bubble", "kayak", "summer", "puzzle", "a", "be", "tree", "ocean", "quiet", "Zebra", "Hello", "world"]
def _word(r): return r.choice(WORDS)
def _sent(r): return " ".join(r.choice(WORDS) for _ in range(r.randint(1, 6)))


def _pred(r):
    k = r.randint(1, 9); m = r.randint(3, 5)
    return r.choice([("even", lambda x: x % 2 == 0), ("odd", lambda x: x % 2 == 1), (f"greater than {k}", lambda x, k=k: x > k), (f"less than {k}", lambda x, k=k: x < k),
                     (f"divisible by {m}", lambda x, m=m: x % m == 0), ("negative", lambda x: x < 0), ("positive", lambda x: x > 0), (f"not equal to {k}", lambda x, k=k: x != k)])


def _f_sum(r):
    d, p = _pred(r); n = r.choice(["sum_selected", "total_of", "add_matching", "selected_sum"])
    return n, "nums", f"Return the sum of the elements of nums that are {d}. Return 0 if there are none.", lambda nums: sum(x for x in nums if p(x)), lambda: (_ints(r),)
def _f_count(r):
    d, p = _pred(r); n = r.choice(["count_selected", "how_many", "count_matching", "tally_of"])
    return n, "nums", f"Return how many elements of nums are {d}.", lambda nums: sum(1 for x in nums if p(x)), lambda: (_ints(r),)
def _f_map(r):
    d, p = _pred(r); k = r.randint(2, 5); ed, e = r.choice([("its square", lambda x: x * x), (f"the element plus {k}", lambda x: x + k), (f"the element multiplied by {k}", lambda x: x * k), ("its absolute value", abs), ("its negation", lambda x: -x)])
    n = r.choice(["transform_selected", "map_matching", "rebuild", "convert"])
    return n, "nums", f"For every element of nums that is {d}, in the original order, put {ed} into a new list and return that list.", lambda nums: [e(x) for x in nums if p(x)], lambda: (_ints(r),)
def _f_argext(r):
    mx = r.random() < 0.5; last = r.random() < 0.4; n = r.choice(["position_of_extreme", "extreme_index", "where_is_it", "locate_extreme"])
    def f(nums):
        if not nums: return -1
        v = max(nums) if mx else min(nums); idx = [i for i, x in enumerate(nums) if x == v]; return idx[-1] if last else idx[0]
    return n, "nums", f"Return the index of the {'largest' if mx else 'smallest'} element of nums; if it occurs several times, return the index of its {'last' if last else 'first'} occurrence. Return -1 for an empty list.", f, lambda: (_ints(r, 0, 9),)
def _f_digits(r):
    kind = r.choice(["sum", "product", "count_even", "largest"]); n = r.choice(["digit_fold", "digits_value", "from_digits", "digit_stat"])
    def f(n_):
        ds = [int(c) for c in str(n_)]
        if kind == "sum": return sum(ds)
        if kind == "product":
            p = 1
            for d in ds: p *= d
            return p
        if kind == "count_even": return sum(1 for d in ds if d % 2 == 0)
        return max(ds)
    desc = {"sum": "the sum of the decimal digits of n", "product": "the product of the decimal digits of n", "count_even": "how many decimal digits of n are even", "largest": "the largest decimal digit of n"}[kind]
    return n, "n", f"Return {desc}, where n is a non-negative integer.", f, lambda: (r.choice([0, r.randint(1, 9), r.randint(10, 999), r.randint(1000, 99999)]),)
def _f_lcm(r):
    n = r.choice(["smallest_common_multiple", "lcm_of", "common_multiple"])
    def f(a, b):
        x, y = a, b
        while y: x, y = y, x % y
        return a * b // x
    return n, "a, b", "Return the smallest positive integer that is a multiple of both a and b (both are positive integers).", f, lambda: (r.randint(1, 30), r.randint(1, 30))
def _f_chars(r):
    grp = r.choice(["aeiou", "rst", "lmn", "abc"]); ci = r.random() < 0.5; n = r.choice(["count_letters", "letters_in_group", "group_count"])
    return n, "text", f"Return how many characters of text are one of the letters in '{grp}'" + (", ignoring case." if ci else " (lower case only)."), (lambda text: sum(1 for c in (text.lower() if ci else text) if c in grp)), lambda: (r.choice([_word(r), _sent(r), ""]),)
def _f_uniq(r):
    n = r.choice(["first_occurrences", "drop_repeats", "keep_first"]); s = r.random() < 0.5
    if s: return n, "text", "Return text with every character removed that has already appeared earlier in text, keeping the first occurrences in order.", (lambda text: "".join(dict.fromkeys(text))), lambda: (r.choice([_word(r), _sent(r), ""]),)
    return n, "items", "Return a list of the elements of items without repetitions, each kept at the position of its first occurrence.", (lambda items: list(dict.fromkeys(items))), lambda: (_ints(r, 0, 5),)
def _f_rle(r):
    n = r.choice(["run_lengths", "compress_runs", "encode_runs"]); pairs = r.random() < 0.5
    def f(s):
        out = []; i = 0
        while i < len(s):
            j = i
            while j < len(s) and s[j] == s[i]: j += 1
            out.append((s[i], j - i)); i = j
        return [list(p) for p in out] if pairs else "".join(c + str(k) for c, k in out)
    desc = "Split s into maximal runs of equal characters and return " + ("a list of [character, run length] pairs." if pairs else "a string made of each run's character followed by the run's length.")
    return n, "s", desc, f, lambda: ("".join(r.choice("abc") * r.randint(1, 3) for _ in range(r.randint(0, 4))),)
def _f_pal(r):
    n = r.choice(["reads_same_ignoring", "mirror_text", "symmetric_letters"])
    return n, "text", "Return True if text reads the same forwards and backwards when only its letters are considered and case is ignored, otherwise False.", (lambda text: (lambda t: t == t[::-1])([c.lower() for c in text if c.isalpha()])), lambda: (r.choice(["Level", "No lemon, no melon", "abca", "Was it a car", "A man a plan", "", "ab", "Never odd or even", _word(r)]),)
def _f_pairs(r):
    k = r.randint(3, 12); kind = r.choice(["sum", "diff", "greater"]); n = r.choice(["count_pairs", "pairs_with", "matching_pairs"])
    def f(nums): return sum(1 for i in range(len(nums)) for j in range(i + 1, len(nums)) if ((nums[i] + nums[j] == k) if kind == "sum" else (abs(nums[i] - nums[j]) == k % 4 + 1) if kind == "diff" else (nums[i] > nums[j])))
    desc = {"sum": f"whose two elements add up to {k}", "diff": f"whose two elements differ by exactly {k % 4 + 1}", "greater": "in which the earlier element is greater than the later one"}[kind]
    return n, "nums", f"Return the number of pairs of positions i < j in nums {desc}.", f, lambda: (_ints(r, 0, 9, r.randint(0, 6)),)
def _f_merge(r):
    n = r.choice(["merge_ordered", "combine_sorted", "weave_sorted"]); desc_ = r.random() < 0.3
    return n, "a, b", "Both a and b are sorted in increasing order. Return one list with all their elements sorted in " + ("decreasing" if desc_ else "increasing") + " order.", (lambda a, b: sorted(a + b, reverse=desc_)), lambda: (sorted(_ints(r, 0, 20, r.randint(0, 4))), sorted(_ints(r, 0, 20, r.randint(0, 4))))
def _f_common(r):
    n = r.choice(["most_frequent", "top_item", "commonest"])
    def f(items):
        if not items: return None
        best = None; bc = 0
        for x in items:
            c = items.count(x)
            if c > bc: best, bc = x, c
        return [best, bc]
    return n, "items", "Return [value, count] for the value that occurs most often in items; if several values are tied, take the one that appears first. Return None for an empty list.", f, lambda: ([r.choice("abcd") for _ in range(r.randint(0, 7))],)
def _f_prefix(r):
    kind = r.choice(["sum", "max", "min"]); n = r.choice(["running", "prefix_values", "cumulative"])
    def f(nums):
        out = []
        for i in range(len(nums)): out.append(sum(nums[:i + 1]) if kind == "sum" else max(nums[:i + 1]) if kind == "max" else min(nums[:i + 1]))
        return out
    return n, "nums", f"Return a list whose i-th element is the {'sum' if kind == 'sum' else 'largest' if kind == 'max' else 'smallest'} of the first i + 1 elements of nums.", f, lambda: (_ints(r),)
def _f_base(r):
    b = r.choice([2, 3, 5, 7, 8]); n = r.choice(["to_base", "in_base", "base_digits"])
    def f(n_):
        if n_ == 0: return "0"
        s = ""
        while n_: s = str(n_ % b) + s; n_ //= b
        return s
    return n, "n", f"Return the representation of the non-negative integer n in base {b}, as a string of digits.", f, lambda: (r.choice([0, r.randint(1, 9), r.randint(10, 500)]),)
def _f_second(r):
    mx = r.random() < 0.6; n = r.choice(["runner_up", "second_value", "next_best"])
    def f(nums):
        d = sorted(set(nums), reverse=mx); return d[1] if len(d) > 1 else None
    return n, "nums", f"Return the second {'largest' if mx else 'smallest'} distinct value in nums, or None if nums has fewer than two distinct values.", f, lambda: (_ints(r, 0, 9, r.randint(0, 6)),)
def _f_rotate(r):
    left = r.random() < 0.5; n = r.choice(["rotate", "shift_items", "turn"])
    def f(items, k):
        if not items: return []
        k %= len(items); return items[k:] + items[:k] if left else items[-k:] + items[:-k] if k else list(items)
    return n, "items, k", f"Return a new list obtained by rotating items {'to the left' if left else 'to the right'} by k positions (k is a non-negative integer and may exceed the length).", f, lambda: (_ints(r, 0, 9, r.randint(0, 6)), r.randint(0, 9))
def _f_chunk(r):
    n = r.choice(["chunks", "split_groups", "blocks"])
    return n, "items, size", "Split items into consecutive groups of size elements (the last group may be shorter) and return the list of groups; size is a positive integer.", (lambda items, size: [items[i:i + size] for i in range(0, len(items), size)]), lambda: (_ints(r, 0, 9, r.randint(0, 8)), r.randint(1, 4))
def _f_words(r):
    kind = r.choice(["reverse", "longest", "count_long", "initials", "cap"]); k = r.randint(3, 5); n = r.choice(["words_task", "from_words", "sentence_tool", "word_work"])
    def f(text):
        w = text.split()
        if kind == "reverse": return " ".join(w[::-1])
        if kind == "longest": return max(w, key=len) if w else ""
        if kind == "count_long": return sum(1 for x in w if len(x) > k)
        if kind == "initials": return "".join(x[0].upper() for x in w)
        return " ".join(x[:1].upper() + x[1:] for x in w)
    desc = {"reverse": "Return the words of text in reverse order, joined by single spaces.", "longest": "Return the longest word of text (the first one if several have that length), or an empty string if text has no words.",
            "count_long": f"Return how many words of text have more than {k} characters.", "initials": "Return the first letters of the words of text, in upper case, as one string.", "cap": "Return text with the first letter of every word in upper case and the rest of each word unchanged, words joined by single spaces."}[kind]
    return n, "text", desc + " Words are separated by spaces.", f, lambda: (r.choice([_sent(r), _sent(r), ""]),)
def _f_shift(r):
    k = r.randint(1, 5); n = r.choice(["shift_letters", "rotate_alphabet", "move_letters"])
    return n, "text", f"Return text with every lower-case letter replaced by the letter {k} places later in the alphabet (wrapping from z to a); all other characters stay as they are.", (lambda text: "".join(chr((ord(c) - 97 + k) % 26 + 97) if "a" <= c <= "z" else c for c in text)), lambda: (r.choice([_word(r), _sent(r), "xyz", ""]),)
def _f_inter(r):
    n = r.choice(["shared_values", "in_both", "overlap"]); un = r.random() < 0.3
    return n, "a, b", ("Return the sorted list of the distinct values that occur in a or in b (or in both)." if un else "Return the sorted list of the distinct values that occur in both a and b."), (lambda a, b: sorted(set(a) | set(b)) if un else sorted(set(a) & set(b))), lambda: (_ints(r, 0, 9, r.randint(0, 6)), _ints(r, 0, 9, r.randint(0, 6)))
def _f_divs(r):
    kind = r.choice(["count", "sum", "list"]); n = r.choice(["divisor_info", "divisors_of", "factors"])
    def f(n_):
        d = [k for k in range(1, n_ + 1) if n_ % k == 0]; return len(d) if kind == "count" else sum(d) if kind == "sum" else d
    return n, "n", {"count": "Return the number of positive divisors of the positive integer n.", "sum": "Return the sum of all positive divisors of the positive integer n (including 1 and n).", "list": "Return the list of all positive divisors of the positive integer n in increasing order."}[kind], f, lambda: (r.randint(1, 60),)
def _f_matrix(r):
    kind = r.choice(["transpose", "rowsums", "diag", "colmax"]); n = r.choice(["grid_task", "table_op", "matrix_tool"])
    def gen():
        rows = r.randint(1, 3); cols = rows if kind == "diag" else r.randint(1, 3); return ([[r.randint(0, 9) for _ in range(cols)] for _ in range(rows)],)
    def f(m):
        if kind == "transpose": return [list(c) for c in zip(*m)]
        if kind == "rowsums": return [sum(x) for x in m]
        if kind == "diag": return sum(m[i][i] for i in range(len(m)))
        return [max(c) for c in zip(*m)]
    desc = {"transpose": "Return the transpose of the matrix m (a non-empty list of rows of equal length).", "rowsums": "Return the list of the sums of the rows of the matrix m.", "diag": "Return the sum of the main diagonal of the square matrix m.", "colmax": "Return the list of the largest values of the columns of the matrix m (a non-empty list of rows of equal length)."}[kind]
    return n, "m", desc, f, gen
def _f_diffs(r):
    kind = r.choice(["diff", "clamp", "alt"]); lo, hi = r.randint(0, 3), r.randint(5, 9); n = r.choice(["adjust", "steps_between", "reshape_values"])
    def f(nums):
        if kind == "diff": return [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
        if kind == "clamp": return [min(max(x, lo), hi) for x in nums]
        return sum(x if i % 2 == 0 else -x for i, x in enumerate(nums))
    desc = {"diff": "Return the list of differences between consecutive elements of nums (each element minus the one before it).", "clamp": f"Return a copy of nums in which every value below {lo} is replaced by {lo} and every value above {hi} is replaced by {hi}.", "alt": "Return the alternating sum of nums: the first element minus the second plus the third, and so on (0 for an empty list)."}[kind]
    return n, "nums", desc, f, lambda: (_ints(r, -5, 14),)
def _f_freq(r):
    n = r.choice(["letter_counts", "char_table", "frequency"]); sort_ = r.random() < 0.5
    def f(text):
        d = {}
        for c in text:
            if c != " ": d[c] = d.get(c, 0) + 1
        return sorted(d.items()) if sort_ else d
    return n, "text", "Count how often each character other than the space occurs in text and return " + ("a list of (character, count) pairs sorted by character." if sort_ else "a dictionary from character to count."), f, lambda: (r.choice([_word(r), _sent(r), ""]),)
def _f_anagram(r):
    n = r.choice(["same_letters", "rearrangement", "letters_match"])
    def gen():
        w = _word(r).lower(); c = list(w); r.shuffle(c); return (w, r.choice(["".join(c), "".join(c), _word(r).lower(), w + "s"]))
    return n, "a, b", "Return True if b can be obtained by rearranging the letters of a (every letter used exactly as often), otherwise False.", (lambda a, b: sorted(a) == sorted(b)), gen


CAP = 150          # tasks per family at most, so that no family dominates
FAMILIES = [_f_sum, _f_count, _f_map, _f_argext, _f_digits, _f_lcm, _f_chars, _f_uniq, _f_rle, _f_pal, _f_pairs, _f_merge, _f_common, _f_prefix, _f_base, _f_second, _f_rotate, _f_chunk, _f_words, _f_shift, _f_inter, _f_divs, _f_matrix, _f_diffs, _f_freq, _f_anagram]


def make_tasks(n, seed):
    r = random.Random(seed); out = []; seen = set(); stall = 0; per = {}
    while len(out) < n and stall < 3000:
        stall += 1
        fam = r.choice(FAMILIES)
        if per.get(fam, 0) >= CAP: continue
        name, sig, doc, ref, gen = fam(r); args = []; tries = 0
        while len(args) < 10 and tries < 200:
            a = gen(); tries += 1
            if repr(a) not in [repr(x) for x in args]: args.append(a)
        if len(args) < 6: continue
        import copy
        io = [(a, ref(*copy.deepcopy(a))) for a in args]
        if len({repr(v) for _, v in io}) < 2: continue                    # constant on these inputs: examples would say nothing
        if (name, doc) in seen: continue
        seen.add((name, doc)); stall = 0; per[fam] = per.get(fam, 0) + 1
        j = next((k for k in range(1, len(io)) if repr(io[k][1]) != repr(io[0][1])), 1); io[1], io[j] = io[j], io[1]      # the two examples show different results
        ex, tests = io[:2], io[2:]
        prompt = f"def {name}({sig}):\n    \"\"\"{doc}\n" + "".join(f"    >>> {name}({', '.join(repr(x) for x in a)})\n    {v!r}\n" for a, v in ex) + "    \"\"\"\n"
        out.append(dict(name=name, prompt=prompt, tests=[[list(a), v] for a, v in tests], examples=[[list(a), v] for a, v in ex], family=fam.__name__[3:]))
    return out


if __name__ == "__main__":
    import collections, sys
    ts = make_tasks(int(sys.argv[1]) if len(sys.argv) > 1 else 2000, 7); print(len(ts), collections.Counter(t["family"] for t in ts).most_common(30))
    for t in ts[:3]: print(t["prompt"]); print(t["tests"][:2])
