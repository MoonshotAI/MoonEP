# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small, independent CPU oracle for the A3 public-API smoke test.

A token has one hidden primary per destination domain. The primary can
rotate among eligible ranks. Each expanded primary owns exactly one group.
No Torch, NPU, native library or measured output is used to generate payloads.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import random


def routes(rank, S, K, E, hot):
    rng = random.Random(0x3545 + rank)
    return [[(0 if hot and (t+k) % 3 else rng.randrange(E))
             for k in range(K)] for t in range(S)]


def signature(source, token, expert, topk, H, phase):
    # Independent bit planes encode route identity. Sums of up to 16 signs are exact in BF16.
    fields = [(source, 10), (token, 20), (expert, 20), (topk, 4)]
    bits = [1 if value & (1 << bit) else -1 for value, width in fields for bit in range(width)]
    # After summation, column 54+j equals 2 * occurrences(j) - K before the phase sign.
    bits.extend(1 if topk == j else -1 for j in range(16))
    sign = 1 if phase % 2 == 0 else -1
    return [sign * (bits[h] if h < len(bits) else (1 if (source+token+expert+topk+h) % 3 else -1))
            for h in range(H)]


def inspect_plan(all_plans, topk_all, *, rank, S, K, E, B, rps):
    R, N = len(all_plans), S*K
    errors, seen, owned = [], set(), {}
    expected_pairs = [[] for _ in range(R)]
    for d, p in enumerate(all_plans):
        cu = p['cu']
        if len(cu) != E+B or any(x < 0 or x > N for x in cu) or cu != sorted(cu):
            errors.append(f'bad cu layout at rank{d}')
            return errors, owned
    for src, p in enumerate(all_plans):
        for t in range(S):
            domains = defaultdict(list)
            for k in range(K):
                encoded = int(p['dst'][t*K+k])
                raw = encoded if encoded >= 0 else -encoded-1
                d, loff = divmod(raw, N)
                if not 0 <= d < R:
                    errors.append('dst rank out of range')
                    continue
                key = d, loff
                if key in seen:
                    errors.append('two routes occupy the same destination slot')
                seen.add(key)
                expert = topk_all[src][t][k]
                dest_plan = all_plans[d]
                group = bisect_right(dest_plan['cu'], loff)
                actual = (group if group < E else
                          dest_plan['experts'][group-E] if group < E+B else -1)
                if actual != expert:
                    errors.append('route placed in the wrong expert slot')
                if group < E and group // (E//R) != d:
                    errors.append('non-home expert in home slot')
                if d == rank:
                    owned[loff] = (src, t, k, expert)
                domains[d//rps].append((encoded >= 0, raw))
            for domain in domains.values():
                primaries = [raw for positive, raw in domain if positive]
                if len(primaries) != 1:
                    errors.append('token/domain must have exactly one hidden primary')
                    continue
                d, primary = divmod(primaries[0], N)
                for positive, raw in domain:
                    if not positive:
                        expected_pairs[d].append((primary, raw if rps != 1 else raw % N))
    own = all_plans[rank]
    G, D = own['counts'][:2]
    capacity = (rps*N if rps != 1 else N)
    if not (0 <= G <= N and 0 <= D <= capacity):
        return errors + ['invalid compact dedup counts'], owned
    if len(own['groups']) < G or len(own['loffs']) < D:
        return errors + ['truncated dedup table'], owned
    actual_pairs = []
    grouped = set()
    last_source = -1
    source_groups = [0]*R
    for primary, start, count in own['groups'][:G]:
        if primary not in owned or start < 0 or count <= 0 or start+count > D:
            errors.append('invalid dedup group range')
            continue
        if primary in grouped:
            errors.append('duplicate primary in dedup groups')
        grouped.add(primary)
        if start != len(actual_pairs):
            errors.append('dedup loff ranges must be contiguous and ordered')
        source = owned[primary][0]
        if rps != 1 and source < last_source:
            errors.append('server groups must follow source rank order')
        last_source = source
        source_groups[source] += 1
        actual_pairs.extend((primary, v) for v in own['loffs'][start:start+count])
    if Counter(actual_pairs) != Counter(expected_pairs[rank]):
        errors.append('dedup table does not cover the negative hidden routes exactly')
    if len(actual_pairs) != D:
        errors.append('dedup compact prefix has gaps/overlaps')
    if rps != 1:
        prefix, total = [], 0
        for count in source_groups:
            prefix.append(total)
            total += count
        if own['counts'][2:] != prefix:
            errors.append('server source-group prefix mismatch')
    return errors, owned
