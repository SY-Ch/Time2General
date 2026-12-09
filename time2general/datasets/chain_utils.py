from typing import Any, Dict, List


def balance_by_interval(data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Replicate smaller stride buckets so every temporal interval is sampled equally."""
    if not data_list:
        return data_list
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for item in data_list:
        groups.setdefault(int(item["interval"]), []).append(item)
    max_len = max(len(group) for group in groups.values())
    balanced: List[Dict[str, Any]] = []
    for interval in sorted(groups):
        group = groups[interval]
        balanced.extend(group * (max_len // len(group)) + group[: max_len % len(group)])
    return balanced


def cap_clips_per_sequence(data_list: List[Dict[str, Any]], max_per_seq: int) -> List[Dict[str, Any]]:
    """Keep at most max_per_seq clips per sequence when max_per_seq > 0."""
    if max_per_seq <= 0:
        return data_list
    counts: Dict[int, int] = {}
    capped: List[Dict[str, Any]] = []
    for item in data_list:
        vid = int(item["vid"])
        cur = counts.get(vid, 0)
        if cur < max_per_seq:
            capped.append(item)
            counts[vid] = cur + 1
    return capped


def build_chain_starts(
    num_frames: int, chain_len: int, interval: int, step_max: int, tail_align_last: bool
) -> List[int]:
    """Compute strided starting frame indices for a chained sequence of length chain_len."""
    need = (chain_len - 1) * interval + 1
    if num_frames < need:
        return []
    last_start = num_frames - need
    step = max(1, min(int(interval), int(step_max)))
    starts = list(range(0, last_start + 1, step))
    if tail_align_last and (not starts or starts[-1] != last_start):
        starts.append(last_start)
    return starts
