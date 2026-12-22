"""Choose an RDMA NIC for a physical GPU via Data Direct or PCI/NUMA topology.

Prefer the closest Data Direct NIC. Otherwise pair active InfiniBand ports
with GPUs by minimum PCI/NUMA distance from ``nvidia-smi topo -m``.
"""

import argparse
import ctypes as c
import itertools
import json
import os
from pathlib import Path
import re
import subprocess


def _select_data_direct(gpu: int):
    line = subprocess.check_output(
        ['nvidia-smi', f'--id={gpu}', '--query-gpu=pci.bus_id', '--format=csv,noheader'],
        text=True,
    ).strip()
    domain, bus, slot = line.split(':')
    bdf = f'{int(domain, 16):04x}:{bus.lower()}:{slot.lower()}'
    gpu_sys = Path('/sys/bus/pci/devices') / bdf
    assert gpu_sys.exists(), gpu_sys
    gpu_path = str(gpu_sys.resolve())
    v = c.CDLL('libibverbs.so.1')
    m = c.CDLL('libmlx5.so.1')
    v.ibv_get_device_list.argtypes = [c.POINTER(c.c_int)]
    v.ibv_get_device_list.restype = c.POINTER(c.c_void_p)
    v.ibv_get_device_name.argtypes = [c.c_void_p]
    v.ibv_get_device_name.restype = c.c_char_p
    v.ibv_open_device.argtypes = [c.c_void_p]
    v.ibv_open_device.restype = c.c_void_p
    v.ibv_close_device.argtypes = [c.c_void_p]
    v.ibv_free_device_list.argtypes = [c.POINTER(c.c_void_p)]
    m.mlx5dv_get_data_direct_sysfs_path.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
    n = c.c_int()
    devs = v.ibv_get_device_list(c.byref(n))
    assert devs, 'ibv_get_device_list returned NULL'
    candidates = []
    try:
        for i in range(n.value):
            name = v.ibv_get_device_name(devs[i]).decode()
            ctx = v.ibv_open_device(devs[i])
            if not ctx:
                continue
            try:
                buf = c.create_string_buffer(4096)
                if m.mlx5dv_get_data_direct_sysfs_path(ctx, buf, len(buf)):
                    continue
                dma = str((Path('/sys') / buf.value.decode().lstrip('/')).resolve())
                common = os.path.commonpath([gpu_path, dma])
                candidates.append(dict(
                    nic=name, data_direct_path=dma,
                    common_ancestor=common, score=len(Path(common).parts),
                ))
            finally:
                v.ibv_close_device(ctx)
    finally:
        v.ibv_free_device_list(devs)
    assert candidates, 'No Data Direct NIC was found'
    candidates.sort(key=lambda x: x['score'], reverse=True)
    best = candidates[0]
    assert best['score'] > 3, 'No shared PCIe root with the selected GPU'
    assert len(candidates) == 1 or best['score'] > candidates[1]['score'], 'Ambiguous nearest Data Direct NIC'
    return dict(
        gpu=gpu, gpu_bdf=bdf, gpu_path=gpu_path, method='data-direct',
        selected=best, candidates=candidates,
    )


def _select_pci_numa(gpu: int, dd_error: str):
    table = subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True)
    table = re.sub(r'\x1b\[[0-9;]*m', '', table)
    header = next(line for line in table.splitlines() if re.match(r'^\s*GPU0\b', line))
    all_names = header.split()
    names = dict(re.findall(r'^\s*(NIC\d+):\s*(\S+)\s*$', table, re.M))
    active = {}
    for name, nic in names.items():
        port_state = Path('/sys/class/infiniband') / nic / 'ports/1/state'
        if port_state.exists() and port_state.read_text().strip().endswith('ACTIVE'):
            active[name] = nic
    distances = {v: i for i, v in enumerate(('PIX', 'PXB', 'PHB', 'NODE', 'SYS'))}
    gpus = {}
    for line in table.splitlines():
        row = line.split()
        if row and re.fullmatch(r'GPU\d+', row[0]):
            gpus[row[0]] = {name: row[1 + all_names.index(name)] for name in active}
    if not gpus or len(active) < len(gpus):
        raise RuntimeError(f'Insufficient live IB NICs ({len(active)}) for {len(gpus)} GPUs; dd_error={dd_error}')
    gpu_order = sorted(gpus, key=lambda g: int(g[3:]))
    active_keys = sorted(active, key=lambda n: int(n[3:]))
    chosen = min(
        itertools.permutations(active_keys, len(gpu_order)),
        key=lambda nics: sum(distances.get(gpus[g][n], 99) for g, n in zip(gpu_order, nics)),
    )
    info = subprocess.check_output(
        ['nvidia-smi', f'--id={gpu}', '--query-gpu=index,pci.bus_id', '--format=csv,noheader'],
        text=True,
    ).strip()
    index, bdf = (part.strip() for part in info.split(','))
    key = f'GPU{index}'
    nic_key = chosen[gpu_order.index(key)]
    distance = gpus[key][nic_key]
    if distance not in ('PIX', 'PXB', 'PHB', 'NODE'):
        raise RuntimeError(f'No PCI/NUMA-local IB port for {key}: {gpus}')
    return dict(
        gpu=gpu, gpu_bdf=bdf, method='pci-numa',
        selected=dict(nic=active[nic_key], distance=distance),
        distances=gpus[key], native_error=dd_error,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--json', action='store_true')
    a = p.parse_args()
    try:
        rec = _select_data_direct(a.gpu)
    except Exception as exc:
        rec = _select_pci_numa(a.gpu, str(exc))
    if a.json:
        print(json.dumps(rec, indent=2))
    else:
        print(rec['selected']['nic'])


if __name__ == '__main__':
    main()
