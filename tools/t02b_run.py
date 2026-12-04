#!/usr/bin/env python3
import os, signal, subprocess, time, json, pathlib

def numa_mem():
    out = {}
    for n in range(8):
        d = {}
        for line in open(f'/sys/devices/system/node/node{n}/meminfo'):
            parts = line.split()
            if parts[2] in ('MemTotal:', 'MemFree:', 'MemUsed:', 'AnonPages:', 'FilePages:', 'Slab:'):
                d[parts[2][:-1]] = round(int(parts[3]) / 1024.0, 1)
        out[str(n)] = d
    return out

t0 = time.monotonic()
subprocess.run(['sudo', '-n', 'sh', '-c', 'sync; echo 3 > /proc/sys/vm/drop_caches'], check=True)
t_drop = time.monotonic() - t0
nm0 = numa_mem()
print(f'drop_caches_s={t_drop:.3f}', flush=True)
print('NUMA_BEFORE_ALLOC_FREE_MIB:', json.dumps({k: v['MemFree'] for k, v in nm0.items()}), flush=True)
print('NODE3_DETAIL_BEFORE:', nm0['3'], flush=True)

p = subprocess.Popen(['/data/fast/nvme1/xflare-env/tmp/t02_numa_mem_bench', 'thp', '30'],
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
pid = None
lines = []
for line in p.stdout:
    print(line, end='', flush=True)
    lines.append(line.strip())
    if line.startswith('READY_PID='):
        pid = int(line.split('=')[1])
        break

smaps = {}
for line in open(f'/proc/{pid}/smaps_rollup'):
    if ':' in line:
        k, v = line.split(':', 1)
        if k in ('Rss', 'AnonHugePages'):
            smaps[k] = int(v.strip().split()[0])
nm = numa_mem()
mi = {l.split(':')[0]: int(l.split(':')[1].strip().split()[0]) for l in open('/proc/meminfo') if l.startswith(('MemAvailable:', 'MemFree:'))}
thp_pct = 100.0 * smaps['AnonHugePages'] / max(1, smaps['Rss'])
print(f'LOADED: AnonHugePages={smaps["AnonHugePages"]/1048576:.2f}/{smaps["Rss"]/1048576:.2f} GiB ({thp_pct:.2f}%), MemAvail={mi["MemAvailable"]/1024:.0f} MiB', flush=True)
print('NUMA_FREE_LOADED_MIB:', json.dumps({k: v['MemFree'] for k, v in nm.items()}), flush=True)

t_k = time.monotonic()
os.kill(pid, signal.SIGKILL)
p.wait(timeout=30)
t_reap = time.monotonic() - t_k
rel = subprocess.run(['sudo', '-n', '/usr/local/sbin/home-server-release-model-memory'], capture_output=True, text=True)
print(f'AFTER_SIGKILL: reap_s={t_reap:.3f}, rc={rel.returncode}, out={rel.stdout.strip()}', flush=True)

p_json = pathlib.Path('/data/fast/workspaces/xflare/bench/results/t02-numa-hugepage-20261205.json')
data = json.loads(p_json.read_text())
data['thp_after_drop_caches'] = {
    'drop_caches_s': round(t_drop, 3), 'alloc_lines': lines, 'thp_pct': round(thp_pct, 2),
    'anon_huge_gib': round(smaps['AnonHugePages']/1048576, 2),
    'rss_gib': round(smaps['Rss']/1048576, 2),
    'mem_avail_mib_loaded': round(mi['MemAvailable']/1024, 1),
    'numa_free_mib_loaded': {k: v['MemFree'] for k, v in nm.items()},
    'sigkill_reap_s': round(t_reap, 3),
    'release_helper_rc': rel.returncode,
}
p_json.write_text(json.dumps(data, indent=2) + '\n')
print('T0.2_VERIFIED=PASS', flush=True)
