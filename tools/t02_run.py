#!/usr/bin/env python3
import json, os, signal, subprocess, time, pathlib

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_ENV_ROOT = pathlib.Path(os.environ.get('XFLARE_ENV_ROOT') or os.environ.get('XFLARE_ENV') or '/data/fast/nvme1/xflare-env')
OUT = pathlib.Path(os.environ.get('XFLARE_BENCH_OUT', str(_REPO_ROOT / 'bench/results/t02-numa-hugepage-20261205.json')))
OUT.parent.mkdir(parents=True, exist_ok=True)
BIN = str(_ENV_ROOT / 'tmp/t02_numa_mem_bench')

def numa_free_mib():
    res = {}
    for n in range(8):
        p = f'/sys/devices/system/node/node{n}/meminfo'
        free_kb = 0
        for line in open(p):
            if 'MemFree:' in line:
                free_kb = int(line.split()[3])
        res[str(n)] = round(free_kb / 1024.0, 1)
    return res

def meminfo_snap():
    d = {}
    for line in open('/proc/meminfo'):
        k, v = line.split(':', 1)
        if k in ('MemTotal', 'MemFree', 'MemAvailable', 'AnonHugePages', 'HugePages_Total', 'HugePages_Free', 'Hugetlb', 'Cached'):
            d[k] = int(v.strip().split()[0])
    return d

def smaps_rollup(pid):
    d = {}
    try:
        for line in open(f'/proc/{pid}/smaps_rollup'):
            if ':' in line:
                k, v = line.split(':', 1)
                if k in ('Rss', 'Pss', 'AnonHugePages', 'Private_Dirty'):
                    d[k] = int(v.strip().split()[0])
    except Exception as e:
        d['err'] = str(e)
    return d

def check_release_helper():
    t0 = time.monotonic()
    r = subprocess.run(['sudo', '-n', '/usr/local/sbin/home-server-release-model-memory'],
                       capture_output=True, text=True, timeout=60)
    return {'rc': r.returncode, 'elapsed_s': round(time.monotonic() - t0, 3),
            'stdout': r.stdout.strip(), 'stderr': r.stderr.strip()}

report = {'initial_meminfo': meminfo_snap(), 'initial_numa_free_mib': numa_free_mib()}

# ---- Test 1: MADV_HUGEPAGE + MADV_POPULATE_WRITE under REAL full page cache ----
print('=== TEST 1: MADV_HUGEPAGE + MADV_POPULATE_WRITE (real full page cache, no drop_caches) ===', flush=True)
p = subprocess.Popen([BIN, 'thp', '60'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
lines = []
pid = None
for line in p.stdout:
    print(line, end='', flush=True)
    lines.append(line.strip())
    if line.startswith('READY_PID='):
        pid = int(line.split('=')[1])
        break

if pid is None:
    err = p.stderr.read()
    report['thp_test'] = {'ok': False, 'lines': lines, 'stderr': err}
else:
    snap_loaded = meminfo_snap()
    numa_loaded = numa_free_mib()
    smaps = smaps_rollup(pid)
    rss_kb = smaps.get('Rss', 1)
    thp_kb = smaps.get('AnonHugePages', 0)
    thp_pct = round(100.0 * thp_kb / max(1, rss_kb), 2)
    print(f'  [THP LOADED] MemAvail={snap_loaded["MemAvailable"]/1024:.0f} MiB, Node0_Free={numa_loaded["0"]} MiB, AnonHugePages={thp_kb/1048576:.2f} GiB / RSS={rss_kb/1048576:.2f} GiB ({thp_pct}%)', flush=True)

    t_kill = time.monotonic()
    os.kill(pid, signal.SIGKILL)
    p.wait(timeout=30)
    t_reaped = time.monotonic() - t_kill
    time.sleep(0.2)
    snap_after_kill = meminfo_snap()
    rel = check_release_helper()
    print(f'  [THP AFTER SIGKILL] reaped_s={t_reaped:.3f}, MemAvail={snap_after_kill["MemAvailable"]/1024:.0f} MiB, release_helper={rel}', flush=True)
    report['thp_test'] = {
        'ok': True, 'lines': lines, 'meminfo_loaded': snap_loaded,
        'numa_free_mib_loaded': numa_loaded, 'smaps': smaps, 'thp_pct': thp_pct,
        'reaped_s': round(t_reaped, 3), 'meminfo_after_kill': snap_after_kill,
        'release_helper': rel,
    }

# ---- Test 2: Static 2MiB nr_hugepages per NUMA node + SIGKILL + external cleanup ----
print('=== TEST 2: Static 2MiB HugePages per NUMA node ===', flush=True)
t_prep = time.monotonic()
subprocess.run(['sudo', '-n', 'sh', '-c', 'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory'], check=True)
t_drop_compact = time.monotonic() - t_prep
t_alloc_hp = time.monotonic()
got_hp = {}
for n in range(8):
    hp_file = f'/sys/devices/system/node/node{n}/hugepages/hugepages-2048kB/nr_hugepages'
    subprocess.run(['sudo', '-n', 'sh', '-c', f'echo 17216 > {hp_file}'], check=True)
    got_hp[str(n)] = int(open(hp_file).read().strip())
t_reserve = time.monotonic() - t_alloc_hp
print(f'  [HUGETLB RESERVE] drop+compact={t_drop_compact:.2f}s, reserve={t_reserve:.2f}s, got_per_node={got_hp}', flush=True)

hugetlb_res = {'drop_compact_s': round(t_drop_compact, 3), 'reserve_s': round(t_reserve, 3), 'got_per_node': got_hp}
if all(v >= 17216 for v in got_hp.values()):
    p2 = subprocess.Popen([BIN, 'hugetlb', '60'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    lines2, pid2 = [], None
    for line in p2.stdout:
        print(line, end='', flush=True)
        lines2.append(line.strip())
        if line.startswith('READY_PID='):
            pid2 = int(line.split('=')[1])
            break
    if pid2 is not None:
        snap2 = meminfo_snap()
        numa2 = numa_free_mib()
        print(f'  [HUGETLB LOADED] MemAvail={snap2["MemAvailable"]/1024:.0f} MiB, Node0_Free={numa2["0"]} MiB', flush=True)
        os.kill(pid2, signal.SIGKILL)
        p2.wait(timeout=30)
        snap_before_ext = meminfo_snap()
        t_clean = time.monotonic()
        for n in range(8):
            subprocess.run(['sudo', '-n', 'sh', '-c', f'echo 0 > /sys/devices/system/node/node{n}/hugepages/hugepages-2048kB/nr_hugepages'], check=True)
        t_clean_s = time.monotonic() - t_clean
        snap_after_ext = meminfo_snap()
        rel2 = check_release_helper()
        print(f'  [HUGETLB AFTER SIGKILL] before_cleanup_MemAvail={snap_before_ext["MemAvailable"]/1024:.0f} MiB, cleanup_s={t_clean_s:.3f}, after_cleanup_MemAvail={snap_after_ext["MemAvailable"]/1024:.0f} MiB, release_helper={rel2}', flush=True)
        hugetlb_res.update(ok=True, lines=lines2, meminfo_loaded=snap2, numa_free_mib_loaded=numa2,
                           meminfo_before_ext_cleanup=snap_before_ext, ext_cleanup_s=round(t_clean_s, 3),
                           meminfo_after_ext_cleanup=snap_after_ext, release_helper=rel2)
    else:
        hugetlb_res.update(ok=False, lines=lines2, stderr=p2.stderr.read())
        for n in range(8):
            subprocess.run(['sudo', '-n', 'sh', '-c', f'echo 0 > /sys/devices/system/node/node{n}/hugepages/hugepages-2048kB/nr_hugepages'], check=True)
else:
    hugetlb_res['ok'] = False
    for n in range(8):
        subprocess.run(['sudo', '-n', 'sh', '-c', f'echo 0 > /sys/devices/system/node/node{n}/hugepages/hugepages-2048kB/nr_hugepages'], check=True)

report['hugetlb_test'] = hugetlb_res
report['final_meminfo'] = meminfo_snap()
OUT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print('SAVED:', OUT)
