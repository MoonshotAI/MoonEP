"""CUPTI Activity, PM sampling and raw GPU kernel-window validation.

CUDA/CUPTI imports and runtime checks are deferred until collection, so metric
metadata and window validation remain usable by CPU-only offline analysis.
Initialize Activity before graph capture; synchronize workloads before draining.
"""
import ctypes
from functools import lru_cache
from importlib.metadata import distribution, version
import math
import os
from pathlib import Path
import threading

# Activity and PM coexist, but each permits only one session per process.
_activity_lock = threading.Lock()
_pm_lock = threading.Lock()


def library_directory():
    if version('cupti-python') != '13.4.0':
        raise RuntimeError('Install benchmarks/requirements-cupti.txt for raw GPU timestamps')
    package = distribution('nvidia-cuda-cupti')
    libraries = [Path(package.locate_file(f)) for f in package.files if f.name == 'libcupti.so.13']
    if len(libraries) != 1:
        raise RuntimeError('Cannot locate the CUPTI library installed with cupti-python')
    return libraries[0].parent


def subprocess_env(env):
    # PyTorch can load CUPTI during import, before any profiler is enabled.
    paths = [str(library_directory()), env.get('LD_LIBRARY_PATH', '')]
    return dict(env, LD_LIBRARY_PATH=os.pathsep.join(p for p in paths if p))


@lru_cache(maxsize=1)
def runtime():
    from cuda.pathfinder import load_nvidia_dynamic_lib

    expected = library_directory() / 'libcupti.so.13'
    # Use the same cached loader as cupti-python, never a second libcupti copy.
    library = ctypes.CDLL(load_nvidia_dynamic_lib('cupti').abs_path)
    if Path(library._name).resolve() != expected.resolve():
        raise RuntimeError('A different CUPTI library is already loaded; use the benchmark launcher '
                           'or put the cupti-python dependency library directory first in LD_LIBRARY_PATH before starting Python')
    library.cuptiGetVersion.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    library.cuptiGetVersion.restype = ctypes.c_int
    value = ctypes.c_uint32()
    status = library.cuptiGetVersion(ctypes.byref(value))
    if status or value.value != 130401:
        raise RuntimeError(f'Expected CUPTI 130401, got {value.value} (status {status})')
    # CUPTI dlopens these by SONAME; do not pick an older toolkit's evaluator.
    library._nvperf = [ctypes.CDLL(str(Path(library._name).parent / name))
                       for name in ('libnvperf_host.so', 'libnvperf_target.so')]
    return library


def raw_activity_timestamps(enabled):
    control = runtime().cuptiActivityEnableRawTimestamps
    control.argtypes = [ctypes.c_uint8]
    control.restype = ctypes.c_int
    status = control(int(enabled))
    if status:
        raise RuntimeError(f'CUPTI raw Activity timestamp control failed: {status}')


class CuptiActivity:
    """Drain after GPU completion. Default timestamps retain CUPTI's CPU domain."""

    def __init__(self, *, gpu_timestamps=False):
        if not _activity_lock.acquire(blocking=False):
            raise RuntimeError('Only one CUPTI collector may be active per process')
        self._closed = False
        self._raw = False
        self._enabled = []
        self._records = []
        self._errors = []
        self._mutex = threading.Lock()
        self._registered = False
        try:
            runtime()
            from cupti import cupti
            self._api = cupti
            if gpu_timestamps:
                raw_activity_timestamps(True)
                self._raw = True
            self._call('activity_register_callbacks', self._request, self._complete)
            self._registered = True
            for kind in (cupti.ActivityKind.CONCURRENT_KERNEL, cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET):
                self._call('activity_enable', kind)
                self._enabled.append(kind)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f'Activity cleanup also failed: {cleanup}')
            raise

    def _call(self, name, *args):
        try:
            return getattr(self._api, name)(*args)
        except self._api.cuptiError as error:
            raise RuntimeError(f'CUPTI {name}: {error}') from error

    @staticmethod
    def _request():
        return 8 * 1024 * 1024, 0

    def _complete(self, activities):
        # Copy fields while the callback owns the underlying record buffers.
        with self._mutex:
            try:
                for activity in activities:
                    if activity.kind not in (self._api.ActivityKind.CONCURRENT_KERNEL,
                                             self._api.ActivityKind.MEMCPY, self._api.ActivityKind.MEMSET):
                        continue
                    kernel = activity.kind == self._api.ActivityKind.CONCURRENT_KERNEL
                    kind = 0 if kernel else (1 if activity.kind == self._api.ActivityKind.MEMCPY else 2)
                    self._records.append(dict(
                        start=activity.start, end=activity.end, graph_node=activity.graph_node_id,
                        kind=kind, device=activity.device_id, context=activity.context_id,
                        stream=activity.stream_id, correlation=activity.correlation_id, graph=activity.graph_id,
                        name=activity.name if kernel else ('[CUDA memcpy]' if kind == 1 else '[CUDA memset]'),
                        grid=[activity.grid_x, activity.grid_y, activity.grid_z] if kernel else [0, 0, 0],
                        block=[activity.block_x, activity.block_y, activity.block_z] if kernel else [0, 0, 0]))
            except Exception as error:
                self._errors.append(error)

    def _flush(self):
        if self._closed:
            raise RuntimeError('CUPTI collector is closed')
        import numpy as np
        self._call('activity_flush_all', 0)
        dropped = np.zeros(1, dtype=np.uintp)
        self._call('activity_get_num_dropped_records', 0, 0, dropped.ctypes.data)
        if dropped[0]:
            self._errors.append(RuntimeError(f'CUPTI dropped {int(dropped[0])} activity records'))
        if self._errors:
            raise RuntimeError('CUPTI Activity collection failed: ' +
                               '; '.join(str(e) for e in self._errors)) from self._errors[0]

    def clear(self):
        self._flush()
        with self._mutex:
            self._records.clear()

    def replay(self, graph, stream, iterations):
        from cuda.bindings import driver
        if self._closed:
            raise RuntimeError('CUPTI collector is closed')
        executable = driver.CUgraphExec(graph.raw_cuda_graph_exec())
        cuda_stream = driver.CUstream(stream.cuda_stream)
        for _ in range(iterations):
            status, = driver.cuGraphLaunch(executable, cuda_stream)
            if status != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f'cuGraphLaunch failed: {status}')

    def records(self):
        self._flush()
        with self._mutex:
            result = list(self._records)
        for row in result:
            if not row['start'] or row['end'] <= row['start']:
                raise RuntimeError(f'CUPTI returned an invalid timestamp for {row["name"]}')
        return sorted(result, key=lambda r: (r['start'], r['end']))

    def close(self):
        if self._closed:
            return
        errors = []
        try:
            for kind in self._enabled:
                try:
                    self._call('activity_disable', kind)
                except Exception as error:
                    errors.append(error)
            if self._registered:
                try:
                    self._flush()
                except Exception as error:
                    errors.append(error)
            if self._raw:
                try:
                    raw_activity_timestamps(False)
                except Exception as error:
                    errors.append(error)
        finally:
            self._closed = True
            _activity_lock.release()
        if errors:
            raise ExceptionGroup('Activity cleanup failed', errors)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f'Activity cleanup also failed: {cleanup}')


PM_METRICS = {
    'rx': ('nvlrx__bytes_data_user.sum', 'NVLink RX'),
    'tx': ('nvltx__bytes_data_user.sum', 'NVLink TX'),
    'dram_read': ('dram__bytes_read.sum', 'DRAM read'),
    'dram_write': ('dram__bytes_write.sum', 'DRAM write'),
    'rdma_tx': ('pcie__read_bytes.sum', 'RDMA proxy TX (PCIe read)'),
    'rdma_rx': ('pcie__write_bytes.sum', 'RDMA proxy RX (PCIe write)'),
}

METRIC_ALIASES = {
    'nvlink_rx': 'rx',
    'nvlink_tx': 'tx',
    'pcie_read': 'rdma_tx',
    'pcie_write': 'rdma_rx',
}

DEFAULT_METRIC_KEYS = tuple(PM_METRICS)
NVLINK_DEFAULT_METRIC_KEYS = ('rx', 'tx', 'dram_read', 'dram_write')

# Keep the flat lookup for callers that pass counter names to PMSampler.
METRICS = {key: name for key, (name, _) in PM_METRICS.items()}
METRICS.update({alias: METRICS[key] for alias, key in METRIC_ALIASES.items()})


def parse_metrics(value):
    raw_keys = [k.strip() for k in value.split(',') if k.strip()]
    if not raw_keys:
        raise ValueError('Choose distinct metrics from: ' + ','.join(DEFAULT_METRIC_KEYS))
    keys = [METRIC_ALIASES.get(k, k) for k in raw_keys]
    if len(set(keys)) != len(keys) or any(k not in PM_METRICS for k in keys):
        raise ValueError('Choose distinct metrics from: ' + ','.join(DEFAULT_METRIC_KEYS)
                         + ' (aliases: ' + ','.join(METRIC_ALIASES) + ')')
    return keys


def resolve_metrics(metric_keys):
    """Map logical metrics to CUPTI counters and plot labels."""
    cupti_metrics = {}
    metric_meta = {}
    for key in metric_keys:
        if key not in PM_METRICS:
            raise ValueError(f'Unknown logical metric key: {key!r}')
        cupti_name, label = PM_METRICS[key]
        cupti_metrics[key] = cupti_name
        metric_meta[key] = dict(cupti_name=cupti_name, label=label, unit='byte')
    return cupti_metrics, metric_meta


def _call(name, cls, **fields):
    from cupti import cupti

    params = cls()
    params.struct_size = getattr(cupti, name.upper() + '_PARAMS_STRUCT_SIZE')
    for key, value in fields.items():
        setattr(params, key, value)
    try:
        getattr(cupti, name)(params.ptr)
    except cupti.cuptiError as error:
        raise RuntimeError(f'CUPTI {name}: {error}') from error
    return params


class PMSampler:
    def __init__(self, device, metrics, interval_ns=10000,
                 max_samples=1000000, hardware_bytes=1 << 30):
        if not _pm_lock.acquire(blocking=False):
            raise RuntimeError('Only one PM session may be active per process')
        self._owner = threading.get_ident()
        self._closed = self._initialized = self._active = self._started = False
        self._target = self._host = None
        try:
            if not (isinstance(device, int) and device >= 0
                    and isinstance(metrics, dict) and 1 <= len(metrics) <= 6
                    and all(isinstance(k, str) and k and isinstance(v, str) and v and '\0' not in v
                            for k, v in metrics.items())
                    and len(set(metrics.values())) == len(metrics) and 0 < interval_ns < 2**64
                    and 0 < max_samples < 2**32 and hardware_bytes > 0):
                raise ValueError('Invalid PM configuration')
            runtime()
            from cupti import cupti as c
            from cupti.utils import metrics_to_c_array
            import numpy as np

            self.metrics = dict(metrics)
            self._names, self._names_ptr = metrics_to_c_array(list(metrics.values()))
            _call('profiler_initialize', c.ProfilerInitializeParams)
            self._initialized = True
            chip = _call('device_get_chip_name', c.DeviceGetChipNameParams, device_index=device)
            avail = _call('pm_sampling_get_counter_availability', c.PmSamplingGetCounterAvailabilityParams,
                          device_index=device)
            self._availability = np.zeros(avail.counter_availability_image_size, dtype=np.uint8)
            _call('pm_sampling_get_counter_availability', c.PmSamplingGetCounterAvailabilityParams,
                  device_index=device, counter_availability_image_size=len(self._availability),
                  p_counter_availability_image=self._availability.ctypes.data)
            self._host = _call('profiler_host_initialize', c.ProfilerHostInitializeParams,
                profiler_type=c.ProfilerType.PM_SAMPLING, p_chip_name=chip.p_chip_name,
                p_counter_availability_image=self._availability.ctypes.data).p_host_object
            _call('profiler_host_config_add_metrics', c.ProfilerHostConfigAddMetricsParams,
                  p_host_object=self._host, pp_metric_names=self._names_ptr, num_metrics=len(metrics))
            size = _call('profiler_host_get_config_image_size', c.ProfilerHostGetConfigImageSizeParams,
                         p_host_object=self._host).config_image_size
            self._config = np.zeros(size, dtype=np.uint8)
            _call('profiler_host_get_config_image', c.ProfilerHostGetConfigImageParams,
                  p_host_object=self._host, p_config_image=self._config.ctypes.data, config_image_size=size)
            passes = _call('profiler_host_get_num_of_passes', c.ProfilerHostGetNumOfPassesParams,
                          p_config_image=self._config.ctypes.data, config_image_size=size).num_of_passes
            if passes != 1:
                raise RuntimeError(f'PM metric group requires {passes} passes; expected one')
            self._target = _call('pm_sampling_enable', c.PmSamplingEnableParams,
                                 device_index=device).p_pm_sampling_object
            variable = 'CUPTI_ENABLE_SAMPLING_GPU_TIMESTAMP'
            previous = os.environ.get(variable)
            os.environ[variable] = '1'
            try:
                _call('pm_sampling_set_config', c.PmSamplingSetConfigParams,
                      p_pm_sampling_object=self._target, p_config=self._config.ctypes.data,
                      config_size=size, hardware_buffer_size=hardware_bytes, sampling_interval=interval_ns,
                      trigger_mode=c.PmSamplingTriggerMode.GPU_TIME_INTERVAL,
                      hw_buffer_append_mode=c.PmSamplingHardwareBufferAppendMode.KEEP_OLDEST)
            finally:
                if previous is None:
                    os.environ.pop(variable, None)
                else:
                    os.environ[variable] = previous
            size = _call('pm_sampling_get_counter_data_size', c.PmSamplingGetCounterDataSizeParams,
                         p_pm_sampling_object=self._target, p_metric_names=self._names_ptr,
                         num_metrics=len(metrics), max_samples=max_samples).counter_data_size
            self._data = np.zeros(size, dtype=np.uint8)
            _call('pm_sampling_counter_data_image_initialize', c.PmSamplingCounterDataImageInitializeParams,
                  p_pm_sampling_object=self._target, p_counter_data=self._data.ctypes.data, counter_data_size=size)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f'PM cleanup also failed: {cleanup}')
            raise

    def _live(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError('Use the PM session on its creating thread/CUDA context')
        if self._closed:
            raise RuntimeError('PM session is closed')

    def start(self):
        from cupti import cupti as c
        self._live()
        if self._started:
            raise RuntimeError('PM session is single-use')
        _call('pm_sampling_start', c.PmSamplingStartParams, p_pm_sampling_object=self._target)
        self._active = self._started = True

    def stop(self):
        from cupti import cupti as c
        import numpy as np
        self._live()
        if not self._active:
            raise RuntimeError('PM session is not active')
        _call('pm_sampling_stop', c.PmSamplingStopParams, p_pm_sampling_object=self._target)
        self._active = False
        image = dict(p_counter_data_image=self._data.ctypes.data, counter_data_image_size=len(self._data))
        decoded = _call('pm_sampling_decode_data', c.PmSamplingDecodeDataParams,
                        p_pm_sampling_object=self._target, **image)
        if decoded.overflow or decoded.decode_stop_reason != c.PmSamplingDecodeStopReason.END_OF_RECORDS:
            raise RuntimeError('PM data truncated or overflowed')
        info = _call('pm_sampling_get_counter_data_info', c.PmSamplingGetCounterDataInfoParams, **image)
        if not info.num_completed_samples:
            raise RuntimeError('PM session produced no samples')
        values = np.zeros(len(self.metrics), dtype=np.float64)
        samples = []
        invalid = None
        for i in range(info.num_completed_samples):
            stamp = _call('pm_sampling_counter_data_get_sample_info', c.PmSamplingCounterDataGetSampleInfoParams,
                          p_pm_sampling_object=self._target, sample_index=i, **image)
            _call('profiler_host_evaluate_to_gpu_values', c.ProfilerHostEvaluateToGpuValuesParams,
                  p_host_object=self._host, pp_metric_names=self._names_ptr, num_metrics=len(self.metrics),
                  range_index=i, p_metric_values=values.ctypes.data, **image)
            start, end = stamp.start_timestamp, stamp.end_timestamp
            # Preserve bootstrap sample zero unchanged for kernel-window validation.
            if i and (end <= start or start != samples[-1]['end_ns']):
                invalid = invalid or f'Invalid PM timestamps at sample {i}: {start}, {end}'
            if any(not math.isfinite(v) or v < 0 for v in values):
                invalid = invalid or f'Invalid PM value at sample {i}'
            samples.append(dict(start_ns=start, end_ns=end, values=dict(zip(self.metrics, values.tolist()))))
        if invalid:
            error = RuntimeError(invalid)
            error.samples = samples
            raise error
        return samples

    def close(self):
        if self._closed:
            return
        self._live()
        errors = []
        try:
            if self._initialized:
                from cupti import cupti as c
                actions = []
                if self._active:
                    actions.append(('pm_sampling_stop', c.PmSamplingStopParams, dict(p_pm_sampling_object=self._target)))
                if self._target:
                    actions.append(('pm_sampling_disable', c.PmSamplingDisableParams, dict(p_pm_sampling_object=self._target)))
                if self._host:
                    actions.append(('profiler_host_deinitialize', c.ProfilerHostDeinitializeParams, dict(p_host_object=self._host)))
                actions.append(('profiler_deinitialize', c.ProfilerDeInitializeParams, {}))
                for name, cls, fields in actions:
                    try:
                        _call(name, cls, **fields)
                    except Exception as error:
                        errors.append(error)
        finally:
            self._closed = True
            _pm_lock.release()
        if errors:
            raise ExceptionGroup('PM cleanup failed', errors)

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f'PM cleanup also failed: {cleanup}')


def validate_activity_coverage(samples, kernel, interval_ns=10000, tolerance_ns=100):
    begin, end = kernel['start'], kernel['end']
    if not (type(begin) is int and type(end) is int and 0 < begin < end):
        raise ValueError('Invalid Activity kernel interval')
    excluded, usable = [], []
    for index, sample in enumerate(samples):
        if not (type(sample['start_ns']) is int and type(sample['end_ns']) is int
                and 0 <= sample['start_ns'] < 2**64 and 0 < sample['end_ns'] < 2**64):
            raise ValueError(f'Invalid PM timestamp type or range: index={index}')
        width = sample['end_ns'] - sample['start_ns']
        if abs(width - interval_ns) <= tolerance_ns:
            usable.append(sample)
        elif (index == 0 and (width > interval_ns or width <= 0) and sample['end_ns'] <= begin
              and len(samples) > 1 and samples[1]['start_ns'] == sample['end_ns']):
            # The first decoded start timestamp can be invalid. Its end must
            # precede the kernel and join the regular sampling sequence.
            # DRAM/PCIe may count background traffic here; preserve it in raw data.
            excluded.append(index)
        else:
            raise ValueError(
                f'Invalid sample interval: index={index}, width_ns={width}, '
                f'start={sample["start_ns"]}, end={sample["end_ns"]}, '
                f'value={sample["value"]}, kernel_begin={begin}')
    if any(a['end_ns'] != b['start_ns'] for a, b in zip(usable, usable[1:])):
        raise ValueError('Gap or overlap in raw GPU PM samples')
    overlapping = [s for s in usable if s['end_ns'] > begin and s['start_ns'] < end]
    if not overlapping or overlapping[0]['start_ns'] > begin or overlapping[-1]['end_ns'] < end:
        raise ValueError('Samples do not cover the entire Activity kernel')
    return dict(valid=True, begin_ns=begin, end_ns=end, excluded_bootstrap_indices=excluded,
                covering_samples=len(overlapping),
                timestamp_domain='gpu', scope='CUPTI Activity kernel boundaries')
