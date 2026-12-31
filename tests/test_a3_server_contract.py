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

"""CPU-only backend/plan contracts; does not import npu_patch or launch NPU.

Run: python -I -B tests/test_a3_server_contract.py
Mock tensors below cover metadata only. They do not validate kernel arithmetic.
"""
import ast
import dataclasses
import importlib.util
from pathlib import Path
import sys
import types
import unittest
import unittest.mock
import warnings

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'npu_patch'


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_policy_nodes = [n for n in ast.parse((PACKAGE / 'api.py').read_text(encoding='utf-8')).body
                 if isinstance(n, ast.FunctionDef) and n.name in ('_validate_dedup_config', '_create_context')]
_policy_namespace = {'RANKS_PER_SERVER': 8, '_C': types.SimpleNamespace(
    UDMA_AVAILABLE=False, MTE_SERVER_DEDUP=True, SERVER_RANKS_PER_DOMAIN=16)}
exec(compile(ast.Module(body=_policy_nodes, type_ignores=[]), 'api.py', 'exec'), _policy_namespace)
policy = types.SimpleNamespace(**_policy_namespace)
reference = load_file('_a3_contract_reference', ROOT / 'test_npu/mte/server_dedup_reference.py')


class Tensor:
    def __init__(self, shape, dtype='int32'):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = 'npu:0'

    def is_contiguous(self):
        return True

    def numel(self):
        n = 1
        for x in self.shape:
            n *= x
        return n

    def clone(self):
        return Tensor(self.shape, self.dtype)

    def view(self, dtype):
        return Tensor(self.shape, dtype)


def plan_module():
    """Execute the actual dataclass/clone definition with metadata-only tensors."""
    tree = ast.parse((PACKAGE / 'planning.py').read_text(encoding='utf-8'))
    nodes = [n for n in tree.body
             if (isinstance(n, ast.ClassDef) and n.name == 'MoonEPCommPlan')
             or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in ('RANKS_PER_SERVER', '_SUPPORTED_SERVER_WIDTHS'))]
    module = types.ModuleType('_a3_contract_plan')
    sys.modules[module.__name__] = module
    module.__dict__.update(dataclass=dataclasses.dataclass, field=dataclasses.field,
                           torch=types.SimpleNamespace(Tensor=Tensor, int32='int32'))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'planning.py', 'exec'), module.__dict__)
    return module


Plan = plan_module().MoonEPCommPlan


def make_plan(rps=8, server=True):
    N, R, E, B, K = 128, 32, 64, 2, 16
    return Plan(dst=Tensor((N,)), experts_to_copy=Tensor((R, B)),
                zero_fill_ranges=Tensor((E+B, 2)), remote_stats=Tensor((2,)),
                N=N, R=R, E=E, B=B, NvS=N, K=K,
                dup_groups=Tensor((N, 3)), dup_loffs=Tensor((rps*N if server else N,)),
                dup_counts=Tensor((R+2 if server else 2,)), ranks_per_server=rps)


def check_buffer(S, H, K, E, R, B, num_sms):
    """Exercise the actual Buffer validation up to the native workspace query."""
    class WorkspaceQuery(Exception):
        pass

    query = unittest.mock.Mock(side_effect=WorkspaceQuery)
    npu = types.SimpleNamespace(current_device=lambda: 0, get_device_properties=lambda _: None)
    _policy_namespace.update(torch=types.SimpleNamespace(npu=npu), _num_sms_dedup_from_env=lambda _: 32,
                             _extend_context=lambda *a, **kw: None, planning_workspace_sizes=query)
    try:
        policy._create_context(S, H, K, E, R, num_sms, B=B, rank=0, dedup_mode='server')
    except WorkspaceQuery:
        query.assert_called_once_with(S, K, E, S*K, R, num_sms, server_dedup=True)
        return
    raise AssertionError('Missing workspace query')


class BackendSelectionTests(unittest.TestCase):
    def context(self, *, a5, mode, sms, dispatch, combine, width=None):
        """Run Buffer setup through op construction with metadata-only allocations."""
        ns = types.SimpleNamespace
        native = ns(UDMA_AVAILABLE=a5, MTE_SERVER_DEDUP=True,
                    SERVER_RANKS_PER_DOMAIN=width or (8 if a5 else 16),
                    _rank_combine_workspace_bytes=lambda *args: 123)
        torch = unittest.mock.Mock()
        torch.npu.current_device.return_value = 0
        query = unittest.mock.Mock(return_value=(32, 64))

        def allocate(*args):
            chunk = unittest.mock.MagicMock()
            chunk._vmm_allocation.size = 128
            return chunk, None, None

        def op(**kwargs):
            return ns(_ws_tensor=None, **kwargs)

        with unittest.mock.patch.dict(
            _policy_namespace, _C=native, torch=torch, os=ns(environ={}), warnings=warnings,
            _is_ascend950=lambda *_: a5, _num_sms_dedup_from_env=lambda _: 32,
            _extend_context=lambda *a, **kw: None, planning_workspace_sizes=query,
            create_vmm_physical=allocate, _op_ws_bytes_from_env=lambda: 0, BARRIER_SLOTS=3,
            _SERVER_COMBINE_SYNC_BYTES_PER_RANK=1, _SERVER_COMBINE_LOCAL_SYNC_BYTES=1,
            dispatch_sync_buffer_nbytes=lambda *a, **kw: 64, combine_put_workspace_bytes=lambda *_: 64,
            PlanningOp=op, DispatchOp=op, CombineOp=op, PrefetchOp=op, GradReduceOp=op,
            _log_context_buffer_size=lambda _: None, publish_dedup_env=lambda _: None,
        ):
            ctx = policy._create_context(32, 256, 8, 64, 16, sms, rank=0, dedup_mode=mode,
                                         use_udma=False, udma_flags=dict(dispatch=dispatch, combine=combine))
        self.assertEqual(query.call_args.args[-1], ctx['kernels']['planning'].num_sms)
        self.assertEqual(query.call_args.kwargs['server_dedup'], mode == 'server')
        self.assertEqual(query.call_args.kwargs.get('use_udma', False), a5 and dispatch and mode == 'rank')
        return ctx

    def test_a3_server_falls_back_to_mte_without_urma_resources(self):
        for width in (8, 16):
            ctx = self.context(a5=False, mode='server', sms=48, dispatch=True, combine=True, width=width)
            self.assertEqual(ctx['ranks_per_server'], width)
            self.assertFalse(ctx['_dispatch_use_udma'] or ctx['_combine_use_udma'])
            self.assertEqual([ctx['kernels'][k].num_sms for k in ('planning', 'dispatch', 'combine')],
                             [48, 48, 48])
            self.assertNotIn('combine_sync_buffer', ctx['vmm_chunks'])
            self.assertIsNone(ctx['combine_workspace'])

    def test_a5_server_mte_and_urma_budgets(self):
        for dispatch, combine in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(dispatch=dispatch, combine=combine), self.assertWarns(RuntimeWarning):
                ctx = self.context(a5=True, mode='server', sms=64, dispatch=dispatch, combine=combine)
                expected = 32 if dispatch or combine else 56
                self.assertEqual(ctx['ranks_per_server'], 8)
                self.assertEqual([ctx['kernels'][k].num_sms for k in ('planning', 'dispatch', 'combine')],
                                 [expected] * 3)
                self.assertEqual(ctx['combine_workspace'] is not None, combine)
                self.assertEqual(ctx['_rank_combine_workspace_bytes'], 0)

    def test_rank_budget_and_placement_follow_actual_backend(self):
        for dispatch, combine, expected in ((True, True, [32, 64, 64]), (True, False, [32, 64, 56]),
                                            (False, True, [56, 56, 64])):
            ctx = self.context(a5=True, mode='rank', sms=64, dispatch=dispatch, combine=combine)
            self.assertEqual([ctx['kernels'][k].num_sms for k in ('planning', 'dispatch', 'combine')], expected)
            self.assertNotIn('combine_sync_buffer', ctx['vmm_chunks'])
            self.assertEqual(ctx['_rank_combine_workspace_bytes'], 123 if combine else 0)
        for sms in (7, 65):
            with self.assertRaisesRegex(ValueError, 'Rank URMA'):
                self.context(a5=True, mode='rank', sms=sms, dispatch=True, combine=True)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        prefix = '_launcher_contract'
        modules = {prefix: types.ModuleType(prefix), 'torch': types.SimpleNamespace(Tensor=Tensor, int32='int32'),
                   'torch_npu': types.ModuleType('torch_npu'),
                   prefix + '.kernel_op': types.SimpleNamespace(KernelOp=object),
                   prefix + '._common': types.SimpleNamespace(cross_rank_barrier=None)}
        patch = unittest.mock.patch.dict(sys.modules, modules)
        patch.start()
        self.addCleanup(patch.stop)
        self.mod = load_file(prefix + '.launchers', PACKAGE / 'launchers.py')
        self.ops = load_file(prefix + '.ops', PACKAGE / 'ops.py')
        for name in ('_PLANNING', '_DISPATCH', '_COMBINE', '_COMBINE_UDMA'):
            setattr(self.mod, name, unittest.mock.Mock())
        self.mod._env_use_udma = unittest.mock.Mock(side_effect=AssertionError('unexpected env lookup'))

    def test_mte_server_op_chain_without_urma_resources(self):
        plan = make_plan(16)
        ctx = dict(rank=0, R=plan.R, E=plan.E, B=plan.B, S=plan.N//plan.K, K=plan.K, NvS=plan.NvS,
                   H=256, planning_workspace=Tensor((256,)), hidden_buf='buf', dispatch_sync_buffer='sync',
                   _combine_use_udma=False, _dispatch_use_udma=False)
        op = types.SimpleNamespace(num_sms=48, sym_workspace=lambda: types.SimpleNamespace(addr=1, length=64))
        self.ops.PlanningOp.compute(op, ctx, Tensor((plan.N,)), Tensor((plan.E,)), Tensor((plan.E+plan.B,)), plan)
        self.ops.DispatchOp.compute(op, ctx, 'in', None, plan)
        self.ops.CombineOp.compute(op, ctx, 'out', plan)
        self.mod._PLANNING.compute_fused.assert_not_called()
        self.assertEqual(self.mod._PLANNING.compute.call_args.args[-2:], (False, True))
        self.assertEqual(self.mod._DISPATCH.compute.call_args.args[-3:], (False, 48, True))
        self.assertEqual(self.mod._COMBINE.compute.call_args.args[2:6],
                         (plan.dst, plan.dup_groups, plan.dup_loffs, plan.dup_counts))
        self.assertEqual(self.mod._COMBINE.compute.call_args.args[-2:], (False, 48))
        self.mod._COMBINE_UDMA.compute.assert_not_called()

    def test_launcher_positional_arguments(self):
        mod = self.mod
        args = ('h', None, 'dst', 'groups', 'loffs', 'counts', 'buf', None, 'sync')
        shape = (32, 256, 8, 16, 0)
        mod.launch_dispatch_op(*args, *shape, 48, True, False)
        mod._DISPATCH.compute.assert_called_once_with(*args, *shape, False, 48, True)
        mod.launch_dispatch_profile_op(*args, 'cycles', *shape, False, True)
        mod._DISPATCH.compute_profile.assert_called_once_with(*args, 'cycles', *shape, True, False)
        tables = ('dst', 'groups', 'loffs', 'counts', 'out', None)
        mod.launch_combine_op('buf', None, 'sync', *tables, *shape, 48, False)
        mod._COMBINE.compute.assert_called_once_with('buf', None, *tables, *shape, False, 48)
        mod.launch_combine_op('buf', None, None, *tables, *shape, 64, True)
        mod._COMBINE_UDMA.compute.assert_called_once_with('buf', None, None, *tables, *shape, 64)


class ContractTests(unittest.TestCase):
    def test_a3_large_experts_rejected(self):
        for R, E in [(16, 2048), (192, 44928), (1024, 32768)]:
            with self.subTest(R=R, E=E), self.assertRaisesRegex(ValueError, 'E <= 1024'):
                check_buffer(32, 256, 16, E, R, E // R, 32)
        check_buffer(32, 256, 16, 1024, 1024, None, 32)

    def test_standalone_combine_domain_and_capacity(self):
        """Execute the real launcher and shared API validator without an NPU."""
        validator = next(n for n in ast.parse((PACKAGE / 'api.py').read_text(encoding='utf-8')).body
                         if isinstance(n, ast.FunctionDef) and n.name == '_validate_plan_layout')
        ns = {'MoonEPCommPlan': Plan}
        exec(compile(ast.Module(body=[validator], type_ignores=[]), 'api.py', 'exec'), ns)
        prefix = '_a3_combine_test_environment'
        modules = {prefix: types.ModuleType(prefix),
                   'torch': types.SimpleNamespace(int32='int32', float32='float32', bfloat16='bfloat16'),
                   prefix + '.planning': types.SimpleNamespace(MoonEPCommPlan=Plan),
                   prefix + '.launchers': types.SimpleNamespace(_env_use_udma=lambda op: False),
                   prefix + '.api': types.SimpleNamespace(_validate_plan_layout=ns[validator.name])}
        saved = {name: sys.modules.get(name) for name in modules}
        try:
            sys.modules.update(modules)
            module = load_file(prefix + '.combine', PACKAGE / 'combine.py')
            for domain in (8, 16):
                for weighted in (False, True):
                    with self.subTest(domain=domain, weighted=weighted):
                        plan = make_plan(domain)
                        calls = []
                        op = types.SimpleNamespace(compute=lambda *a, **kw: calls.append(True))
                        ctx = dict(rank=0, R=plan.R, E=plan.E, B=plan.B, S=plan.N // plan.K,
                                   H=32, K=plan.K, NvS=plan.NvS, dedup_mode='server',
                                   ranks_per_server=domain, kernels={'combine': op},
                                   hidden_buf=Tensor((plan.NvS, 32), 'bfloat16'),
                                   weights_buf=Tensor((plan.NvS,), 'float32'))
                        out = Tensor((ctx['S'], 32), 'bfloat16')
                        weights = Tensor((ctx['S'], ctx['K']), 'float32') if weighted else None
                        module.launch_combine(ctx, out, plan, weights)
                        self.assertEqual(calls, [True])
                        for mismatch in ({'ranks_per_server': 16 if domain == 8 else 8},
                                         {'dedup_mode': 'rank'}, {'N': plan.N + 1}):
                            calls.clear()
                            with self.assertRaises((ValueError, RuntimeError)):
                                module.launch_combine({**ctx, **mismatch}, out, plan, weights)
                            self.assertEqual(calls, [])
                        object.__setattr__(plan, 'dup_loffs', Tensor((plan.NvS * (16 if domain == 8 else 8),)))
                        with self.assertRaises(ValueError):
                            module.launch_combine(ctx, out, plan, weights)
        finally:
            sys.modules.pop(prefix + '.combine', None)
            for name, value in saved.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value

    def test_public_dispatch_validates_a5_server_ranks(self):
        import copy
        common = ast.parse((PACKAGE / '_common.py').read_text(encoding='utf-8'))
        gate = next(n for n in common.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'validate_server_dispatch_ranks')
        namespace = {'RANKS_PER_SERVER': 8}
        exec(compile(ast.Module(body=[gate], type_ignores=[]), '_common.py', 'exec'), namespace)
        api = ast.parse((PACKAGE / 'api.py').read_text(encoding='utf-8'))
        buffer_class = next(n for n in api.body if isinstance(n, ast.ClassDef) and n.name == 'Buffer')
        dispatch = copy.deepcopy(next(n for n in buffer_class.body
                                      if isinstance(n, ast.FunctionDef) and n.name == 'dispatch'))
        for arg in [*dispatch.args.posonlyargs, *dispatch.args.args, *dispatch.args.kwonlyargs]:
            arg.annotation = None
        dispatch.returns = None
        exec(compile(ast.Module(body=[dispatch], type_ignores=[]), 'api.py', 'exec'), namespace)

        class ReachedViews(Exception):
            pass

        def reached_views():
            raise ReachedViews

        for ranks in [8, 16, 496, 512]:
            buffer = types.SimpleNamespace(_require_ctx=lambda r=ranks: {
                'R': r, 'dedup_mode': 'server', '_dispatch_use_udma': True},
                _ensure_shmem_views=reached_views)
            with self.assertRaises(ReachedViews):
                namespace['dispatch'](buffer, None)
        for ranks in [0, 4, 24, 520, 528, 1024]:
            buffer = types.SimpleNamespace(_require_ctx=lambda r=ranks: {
                'R': r, 'dedup_mode': 'server', '_dispatch_use_udma': True})
            with self.assertRaisesRegex(ValueError, 'up to 512'):
                namespace['dispatch'](buffer, None)
        # Neither MTE backend uses the UDMA aggregation schedule.
        for ranks in [8, 16, 24, 32, 528, 1024]:
            buffer = types.SimpleNamespace(_require_ctx=lambda r=ranks: {
                'R': r, 'dedup_mode': 'server', '_dispatch_use_udma': False},
                _ensure_shmem_views=reached_views)
            with self.assertRaises(ReachedViews):
                namespace['dispatch'](buffer, None)

    def test_independent_oracle_and_fault_injection(self):
        import copy
        for R in [16, 32]:
            S, K, E, B, N = 1, 8, R*2, 2, 8
            for rps in [1, 16]:
                all_plans = [dict(dst=[], cu=[], experts=[-1]*B, counts=[], groups=[], loffs=[])
                             for _ in range(R)]
                topk, slots = [], [0]*R
                for src in range(R):
                    token, domains = [], {}
                    for k in range(K):
                        d = (src + k//2) % R
                        raw = d*N + slots[d]
                        slots[d] += 1
                        first = d//rps not in domains
                        all_plans[src]['dst'].append(raw if first else -raw-1)
                        if first:
                            domains[d//rps] = raw
                        else:
                            primary = domains[d//rps]
                            owner, loff = divmod(primary, N)
                            all_plans[owner]['loffs'].append((src, loff, raw if rps != 1 else raw%N))
                        token.append(d*2)
                    topk.append([token])
                for d, p in enumerate(all_plans):
                    p['cu'] = [0 if e < d*2 else slots[d] for e in range(E+B)]
                    by_group = {}
                    for src, primary, loff in p['loffs']:
                        by_group.setdefault((src, primary), []).append(loff)
                    p['groups'], p['loffs'] = [], []
                    prefix, cumulative = [], 0
                    for src in range(R):
                        prefix.append(cumulative)
                        for (source, primary), loffs in sorted(by_group.items()):
                            if source == src:
                                p['groups'].append([primary, len(p['loffs']), len(loffs)])
                                p['loffs'].extend(loffs)
                                cumulative += 1
                    p['counts'] = [len(p['groups']), len(p['loffs'])] + (prefix if rps != 1 else [])
                for rank in range(R):
                    errors, owned = reference.inspect_plan(all_plans, topk, rank=rank, S=S, K=K, E=E, B=B, rps=rps)
                    self.assertEqual(errors, [], (R, rps, rank, errors))
                    self.assertEqual(len(owned), N)
                broken = copy.deepcopy(all_plans)
                broken[0]['dst'][0] = broken[0]['dst'][1]
                errors, _ = reference.inspect_plan(broken, topk, rank=0, S=S, K=K, E=E, B=B, rps=rps)
                self.assertTrue(errors)
                broken = copy.deepcopy(all_plans)
                broken[0]['loffs'][0] += 1
                errors, _ = reference.inspect_plan(broken, topk, rank=0, S=S, K=K, E=E, B=B, rps=rps)
                self.assertTrue(errors)

    def test_signature_identity_and_exact_range(self):
        base = reference.signature(1, 2, 3, 4, 256, 0)
        for args in [(18, 2, 3, 4), (1, 19, 3, 4), (1, 2, 20, 4), (1, 2, 3, 5)]:
            self.assertNotEqual(base, reference.signature(*args, 256, 0))
        self.assertTrue(set(base) <= {-1, 1})
        self.assertEqual([-x for x in base], reference.signature(1, 2, 3, 4, 256, 1))

    def test_combine_detects_missing_and_repeated_routes(self):
        for E in (16, 32):
            experts = reference.routes(0, 32, 16, E, False)[6]
            for phase in (0, 1):
                with self.subTest(E=E, phase=phase):
                    rows = [reference.signature(0, 6, expert, k, 256, phase)
                            for k, expert in enumerate(experts)]
                    corrupted = rows.copy()
                    corrupted[0], corrupted[11] = rows[2], rows[9]
                    expected = list(map(sum, zip(*rows)))
                    actual = list(map(sum, zip(*corrupted)))
                    self.assertEqual([i for i in range(256) if expected[i] != actual[i]],
                                     [54, 56, 63, 65])

    def test_domain_defaults(self):
        self.assertEqual(policy._validate_dedup_config('server', None, 32, False, True), 16)
        with unittest.mock.patch.object(policy._C, 'SERVER_RANKS_PER_DOMAIN', 8):
            self.assertEqual(policy._validate_dedup_config('server', None, 32, True, False), 8)
        self.assertEqual(policy._validate_dedup_config('rank', None, 32, False, True), 8)

    def test_explicit_domain_is_not_rewritten(self):
        self.assertEqual(policy._validate_dedup_config('server', 16, 32, False, True), 16)
        with self.assertRaises(NotImplementedError):
            policy._validate_dedup_config('server', 8, 32, False, True)
        for bad in [True, 8.0, '16', 0, -1]:
            with self.assertRaises((TypeError, ValueError)):
                policy._validate_dedup_config('server', bad, 32, False, True)

    def test_a3_supported_shapes(self):
        for R in [16, 32]:
            for H in [256, 3584, 7168]:
                for K in [8, 16]:
                    for num_sms in (8, 16, 32, 56):
                        check_buffer(8192, H, K, 1024, R, 1024//R, num_sms)

    def test_a3_rejects_unsafe_shapes(self):
        good = [8192, 3584, 16, 1024, 32, 32, 32]
        for index, value in [(0, True), (0, 1 << 22), (1, 8), (1, 7184), (2, False), (2, 0),
                             (3, 1023), (4, 8), (4, 1040), (5, 2), (6, True)]:
            args = good.copy()
            args[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                check_buffer(*args)

    def test_plan_capacities_and_clone(self):
        for rps in [8, 16]:
            for server in [False, True]:
                plan = make_plan(rps, server)
                self.assertEqual(plan.dedup_mode, 'server' if server else 'rank')
                copy = plan.clone()
                self.assertEqual(copy.ranks_per_server, rps)
                self.assertIsNot(copy.dst, plan.dst)
                self.assertEqual(copy.dup_loffs.shape, plan.dup_loffs.shape)

    def test_wrong_plan_capacity_is_rejected(self):
        plan = make_plan(16)
        with self.assertRaises(AssertionError):
            dataclasses.replace(plan, dup_loffs=Tensor((8*plan.NvS,)))
        with self.assertRaises(TypeError):
            dataclasses.replace(plan, ranks_per_server=16.0)

    def test_added_domain_does_not_shift_positional_abi(self):
        fields = list(__import__('inspect').signature(Plan).parameters.values())
        domain = next(p for p in fields if p.name == 'ranks_per_server')
        self.assertEqual(domain.kind, domain.KEYWORD_ONLY)

    def test_public_plan_reuse_checks_domain_before_launch(self):
        tree = ast.parse((PACKAGE / 'api.py').read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_validate_plan_layout')
        namespace = {'MoonEPCommPlan': Plan}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'api.py', 'exec'), namespace)
        plan = make_plan(16)
        ctx = dict(N=plan.N, R=plan.R, E=plan.E, B=plan.B, NvS=plan.NvS, K=plan.K,
                   dedup_mode='server', ranks_per_server=16)
        namespace[node.name](ctx, plan)
        with self.assertRaises(ValueError):
            namespace[node.name]({**ctx, 'ranks_per_server': 8}, plan)
        with self.assertRaises(ValueError):
            namespace[node.name]({**ctx, 'dedup_mode': 'rank'}, plan)

    def test_a3_and_a5_config_gate(self):
        gate = policy._validate_dedup_config
        gate('server', 16, 32, False, True)
        with unittest.mock.patch.object(policy._C, 'SERVER_RANKS_PER_DOMAIN', 8):
            gate('server', 8, 32, True)
        gate('rank', 8, 2, False)
        for args in [('server', 8, 32, False, True), ('server', 16, 32, True, False),
                     ('server', 16, 24, False, True), ('server', 8, 32, False, False)]:
            with unittest.mock.patch.object(policy._C, 'SERVER_RANKS_PER_DOMAIN', 16 if args[-1] else 8):
                with self.assertRaises((ValueError, RuntimeError, NotImplementedError)):
                    gate(*args)

    def test_a3_headers_declare_only(self):
        import re
        for relative in ['native/csrc/launcher.h',
                         'native/include/ascend_moonep/kernels/arch_config.h']:
            text = re.sub(r'//[^\n]*|/\*.*?\*/', '', (PACKAGE / relative).read_text(encoding='utf-8'), flags=re.S)
            self.assertIsNone(re.search(r'\)\s*(?:const\s*)?\{', text), relative)

    def test_duplicate_primary_with_matching_pairs_and_prefix(self):
        R, K = 16, 8
        topk = [[[i] * K] for i in range(R)]
        plans = [dict(dst=[i*K] + [-i*K-k-1 for k in range(1, K)],
                      cu=[0]*i + [K]*(R+1-i), experts=[-1],
                      counts=[1, K-1] + [int(j > i) for j in range(R)],
                      groups=[[0, 0, K-1]], loffs=list(range(i*K+1, i*K+K)))
                 for i in range(R)]
        args = dict(rank=0, S=1, K=K, E=R, B=1, rps=16)
        self.assertEqual(reference.inspect_plan(plans, topk, **args)[0], [])
        # Keep all (primary, duplicate) pairs valid, even the source prefix.
        plans[0].update(groups=[[0, 0, 3], [0, 3, 4]], counts=[2, 7, 0] + [2]*(R-1))
        self.assertEqual(reference.inspect_plan(plans, topk, **args)[0],
                         ['duplicate primary in dedup groups'])

    def test_python_syntax(self):
        for path in PACKAGE.glob('*.py'):
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


if __name__ == '__main__':
    unittest.main(verbosity=2)
