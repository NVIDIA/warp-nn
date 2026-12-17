# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

import gc
import threading

import warp as wp

from warp_nn import nn
from warp_nn.utils import cache


class Owner:
    pass


@pytest.fixture(autouse=True)
def restore_enabled():
    yield
    cache.set_enabled(True)


def test_acquire(capsys):
    owner, other = Owner(), Owner()
    sub_cache = cache.acquire(owner)
    assert isinstance(sub_cache, cache.Cache)
    # the same owner always gets the same sub-cache, and different owners get different sub-caches
    assert cache.acquire(owner) is sub_cache
    assert cache.acquire(other) is not sub_cache
    assert id(owner) in cache._registry
    # owners must support weak references
    with pytest.raises(TypeError):
        cache.acquire(object())


def test_release_on_garbage_collection(capsys):
    owner = Owner()
    sub_cache = cache.acquire(owner)
    owner_id = id(owner)
    sub_cache.get("key", lambda: "value")
    del owner
    gc.collect()
    # the sub-cache is released when its owner is collected (so a new owner reusing its identity starts empty)
    assert owner_id not in cache._registry


def test_release_during_acquire(capsys, monkeypatch):
    # a garbage collection triggered while acquiring (registry lock held) releases a collected owner without deadlock
    owner = Owner()
    owner.cycle = owner  # only collectable by the cycle collector
    cache.acquire(owner)
    owner_id = id(owner)
    del owner
    init = cache.Cache.__init__

    def collecting_init(self):
        gc.collect()
        init(self)

    monkeypatch.setattr(cache.Cache, "__init__", collecting_init)
    thread = threading.Thread(target=cache.acquire, args=(Owner(),), daemon=True)
    thread.start()
    thread.join(timeout=10.0)
    assert not thread.is_alive(), "deadlock"
    assert owner_id not in cache._registry


def test_get(capsys):
    sub_cache = cache.acquire(owner := Owner())
    calls = []

    def factory():
        calls.append(None)
        return object()

    # the factory is only called on cache misses
    value = sub_cache.get("a", factory)
    assert sub_cache.get("a", factory) is value
    assert len(calls) == 1
    assert sub_cache.get("b", factory) is not value
    assert len(calls) == 2
    assert "a" in sub_cache and "b" in sub_cache and "c" not in sub_cache
    assert len(sub_cache) == 2
    assert sub_cache.values() == [value, sub_cache.get("b", factory)]
    # nothing is cached if the factory raises
    with pytest.raises(RuntimeError):
        sub_cache.get("c", lambda: (_ for _ in ()).throw(RuntimeError()))
    assert "c" not in sub_cache
    del owner


def test_pop_and_clear(capsys):
    owner, other = Owner(), Owner()
    sub_cache, other_cache = cache.acquire(owner), cache.acquire(other)
    for c in (sub_cache, other_cache):
        c.get("a", object)
        c.get("b", object)
    # remove a single entry (missing keys are ignored)
    sub_cache.pop("a")
    sub_cache.pop("missing")
    assert "a" not in sub_cache and "b" in sub_cache
    # clear a single sub-cache
    sub_cache.clear()
    assert len(sub_cache) == 0 and len(other_cache) == 2
    # clear the sub-cache of an owner
    sub_cache.get("a", object)
    cache.clear(owner)
    assert len(sub_cache) == 0 and len(other_cache) == 2
    cache.clear(Owner())  # owners without sub-cache are ignored
    # clear all the sub-caches, which stay registered
    sub_cache.get("a", object)
    cache.clear()
    assert len(sub_cache) == 0 and len(other_cache) == 0
    assert cache.acquire(owner) is sub_cache and cache.acquire(other) is other_cache


def test_set_enabled(capsys):
    sub_cache = cache.acquire(owner := Owner())
    value = sub_cache.get("a", object)
    assert cache.is_enabled()
    cache.set_enabled(False)
    assert not cache.is_enabled()
    # while disabled, the factory is called at every invocation and nothing is read from or written to the cache
    assert sub_cache.get("a", object) is not value
    first = sub_cache.get("b", object)
    assert sub_cache.get("b", object) is not first
    assert "b" not in sub_cache
    # data cached before disabling is kept
    cache.set_enabled(True)
    assert sub_cache.get("a", object) is value
    del owner


def test_groups(capsys):
    sub_cache = cache.acquire(owner := Owner())
    plans = sub_cache.group("plan")
    assert isinstance(plans, cache.CacheGroup)
    # the same name always gets the same group, and different names get different groups
    assert sub_cache.group("plan") is plans
    scratch = sub_cache.group("scratch")
    assert scratch is not plans
    # the same key holds different data in the default group and in each named group
    output, plan, buffer = sub_cache.get("a", object), plans.get("a", object), scratch.get("a", object)
    assert len({id(output), id(plan), id(buffer)}) == 3
    assert sub_cache.get("a", object) is output and plans.get("a", object) is plan
    # the sub-cache accessors operate on the default group only
    plans.get("b", object)
    assert "a" in sub_cache and "b" not in sub_cache and "b" in plans
    assert len(plans) == 2 and len(scratch) == 1
    # ... but its size and values cover all the groups (default group first, then groups in creation order)
    assert len(sub_cache) == 4
    assert sub_cache.values() == [output, plan, plans.get("b", object), buffer]
    # a group's entries are removed independently of the other groups
    plans.pop("a")
    assert "a" not in plans and "a" in sub_cache and "a" in scratch
    sub_cache.pop("a")
    assert "a" not in sub_cache and "a" in scratch
    plans.clear()
    assert len(plans) == 0 and len(sub_cache) == 1
    del owner


def test_groups_get_factory_error(capsys):
    plans = cache.acquire(owner := Owner()).group("plan")

    def failing():
        raise RuntimeError("factory")

    # nothing is cached if the factory raises, and its error is not chained to the key lookup
    with pytest.raises(RuntimeError) as info:
        plans.get("a", failing)
    assert "a" not in plans
    assert info.value.__context__ is None
    del owner


def test_groups_clear(capsys):
    owner = Owner()
    sub_cache = cache.acquire(owner)
    plans = sub_cache.group("plan")
    sub_cache.get("a", object)
    plan = plans.get("a", object)
    # clearing the sub-cache empties its groups in place: groups fetched before remain valid
    sub_cache.clear()
    assert len(sub_cache) == 0 and len(plans) == 0
    assert sub_cache.group("plan") is plans
    assert plans.get("a", object) is not plan
    assert len(sub_cache) == 1
    # ... as does clearing the cache of the owner, or of all the owners
    cache.clear(owner)
    assert len(plans) == 0
    plans.get("a", object)
    cache.clear()
    assert len(plans) == 0
    del owner


def test_groups_concurrent_creation(capsys):
    sub_cache = cache.acquire(owner := Owner())
    barrier = threading.Barrier(8)
    groups = []

    def request():
        barrier.wait()
        groups.append(sub_cache.group("plan"))

    threads = [threading.Thread(target=request) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # concurrent first requests get the same group
    assert all(group is sub_cache.group("plan") for group in groups)
    del owner


@pytest.mark.parametrize("method", ["clear", "values", "__len__"])
def test_groups_created_while_walking(capsys, monkeypatch, method):
    # a group created (e.g. by another thread) while the groups are walked neither interrupts the walk nor skips groups
    sub_cache = cache.acquire(owner := Owner())
    first, second = sub_cache.group("first"), sub_cache.group("second")
    values = [first.get("a", object), second.get("a", object)]
    original = getattr(cache.CacheGroup, method)
    created = []

    def create_group_once(self):
        if self is first and not created:
            created.append(sub_cache.group("created"))
        return original(self)

    monkeypatch.setattr(cache.CacheGroup, method, create_group_once)
    if method == "clear":
        sub_cache.clear()
        assert len(first) == 0
        assert len(second) == 0
    elif method == "values":
        assert sub_cache.values() == values
    else:
        assert len(sub_cache) == 2
    # the group was created during the walk
    assert created == [sub_cache.group("created")]
    del owner


@pytest.mark.parametrize("module", [nn.ReduceMean(axes=(1,)), nn.BatchNorm(4)], ids=["reduce", "batch_norm"])
def test_module_groups(capsys, module):
    # modules keep their outputs in the "output" group, and other data (e.g. launch plans, statistics) in other groups
    module = module.to("cpu")
    input = wp.ones((3, 4), dtype=wp.float32, device="cpu")
    module(input)
    assert len(module.cache.values()) > len(module.cache.group("output")) > 0
    assert len(module.cache._entries) == 0  # nothing in the default group
    # moving the module to another device empties its groups (kept by the module)
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    module.to("cuda")
    assert len(module.cache) == 0
    output = module(wp.ones((3, 4), dtype=wp.float32, device="cuda"))
    assert output.device.is_cuda
    assert all(value.device.is_cuda for value in module.cache.values() if isinstance(value, wp.array))


def test_groups_set_enabled(capsys):
    plans = cache.acquire(owner := Owner()).group("plan")
    value = plans.get("a", object)
    # while disabled, groups bypass the cached data as the default group does
    cache.set_enabled(False)
    assert plans.get("a", object) is not value
    assert plans.get("b", object) is not plans.get("b", object)
    assert "b" not in plans
    cache.set_enabled(True)
    assert plans.get("a", object) is value
    del owner


def test_module_cache(capsys):
    module = nn.ReLU().to("cpu")
    assert module.cache is cache.acquire(module)
    # re-initializing keeps the same sub-cache
    sub_cache = module.cache
    nn.Module.__init__(module)
    assert module.cache is sub_cache
    input = wp.ones((2, 4), dtype=wp.float32, device="cpu")
    output = module(input)
    assert module(input) is output
    assert module.cache.group("output").values() == [output]
    # disabling the cache allocates a new output array at every call
    cache.set_enabled(False)
    uncached = module(input)
    assert uncached is not output and module(input) is not uncached
    assert (uncached.numpy() == output.numpy()).all()
    cache.set_enabled(True)
    assert module(input) is output
    # clearing the cache of the module allocates a new output array
    cache.clear(module)
    assert module(input) is not output
