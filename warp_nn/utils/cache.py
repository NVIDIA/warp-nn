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

"""Global cache of the data (e.g. the output arrays of the forward pass) owned by modules and other objects.

The global cache is organized in sub-caches, one per owner. An owner acquires its sub-cache (see :py:func:`acquire`)
when it is created, and fetches (or creates, on first access) its cached data through it (see :py:meth:`Cache.get`).
Different kinds of data can be cached under the same keys in named groups of the sub-cache (see :py:meth:`Cache.group`).
A sub-cache is released (and its data freed) when its owner is garbage-collected.

The cache can be cleared (see :py:func:`clear`), and disabled (see :py:func:`set_enabled`).
"""

from __future__ import annotations

from typing import Any, TypeVar

import threading
import weakref
from collections.abc import Callable, Hashable


__all__ = ["Cache", "CacheGroup", "acquire", "clear", "is_enabled", "set_enabled"]

T = TypeVar("T")

_registry: dict[int, Cache] = {}  # sub-caches, by owner identity
_registry_lock = threading.Lock()  # serializes registrations (releases are lock-free, see _release)
_enabled: bool = True  # process-wide cache state


class CacheGroup:
    __slots__ = ("_entries",)

    def __init__(self) -> None:
        """Group of cached data of a sub-cache, whose keys are independent of the other groups' keys.

        A sub-cache (:py:class:`Cache`) is itself the default group, but its size (``len``), :py:meth:`values` and
        :py:meth:`clear` also cover its named groups.

        Instances are created by :py:meth:`Cache.group`, and should not be instantiated directly.
        """
        self._entries: dict[Hashable, Any] = {}

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: Hashable, factory: Callable[[], T]) -> T:
        """Fetch the cached data for the given key, or create (and cache) it with the factory if it is not cached.

        If the cache is disabled (see :py:func:`is_enabled`), the cached data is bypassed: the factory is called
        at every invocation, and its result is returned without being cached.

        .. warning::

            When the cache is disabled, new data (e.g. arrays) is created at every invocation,
            so it must not be referenced by CUDA graphs that outlive the invocation.

        :param key: Key of the cached data (e.g. the input shape and data type).
        :param factory: Function (without arguments) that creates the data.

        :return: The cached (or created) data.
        """
        if not _enabled:
            return factory()
        entries = self._entries
        try:
            return entries[key]
        except KeyError:
            pass
        # created outside the except clause, so that the factory errors are not chained to the KeyError
        value = entries[key] = factory()
        return value

    def values(self) -> list[Any]:
        """Get the cached data.

        :return: A list with the cached data, in insertion order.
        """
        return list(self._entries.values())

    def pop(self, key: Hashable) -> None:
        """Remove the cached data for the given key, if it is cached.

        :param key: Key of the cached data.
        """
        self._entries.pop(key, None)

    def clear(self) -> None:
        """Remove all the cached data of the group."""
        self._entries.clear()


class Cache(CacheGroup):
    __slots__ = ("_groups",)

    def __init__(self) -> None:
        """Sub-cache of the global cache, owned by a single object.

        The sub-cache is itself the default group of its cached data: :py:meth:`get`, :py:meth:`pop` and ``in``
        operate on the default group only. Other data (e.g. launch plans or scratch arrays, besides the outputs)
        can be cached under the same keys in named groups (see :py:meth:`group`). The number of entries
        (``len``), :py:meth:`values` and :py:meth:`clear` cover the default group and all the named groups.

        Instances are created by :py:func:`acquire`, and should not be instantiated directly.
        """
        super().__init__()
        self._groups: dict[str, CacheGroup] = {}

    def __len__(self) -> int:
        return len(self._entries) + sum(len(group) for group in list(self._groups.values()))

    def group(self, name: str) -> CacheGroup:
        """Get a named group of the sub-cache, creating it on first request.

        The keys of a group are independent of the keys of the default group and of the other groups.
        The group is valid for the lifetime of the sub-cache (clearing the sub-cache empties it, but keeps it),
        so it can be fetched once (e.g. when the owner is created) and kept for fast access.

        :param name: Name of the group (e.g. ``"plan"``).

        :return: The group with the given name.
        """
        group = self._groups.get(name)
        if group is None:
            # atomic insertion: concurrent first requests get the same group (none is orphaned from clearing)
            group = self._groups.setdefault(name, CacheGroup())
        return group

    def values(self) -> list[Any]:
        """Get the cached data of the default group and of all the named groups.

        :return: A list with the cached data of the default group, followed by that of the named groups
            (in creation order of the groups), each in insertion order.
        """
        values = super().values()
        for group in list(self._groups.values()):
            values.extend(group.values())
        return values

    def clear(self) -> None:
        """Remove all the cached data of the sub-cache (default and named groups, which stay valid)."""
        super().clear()
        for group in list(self._groups.values()):
            group.clear()


def acquire(owner: object) -> Cache:
    """Acquire the sub-cache of an owner, registering it in the global cache on first acquisition.

    The sub-cache is identified by the owner's identity (:py:func:`id`), so successive acquisitions for the same owner
    return the same sub-cache. The sub-cache is released from the global cache (and its cached data freed)
    when the owner is garbage-collected.

    :param owner: Object owning the sub-cache (e.g. a module). It must support weak references.

    :return: The sub-cache of the owner.

    :raises TypeError: If the owner does not support weak references.
    """
    owner_id = id(owner)
    with _registry_lock:
        sub_cache = _registry.get(owner_id)
        if sub_cache is None:
            # an identity is only reused after the object is garbage-collected, by which time its sub-cache
            # has been released by the finalizer (which must not hold a strong reference to the owner)
            finalizer = weakref.finalize(owner, _release, owner_id)
            finalizer.atexit = False  # don't free (e.g. device) data during interpreter shutdown
            sub_cache = _registry[owner_id] = Cache()
    return sub_cache


def _release(owner_id: int) -> None:
    # lock-free (dict.pop is atomic): the finalizer can run during a garbage collection triggered while the
    # registry lock is held by the same thread (e.g. within acquire), so taking the lock here could deadlock
    _registry.pop(owner_id, None)


def clear(owner: object | None = None) -> None:
    """Remove the cached data of an owner, or of all the owners.

    The sub-caches stay registered (i.e. sub-caches already acquired remain valid), only their data is removed.

    .. warning::

        The removed data (e.g. arrays) is freed, so it must not be referenced by CUDA graphs captured before clearing.

    :param owner: Object whose cached data is removed. If ``None``, the cached data of all the owners is removed.
    """
    with _registry_lock:
        sub_caches = list(_registry.values()) if owner is None else [_registry.get(id(owner))]
    for sub_cache in sub_caches:
        if sub_cache is not None:
            sub_cache.clear()


def is_enabled() -> bool:
    """Whether the cache is enabled.

    :return: Whether the cache is enabled.
    """
    return _enabled


def set_enabled(enabled: bool) -> None:
    """Enable or disable the cache process-wide.

    While disabled, the cached data is bypassed (see :py:meth:`Cache.get`). Data already cached is kept.

    :param enabled: Whether to enable (true) or disable (false) the cache.
    """
    global _enabled
    _enabled = bool(enabled)
