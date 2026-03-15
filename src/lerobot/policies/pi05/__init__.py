#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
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

from importlib import import_module
from typing import TYPE_CHECKING

__all__ = ["PI05Config", "PI05Policy", "make_pi05_pre_post_processors"]

_LAZY_IMPORTS = {
    "PI05Config": ".configuration_pi05",
    "PI05Policy": ".modeling_pi05",
    "make_pi05_pre_post_processors": ".processor_pi05",
}

if TYPE_CHECKING:
    from .configuration_pi05 import PI05Config
    from .modeling_pi05 import PI05Policy
    from .processor_pi05 import make_pi05_pre_post_processors


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_LAZY_IMPORTS[name], __name__)
    return getattr(module, name)
