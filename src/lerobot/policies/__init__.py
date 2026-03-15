# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

__all__ = [
    "ACTConfig",
    "DiffusionConfig",
    "PI0Config",
    "PI05Config",
    "SmolVLAConfig",
    "TDMPCConfig",
    "VQBeTConfig",
    "GrootConfig",
    "SmolVLANewLineProcessor",
]

_LAZY_IMPORTS = {
    "ACTConfig": ".act.configuration_act",
    "DiffusionConfig": ".diffusion.configuration_diffusion",
    "GrootConfig": ".groot.configuration_groot",
    "PI0Config": ".pi0.configuration_pi0",
    "PI05Config": ".pi05.configuration_pi05",
    "SmolVLAConfig": ".smolvla.configuration_smolvla",
    "SmolVLANewLineProcessor": ".smolvla.processor_smolvla",
    "TDMPCConfig": ".tdmpc.configuration_tdmpc",
    "VQBeTConfig": ".vqbet.configuration_vqbet",
}

if TYPE_CHECKING:
    from .act.configuration_act import ACTConfig
    from .diffusion.configuration_diffusion import DiffusionConfig
    from .groot.configuration_groot import GrootConfig
    from .pi0.configuration_pi0 import PI0Config
    from .pi05.configuration_pi05 import PI05Config
    from .smolvla.configuration_smolvla import SmolVLAConfig
    from .smolvla.processor_smolvla import SmolVLANewLineProcessor
    from .tdmpc.configuration_tdmpc import TDMPCConfig
    from .vqbet.configuration_vqbet import VQBeTConfig


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_LAZY_IMPORTS[name], __name__)
    return getattr(module, name)
