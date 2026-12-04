# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The private Newton capability needed during model authoring."""

import inspect

NEWTON_REVISION = "8cb799e785406b25c800de2a55a0599695e5d3a0"


def require_model_finalizer(builder):
    """Check the bound registration call, without registering or running a callback."""
    hook = getattr(builder, "_add_custom_attribute_model_finalizer", None)
    message = (
        f"i4h_physics requires Newton @ {NEWTON_REVISION} (1.9.0rc1): callable "
        "ModelBuilder._add_custom_attribute_model_finalizer(key, finalizer), with "
        "finalizer(builder, model, custom_attribute) called during model finalization"
    )
    if not callable(hook):
        raise RuntimeError(message)
    try:
        inspect.signature(hook).bind("i4h:capability_probe", lambda builder, model, attribute: None)
    except (TypeError, ValueError) as error:
        raise RuntimeError(message) from error
    return hook
