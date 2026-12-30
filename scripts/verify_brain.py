# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors

#!/usr/bin/env python3
"""
verify_brain.py — Diagnostic script to verify BRAIN SDK linkage.

Run this BEFORE starting app.py to confirm BRAIN SDK is properly linked.
"""
import sys
import os

print("=" * 70)
print("BRAIN SDK Linkage Diagnostic")
print("=" * 70)

# Check 1: Is BRAIN_SDK directory on sys.path?
print("\n[1] PYTHONPATH check:")
print(f"    sys.path entries containing 'BRAIN':")
brain_paths = [p for p in sys.path if 'BRAIN' in p.upper()]
if brain_paths:
    for p in brain_paths:
        print(f"    ✓ {p}")
else:
    print(f"    ✗ No BRAIN paths in sys.path")
    print(f"    → Fix: export PYTHONPATH=\"/path/to/BRAIN_SDK:$PYTHONPATH\"")

# Check 2: Try importing from brain.core
print("\n[2] Import check (brain.core.mesh):")
try:
    from brain.core.mesh import TreeRootMesh
    print(f"    ✓ TreeRootMesh imported successfully")
    print(f"    ✓ Module location: {TreeRootMesh.__module__}")
except ImportError as e:
    print(f"    ✗ Import failed: {e}")
    print(f"    → Try: from BRAIN_SDK.brain.core.mesh import TreeRootMesh")

# Check 3: Try alternate import path
print("\n[3] Alternate import (BRAIN_SDK.brain.core.mesh):")
try:
    from brain.core.mesh import TreeRootMesh as TRM2
    print(f"    ✓ TreeRootMesh imported via BRAIN_SDK prefix")
except ImportError as e:
    print(f"    ✗ Import failed: {e}")

# Check 4: Try AdaptiveParameter
print("\n[4] AdaptiveParameter import:")
try:
    from brain.core.types import AdaptiveParameter
    print(f"    ✓ AdaptiveParameter imported")
    # Try creating one
    param = AdaptiveParameter("test", "separation", 0.0, 1.0, 0.5, 0.5)
    print(f"    ✓ AdaptiveParameter instantiated: value={param.value}")
except Exception as e:
    print(f"    ✗ Failed: {e}")

# Check 5: Instantiate TreeRootMesh
print("\n[5] TreeRootMesh instantiation:")
try:
    from brain.core.mesh import TreeRootMesh
    mesh = TreeRootMesh()
    print(f"    ✓ TreeRootMesh instantiated")
    print(f"    ✓ Has 'vnis' attribute: {hasattr(mesh, 'vnis')}")
    print(f"    ✓ Has 'refine' method: {hasattr(mesh, 'refine')}")
    print(f"    ✓ Has 'record_turn_outcome' method: {hasattr(mesh, 'record_turn_outcome')}")
except Exception as e:
    print(f"    ✗ Failed: {e}")

# Check 6: Test DANGBridge with real BRAIN
print("\n[6] DANGBridge integration test:")
try:
    from brain.core.mesh import TreeRootMesh
    from dangbridge import DANGBridge, BRAIN_AVAILABLE
    print(f"    ✓ BRAIN_AVAILABLE = {BRAIN_AVAILABLE}")
    
    if BRAIN_AVAILABLE:
        mesh = TreeRootMesh()
        dang = DANGBridge(mesh=mesh)
        print(f"    ✓ DANGBridge initialized with real TreeRootMesh")
        print(f"    ✓ Mesh type: {type(dang.mesh).__name__}")
    else:
        print(f"    ✗ BRAIN_AVAILABLE is False — check imports")
except Exception as e:
    print(f"    ✗ Failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("Diagnostic complete.")
print("=" * 70)
