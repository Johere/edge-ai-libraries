# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Video memory build, ported from the dev repo; see dev-docs/porting-map.md.

All captions of a video -> one authoritative in-memory `VideoState`, built in phases and
rendered once:

  phases.py         Phase 1 skeleton (cast, chapters, scenes), Phase 2 events and relations
  entity_repair.py  Phase 3: entity identity repair from frames
  state.py          VideoState (scenes / entities / events / relations) + mechanical repair
  render.py         VideoState -> state / query index JSON
  build.py          the phases with checkpoints
"""
