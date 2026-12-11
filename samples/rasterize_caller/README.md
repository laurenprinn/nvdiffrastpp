# rasterize_caller: tuple<> ABI break across the nvdiffrastpp boundary

This sample is a separately built executable that links `nvdiffrastpp.lib` and calls the exported

```cpp
torch::autograd::variable_list rasterize_with_options(RasterizeBaseContext* glctx, torch::Tensor pos, torch::Tensor tri,
                                                      std::tuple<int, int> resolution, std::tuple<> options,
                                                      torch::Tensor ranges, bool grad_db);
```

from `torch/ops.h`, which is defined out of line in `torch/ops.cpp` (it forwards to `rasterize()`). The caller
(`main.cpp`) passes `std::tuple<>()` as `options` together with the resolution. The caller and the callee
(`nvdiffrastpp.lib`) can be compiled with different MSVC toolset versions.

## Why this boundary is affected

In the MSVC STL every `std::tuple` has the empty `std::tuple<>` as its innermost base: `std::tuple<int, int>`
privately derives from `std::tuple<int>`, which derives from `std::tuple<>`. The copy constructor of `tuple<>`
decides whether every `std::tuple` is trivially copyable:

| Toolset | `tuple<>` copy constructor | Tuples trivially copyable | x64 passes each tuple argument as |
|---|---|---|---|
| 14.11.25503 (VS 2017 15.4) and earlier | user-provided | no | pointer to a caller-owned temporary |
| 14.12.25827 (VS 2017 15.5) | removed, so implicitly defaulted | yes | the bytes of the value, in a register |
| 14.13 (VS 2017 15.6) and later | restored "for binary compatibility" | no | pointer to a caller-owned temporary |

The decorated name of `rasterize_with_options` is the same in every case, so the linker cannot catch a mismatch.

Both tuple arguments are affected, with different consequences:

- `options` (`std::tuple<>`): the two sides disagree on whether its slot holds a pointer or a byte, but the
  object has no data and the callee never reads it, so this disagreement does nothing on its own. It still takes
  exactly one argument slot, so the arguments after it stay aligned.
- `resolution` (`std::tuple<int, int>`): its `tuple<>` base makes it trivially copyable or not, and here the
  callee does read the slot, either as the values or as a pointer to them. This is where the break shows up.

## Scenarios

Both projects default to 14.11.25503 through `Directory.Build.props` at the repository root. Override one side
with `/p:NdrCallerToolsVersion=` or `/p:NdrCalleeToolsVersion=`.

| Caller (`rasterize_caller`) | Callee (`nvdiffrastpp`) | Expected result |
|---|---|---|
| 14.11.25503 | 14.11.25503 | Output shape `[1, 256, 512, 4]`, prints `OK` |
| **14.12.25827** | 14.11.25503 | Caller puts the resolution values in the register; callee dereferences them as a pointer. Access violation (`0xC0000005`) |
| 14.11.25503 | **14.12.25827** | Caller passes a pointer; callee reads the pointer's bits as height and width. No crash at the call; garbage resolution, then a failure or wrong output further in |

```
msbuild nvdiffrastpp.sln /p:Configuration=Debug /p:Platform=x64 /p:NdrCallerToolsVersion=14.12.25827
x64\Debug\rasterize_caller.exe
```

The same mechanism was checked outside nvdiffrastpp with the MSVC 14.44 STL, simulating the 14.12 side by
defaulting `tuple<>`'s copy constructor in a copy of `<tuple>`. Calls across a DLL boundary taking
`(void*, std::tuple<int, int>, std::tuple<>, int)` crashed with `0xC0000005` when only the caller used the
defaulted constructor, and read `125 x -862978960` instead of `256 x 512` when only the callee did. A call taking
`(void*, std::tuple<>, int, int)` returned the correct result in both mixed cases.

## Requirements and caveats

- VS 2017 15.5 or later with the side-by-side **VC++ 2017 version 15.4 v14.11 toolset** component, plus the
  14.12.25827 toolset, Windows SDK 10.0.16299.0, CUDA, and a LibTorch build whose headers compile with the
  toolsets above. Point `TORCH_INCLUDE`/`TORCH_LIB` (or the `_DEBUG_` variants) at it, as the original project does.
- `WholeProgramOptimization` is disabled on both projects. With `/GL`, objects from different compiler versions
  are rejected at link time (C1047), which turns the runtime break into a build break.
- MSVC only supports linking objects with a linker at least as new as the newest compiler that produced them.
  The executable is linked by the caller's toolset, so the "callee upgraded" row links 14.12 objects with the
  14.11 linker. That is outside the supported matrix; the ABI disagreement itself does not depend on the linker.
