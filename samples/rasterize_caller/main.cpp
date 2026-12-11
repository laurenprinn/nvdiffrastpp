// Separately built caller of nvdiffrastpp's exported rasterize_with_options().
//
// The call passes two tuples by value into nvdiffrastpp:
//   - `options`, an empty std::tuple<>.
//   - `resolution`, a std::tuple<int, int>. In MSVC it derives from
//     std::tuple<int>, which derives from the empty std::tuple<>.
//
// Whether tuple<>'s copy constructor is user-provided (14.11, 14.13+) or
// implicitly defaulted (14.12.25827) decides whether every std::tuple is
// trivially copyable, and therefore whether x64 passes each tuple as a
// pointer to a temporary or directly in a register.
//
// Build this project and nvdiffrastpp with the same toolset and the output
// shape matches the requested resolution. Build them with 14.11 and 14.12 on
// opposite sides and they still link (same decorated name), but disagree on
// how both tuples are passed. The empty `options` tuple holds no data, so the
// disagreement over it is harmless; the disagreement over `resolution` is not.

#include <cstdio>
#include <exception>
#include <tuple>

#include "../../torch/ops.h"

int main()
{
    const int height = 256;
    const int width = 512;

    try
    {
        torch::Device device(torch::kCUDA, 0);
        RasterizeCudaContext ctx(device);

        // One triangle, instanced mode: pos is [minibatch, num_vertices, 4].
        torch::Tensor pos = torch::tensor(
            { -0.8f, -0.8f, 0.0f, 1.0f,
               0.8f, -0.8f, 0.0f, 1.0f,
               0.0f,  0.8f, 0.0f, 1.0f },
            torch::TensorOptions().dtype(torch::kFloat32).device(device)).reshape({ 1, 3, 4 });
        torch::Tensor tri = torch::tensor(
            { 0, 1, 2 },
            torch::TensorOptions().dtype(torch::kInt32).device(device)).reshape({ 1, 3 });

        // rasterize() calls ranges.size(0), so pass an empty tensor rather
        // than relying on the undefined default.
        torch::Tensor ranges = torch::empty({ 0, 2 }, torch::TensorOptions().dtype(torch::kInt32));

        std::tuple<int, int> resolution(height, width);
        std::tuple<> options;
        std::printf("caller passes resolution = %d x %d and an empty options tuple\n", std::get<0>(resolution), std::get<1>(resolution));

        torch::autograd::variable_list out = rasterize_with_options(&ctx, pos, tri, resolution, options, ranges);

        auto sizes = out[0].sizes();
        std::printf("callee produced output shape = [%lld, %lld, %lld, %lld]\n",
            (long long)sizes[0], (long long)sizes[1], (long long)sizes[2], (long long)sizes[3]);

        if (sizes[1] != height || sizes[2] != width)
        {
            std::printf("MISMATCH: callee did not see the resolution the caller passed\n");
            return 1;
        }

        std::printf("OK\n");
        return 0;
    }
    catch (const std::exception& e)
    {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
}
