// Optional CPU loops over buffers allocated and validated by terrain.py and
// verge.py. OpenCV still owns camera sampling, interpolation and JPEG encoding.
// Compile without floating-point contraction to preserve the reduction order.
#include <algorithm>
#include <cstddef>
#include <cstdint>

using Byte = std::uint8_t;

// Broadcast the same short quadratic over all elevation hypotheses without
// materializing the two intermediate height-by-image tensors.
extern "C" void project(float *out, const float *base, const float *slope, const float *curve,
                        const float *levels, int num_levels, int size) {
    for (int l = 0; l < num_levels; ++l) {
        const float h = levels[l];
        for (int i = 0; i < size; ++i)
            out[i] = base[i] + h * (slope[i] + h * curve[i]);
        out += size;
    }
}

// Seven-row contrast at a fixed lateral coordinate. A mask value of 1 means
// visible. Three zero rows separate consecutive panels, so the first and last
// five rows cannot have the required six votes. Keep the two divisions by
// seven to match the separately rounded normalized box filters.
extern "C" void vote(const Byte *raw, const Byte *mask, int rows, int cols, int num_levels, int stride,
                     float *count, float *sum, float *power) {
    for (int level = 0; level < num_levels; ++level) {
        const auto offset = std::size_t(level) * stride;
        for (int k = 5 * cols; k < (rows - 5) * cols; ++k) {
            if (!mask[k]) continue;
            const Byte *m = mask + k;
            const Byte *p = raw + k;
            const int z = m[-3*cols] + m[-2*cols] + m[-cols] + 1 + m[cols] + m[2*cols] + m[3*cols];
            if (z < 6) continue;
            int amount = p[-3*cols] + p[-2*cols] + p[-cols] + p[0] + p[cols] + p[2*cols] + p[3*cols];
            if (z == 6) {
                for (int t = -3; t <= 3; ++t)
                    if (!m[t*cols]) amount -= p[t*cols];
            }
            const float mean = (float(amount) / 7.0f) / (float(z) / 7.0f);
            const float residual = std::clamp(float(p[0]) - mean, -24.0f, 24.0f);
            count[offset + k] += 1;
            sum[offset + k] += residual;
            power[offset + k] += residual * residual;
        }
        raw += rows * cols;
        mask += rows * cols;
    }
}

// Blend directly into the destination strip. There is no temporary
// three-channel alpha image or floating-point product image.
extern "C" void overlay(float *out, const Byte *rgb, const float *alpha, int rows, int cols, int pitch) {
    for (int j = 0; j < rows; ++j) {
        float *dst = out + std::size_t(j) * pitch;
        for (int i = 0; i < cols; ++i) {
            dst[3*i]     += rgb[3*i]     * alpha[i];
            dst[3*i + 1] += rgb[3*i + 1] * alpha[i];
            dst[3*i + 2] += rgb[3*i + 2] * alpha[i];
        }
        rgb += cols * 3;
        alpha += cols;
    }
}

// Replace the first weakest observation, preserving the original tie rule.
extern "C" void choose(float *scores, Byte *values, const float *weights, const Byte *colors,
                       int rows, int cols, int pitch) {
    for (int j = 0; j < rows; ++j) {
        float *best = scores + std::size_t(j) * 5 * pitch;
        Byte *rgb = values + std::size_t(j) * 15 * pitch;
        for (int i = 0; i < cols; ++i) {
            if (weights[i] <= 0) continue;
            const int pos = 5 * i;
            int k = pos;
            for (int a = pos + 1; a < pos + 5; ++a)
                if (best[a] < best[k]) k = a;
            if (weights[i] > best[k]) {
                best[k] = weights[i];
                for (int ch = 0; ch < 3; ++ch) rgb[3*k + ch] = colors[3*i + ch];
            }
        }
        weights += cols;
        colors += 3 * cols;
    }
}

// Sort only non-sentinel observations in each small window. A genuine 255
// value sorts last and is restored using the independently measured count.
extern "C" void median(const Byte *values, const Byte *count, int slots, int size,
                       float *colors, float *spread) {
    for (int i = 0; i < size; ++i) {
        const int n = int(count[i]);
        const int last = std::max(n - 1, 0);
        int width = 0;
        for (int ch = 0; ch < 3; ++ch) {
            Byte ordered[64];
            int len = 0;
            for (int s = 0; s < slots; ++s) {
                const auto c = values[3*s + ch];
                if (c == 255) continue;
                int k = len++;
                while (k > 0 && ordered[k - 1] > c) {
                    ordered[k] = ordered[k - 1];
                    --k;
                }
                ordered[k] = c;
            }
            while (len <= last) ordered[len++] = 255;
            colors[3*i + ch] = 0.5f * (ordered[last / 2] + ordered[n / 2]);
            width += ordered[last * 3 / 4] - ordered[last / 4];
        }
        spread[i] = width / 3.0f;
        values += slots * 3;
    }
}
