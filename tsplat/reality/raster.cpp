// CPU triangle walker for the three passes of traffic reconstruction. All input is
// contiguous arrays supplied by raster.py. Pixel centres are at integer coordinates.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using byte = std::uint8_t;
template <bool stagger=false, class Fragment>
void walk(int w, int h, int count, const float* p, const int* tri, int oriented, Fragment fragment) {
    for (int i = 0; i < count; ++i, tri += 3) {
        const float* a = p + tri[0]*3;
        const float* b = p + tri[1]*3;
        const float* c = p + tri[2]*3;
        if (!(std::min({a[2], b[2], c[2]}) > 0)) continue;
        constexpr float jitter = stagger ? .25f : 0.f;
        float xmin = std::max(0.f, std::min({a[0], b[0], c[0]}) - jitter);
        float ymin = std::max(0.f, std::min({a[1], b[1], c[1]}));
        float xmax = std::min(w-1.f, std::max({a[0], b[0], c[0]}) + jitter);
        float ymax = std::min(h-1.f, std::max({a[1], b[1], c[1]}));
        if (xmin > xmax || ymin > ymax) continue;
        int x0 = int(std::ceil(xmin)), y0 = int(std::ceil(ymin));
        int x1 = int(xmax), y1 = int(ymax);
        float bx = b[0]-a[0], by = b[1]-a[1], cx = c[0]-a[0], cy = c[1]-a[1];
        float det = bx*cy - by*cx;
        if (std::abs(det) < 1e-8f || (i < oriented && det < 0)) continue;
        float inv = 1.f / det;
        float dx = cy*inv, dy = -cx*inv, ex = -by*inv, ey = bx*inv;
        float da = 1.f/a[2], db = 1.f/b[2], dc = 1.f/c[2];
        constexpr float tol = 0.00005f;
        for (int y=y0; y<=y1; ++y) {
            float left = (x0-a[0]) + ((y & 1) ? jitter : -jitter);
            float lb = dx*left + dy*(y-a[1]);
            float lc = ex*left + ey*(y-a[1]);
            for (int x=x0; x<=x1; ++x, lb+=dx, lc+=ex) {
                float la = 1-lb-lc;
                if (std::min({la,lb,lc}) < -tol) continue;
                float z = 1.f/(la*da + lb*db + lc*dc);
                fragment(y*w+x, tri, z, la*da*z, lb*db*z, lc*dc*z);
            }
        }
    }
}

float mix(const float* v, int stride, const int* t, float a, float b, float c) {
    return a*v[stride*t[0]] + b*v[stride*t[1]] + c*v[stride*t[2]];
}
} // namespace

extern "C" void depth(int w, int h, int count, const float* p, const int* tri, float* buffer) {
    walk(w, h, count, p, tri, 0, [&](int j, const int*, float z, float, float, float) {
        buffer[j] = std::min(buffer[j], z);
    });
}

// Inverse texture mapping. Rasterizing in UV coordinates yields a reusable map
// from texels to positions and normals on the fitted surface.
extern "C" void unwrap(int w, int h, int count, const float* p, const int* tri,
                       const float* attr, float* out) {
    walk(w, h, count, p, tri, 0, [&](int j, const int* t, float, float a, float b, float c) {
        for (int i=0; i<6; ++i) out[6*j+i] = mix(attr+i, 6, t, a, b, c);
    });
}

template <bool stagger>
void shade(int w, int h, int count, const float* p, const int* tri,
                     const float* attr, int tw, int th, const byte* texture,
                     float* buffer, byte* color, int oriented) {
    walk<stagger>(w, h, count, p, tri, oriented, [&](int j, const int* t, float z, float a, float b, float c) {
        if (!(z < buffer[j])) return;
        buffer[j] = z;
        float u = std::clamp(mix(attr, 4, t, a,b,c), 0.f, tw-1.f);
        float v = std::clamp(mix(attr+1, 4, t, a,b,c), 0.f, th-1.f);
        float gain = mix(attr+2, 4, t, a,b,c);
        float glint = mix(attr+3, 4, t, a,b,c);
        int x = std::min(int(u), tw-2), y = std::min(int(v), th-2);
        u -= x;
        v -= y;
        const byte* pix = texture + 3*(y*tw+x);
        for (int i=0; i<3; ++i) {
            float up = pix[i] + u*(pix[i+3]-pix[i]);
            float low = pix[tw*3+i] + u*(pix[tw*3+i+3]-pix[tw*3+i]);
            float val = gain*(up + v*(low-up)) + glint;
            color[3*j+i] = byte(std::clamp(val+.5f, 0.f, 255.f));
        }
    });
}

extern "C" void draw(int w, int h, int count, const float* p, const int* tri,
                     const float* attr, int tw, int th, const byte* texture,
                     float* buffer, byte* color, int oriented) {
    shade<false>(w,h,count,p,tri,attr,tw,th,texture,buffer,color,oriented);
}

extern "C" void staggered(int w, int h, int count, const float* p, const int* tri,
                     const float* attr, int tw, int th, const byte* texture,
                     float* buffer, byte* color, int oriented) {
    shade<true>(w,h,count,p,tri,attr,tw,th,texture,buffer,color,oriented);
}
