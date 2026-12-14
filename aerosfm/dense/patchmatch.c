/* PatchMatch multi view stereo (red black propagation, slanted planes).
 *
 * For a reference pixel p with depth z0 and plane normal n, a window pixel q
 * maps into source image s as
 *     q_s ~ A_s q + b_s * (n . ray(q)) / (z0 * n . ray(p))
 * with A_s = K_s R K_r^-1 and b_s = K_s t. Cost is 1 minus a bilaterally
 * weighted normalized cross correlation, averaged over the best two sources.
 * They are picked pixel by pixel, so a source that cannot see a pixel drops out.
 *
 * Geometric consistency (optional, as in COLMAP and ACMM): given the sources'
 * own depth maps, a hypothesis is also charged for the distance by which the
 * pixel fails to come back to itself: ref -> source at depth z, then from the
 * source at the source's depth back to the ref. The way back is
 *     p_r ~ z_s * B_s [x_s, y_s, 1] + d_s,  B_s = K_r R^T K_s^-1, d_s = -K_r R^T t
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define HALF 3
#define NS (4 * HALF * HALF)          /* 36 samples: offsets -5,-3,-1,1,3,5 */
#define MAX_SRC 8
#define BAD 2.0f
#define GEO_CAP 3.0f                  /* pixels; also charged when unknown */

typedef struct {
    int w, h, n_src;
    const float *ref, *src, *A, *b;
    float fx, fy, cx, cy;
    const float *sdepth, *B, *d;      /* NULL for photometry only */
    float geo_weight;
} Ctx;

typedef struct {
    float val[NS], wt[NS], dx[NS], dy[NS];
    float wsum, mean, var;
    int u, v;
} Patch;

static inline uint32_t rnd(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *s = x;
}
static inline float frand(uint32_t *s) { return (rnd(s) >> 8) * (1.0f / 16777216.0f); }
static inline uint32_t seed_at(uint32_t seed, int it, int i) {
    uint32_t x = seed * 2654435761u ^ (uint32_t)(i + 1) * 2246822519u ^ (uint32_t)(it + 7) * 3266489917u;
    return x ? x : 1u;
}
static inline float ndotray(const Ctx *c, const float *n, float u, float v) {
    return n[0] * (u - c->cx) / c->fx + n[1] * (v - c->cy) / c->fy + n[2];
}

static void load_patch(const Ctx *c, int u, int v, Patch *p) {
    int k = 0;
    float center = c->ref[v * c->w + u], wsum = 0, m = 0, m2 = 0;
    p->u = u; p->v = v;
    for (int j = -HALF; j < HALF; j++)
        for (int i = -HALF; i < HALF; i++, k++) {
            int dx = 2 * i + 1, dy = 2 * j + 1;
            int x = u + dx, y = v + dy;
            x = x < 0 ? 0 : (x >= c->w ? c->w - 1 : x);
            y = y < 0 ? 0 : (y >= c->h ? c->h - 1 : y);
            float val = c->ref[y * c->w + x];
            float wt = expf(-fabsf(val - center) * 8.0f - sqrtf((float)(dx * dx + dy * dy)) * 0.15f);
            p->val[k] = val; p->wt[k] = wt; p->dx[k] = (float)(x - u); p->dy[k] = (float)(y - v);
            wsum += wt; m += wt * val; m2 += wt * val * val;
        }
    p->wsum = wsum;
    p->mean = m / wsum;
    p->var = m2 / wsum - p->mean * p->mean;
}

static float source_cost(const Ctx *c, const Patch *p, const float *n, float z, int s) {
    const float *A = c->A + 9 * s, *b = c->b + 3 * s;
    const float *img = c->src + (size_t)s * c->w * c->h;
    float denom = z * ndotray(c, n, (float)p->u, (float)p->v);
    if (fabsf(denom) < 1e-9f) return BAD;
    float sx = n[0] / c->fx, sy = n[1] / c->fy, s0 = ndotray(c, n, (float)p->u, (float)p->v);
    float inv = 1.0f / denom;
    float wmax = (float)c->w - 1.001f, hmax = (float)c->h - 1.001f;
    const int w = c->w;
    float fx[NS], fy[NS], val[NS];
    int idx[NS], outs[NS];
    for (int k = 0; k < NS; k++) {                          /* where the patch lands */
        float x = (float)p->u + p->dx[k], y = (float)p->v + p->dy[k];
        float t = (s0 + sx * p->dx[k] + sy * p->dy[k]) * inv;
        float X = A[0] * x + A[1] * y + A[2] + b[0] * t;
        float Y = A[3] * x + A[4] * y + A[5] + b[1] * t;
        float W = A[6] * x + A[7] * y + A[8] + b[2] * t;
        float iw = 1.0f / (W > 1e-6f ? W : 1e-6f);
        float px = X * iw, py = Y * iw;
        outs[k] = (W <= 1e-6f) | (px < 0) | (py < 0) | (px > wmax) | (py > hmax);
        px = fminf(fmaxf(px, 0.0f), wmax);
        py = fminf(fmaxf(py, 0.0f), hmax);
        int ix = (int)px, iy = (int)py;
        fx[k] = px - ix; fy[k] = py - iy;
        idx[k] = iy * w + ix;
    }
    int outside = 0;
    for (int k = 0; k < NS; k++) outside += outs[k];
    if (outside > NS / 4) return BAD;
    for (int k = 0; k < NS; k++) {                          /* bilinear lookup */
        float ax = fx[k], ay = fy[k];
        int q = idx[k];
        val[k] = (img[q] * (1 - ax) + img[q + 1] * ax) * (1 - ay)
               + (img[q + w] * (1 - ax) + img[q + w + 1] * ax) * ay;
    }
    float m = 0, m2 = 0, mr = 0;
    for (int k = 0; k < NS; k++) {
        m += p->wt[k] * val[k]; m2 += p->wt[k] * val[k] * val[k]; mr += p->wt[k] * val[k] * p->val[k];
    }
    float mean = m / p->wsum, var = m2 / p->wsum - mean * mean;
    if (var < 1e-6f) return BAD;
    float cov = mr / p->wsum - mean * p->mean;
    return 1.0f - cov / sqrtf(var * p->var);
}

/* Pixels by which (u, v) misses itself after going to source s and back. */
static float geo_error(const Ctx *c, const float *n, float z, int u, int v, int s) {
    const float *A = c->A + 9 * s, *b = c->b + 3 * s;
    const float *B = c->B + 9 * s, *d = c->d + 3 * s;
    float W = z * (A[6] * u + A[7] * v + A[8]) + b[2];
    if (W <= 1e-6f) return GEO_CAP;
    float x = (z * (A[0] * u + A[1] * v + A[2]) + b[0]) / W;
    float y = (z * (A[3] * u + A[4] * v + A[5]) + b[1]) / W;
    int ix = (int)floorf(x + 0.5f), iy = (int)floorf(y + 0.5f);
    if (ix < 0 || iy < 0 || ix >= c->w || iy >= c->h) return GEO_CAP;
    float zs = c->sdepth[((size_t)s * c->h + iy) * c->w + ix];
    if (!(zs > 0)) return GEO_CAP;
    float back = zs * (B[6] * x + B[7] * y + B[8]) + d[2];
    if (back <= 1e-6f) return GEO_CAP;
    float rx = (zs * (B[0] * x + B[1] * y + B[2]) + d[0]) / back - u;
    float ry = (zs * (B[3] * x + B[4] * y + B[5]) + d[1]) / back - v;
    return fminf(sqrtf(rx * rx + ry * ry), GEO_CAP);
}

/* Matching cost of a plane: mean over the two sources that like it best.
 * *photo receives the image part alone, which is what outliers are cut on. */
static float plane_cost(const Ctx *c, const Patch *p, const float *n, float z, float *photo) {
    *photo = BAD;
    if (p->var < 2e-5f) return BAD;                 /* textureless */
    float best = 1e9f, second = 1e9f, best_image = BAD, second_image = BAD;
    for (int s = 0; s < c->n_src; s++) {
        float image = source_cost(c, p, n, z, s), total = image;
        if (c->sdepth) total += c->geo_weight * geo_error(c, n, z, p->u, p->v, s);
        if (total < best) {
            second = best; second_image = best_image;
            best = total; best_image = image;
        } else if (total < second) {
            second = total; second_image = image;
        }
    }
    if (c->n_src == 1) { *photo = best_image; return best; }
    *photo = 0.5f * (best_image + second_image);
    return 0.5f * (best + second);
}

/* Keep the normal unit length and facing the camera. */
static int fix_normal(const Ctx *c, float *n, int u, int v) {
    float len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len < 1e-6f) return 0;
    n[0] /= len; n[1] /= len; n[2] /= len;
    float rx = (u - c->cx) / c->fx, ry = (v - c->cy) / c->fy;
    float cosang = (n[0] * rx + n[1] * ry + n[2]) / sqrtf(rx * rx + ry * ry + 1);
    return cosang < -0.15f;
}

static inline void try_plane(const Ctx *c, const Patch *p, const float *n, float z,
                             float zmin, float zmax, float *bz, float *bn, float *bc,
                             float *bp) {
    if (!(z >= zmin && z <= zmax)) return;
    float photo, cost = plane_cost(c, p, n, z, &photo);
    if (cost < *bc) {
        *bc = cost; *bz = z; *bp = photo;
        bn[0] = n[0]; bn[1] = n[1]; bn[2] = n[2];
    }
}

void patchmatch(int w, int h, int n_src, const float *ref, const float *src,
                const float *A, const float *b, const float *intr,
                float zmin, float zmax, const float *init_depth, int iterations,
                unsigned seed, float *depth, float *normal, float *cost,
                const float *init_normal, const float *sdepth, const float *B,
                const float *d, float geo_weight, float *photo) {
    Ctx c = {w, h, n_src > MAX_SRC ? MAX_SRC : n_src, ref, src, A, b,
             intr[0], intr[1], intr[2], intr[3], sdepth, B, d, geo_weight};
    float imin = 1.0f / zmax, imax = 1.0f / zmin;

#pragma omp parallel for schedule(dynamic, 4)
    for (int v = 0; v < h; v++)
        for (int u = 0; u < w; u++) {
            int i = v * w + u;
            uint32_t st = seed_at(seed, 0, i);
            float z = 0;
            int resume = init_normal && init_depth && init_depth[i] > 0;
            if (init_depth && init_depth[i] > 0)
                z = resume ? init_depth[i] : init_depth[i] * (1.0f + 0.01f * (frand(&st) - 0.5f));
            if (!(z >= zmin && z <= zmax)) z = 1.0f / (imin + (imax - imin) * frand(&st));
            float *n = normal + 3 * i;
            if (resume) {
                memcpy(n, init_normal + 3 * i, 3 * sizeof(float));
            } else {
                do {
                    n[0] = 1.2f * (frand(&st) - 0.5f);
                    n[1] = 1.2f * (frand(&st) - 0.5f);
                    n[2] = -1.0f;
                } while (!fix_normal(&c, n, u, v) && frand(&st) < 0.95f);
            }
            depth[i] = z;
            Patch p;
            load_patch(&c, u, v, &p);
            cost[i] = plane_cost(&c, &p, n, z, &photo[i]);
        }

    static const int off[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1},
                                  {-5, 0}, {5, 0}, {0, -5}, {0, 5}};
    for (int it = 0; it < iterations; it++) {
        float step = 0.04f * powf(0.5f, (float)it);
        for (int color = 0; color < 2; color++) {
#pragma omp parallel for schedule(dynamic, 4)
            for (int v = 0; v < h; v++)
                for (int u = (v + color) & 1; u < w; u += 2) {
                    int i = v * w + u;
                    uint32_t st = seed_at(seed, it + 1, i);
                    Patch p;
                    load_patch(&c, u, v, &p);
                    float bz = depth[i], bc = cost[i], bp = photo[i];
                    float bn[3] = {normal[3 * i], normal[3 * i + 1], normal[3 * i + 2]};

                    for (int k = 0; k < 8; k++) {           /* propagation */
                        int x = u + off[k][0], y = v + off[k][1];
                        if (x < 0 || y < 0 || x >= w || y >= h) continue;
                        int j = y * w + x;
                        if (cost[j] > bc + 0.15f) continue;
                        const float *n = normal + 3 * j;
                        float here = ndotray(&c, n, (float)u, (float)v);
                        if (fabsf(here) < 1e-6f) continue;
                        float z = depth[j] * ndotray(&c, n, (float)x, (float)y) / here;
                        try_plane(&c, &p, n, z, zmin, zmax, &bz, bn, &bc, &bp);
                    }
                    if (bc > 0.02f) {                       /* refinement */
                        float z = bz * (1.0f + step * (2 * frand(&st) - 1));
                        try_plane(&c, &p, bn, z, zmin, zmax, &bz, bn, &bc, &bp);
                        float n[3] = {bn[0] + 8 * step * (frand(&st) - 0.5f),
                                      bn[1] + 8 * step * (frand(&st) - 0.5f), bn[2]};
                        if (fix_normal(&c, n, u, v))
                            try_plane(&c, &p, n, bz, zmin, zmax, &bz, bn, &bc, &bp);
                    }
                    if (bc > 0.35f) {                       /* random restart */
                        float n[3] = {1.2f * (frand(&st) - 0.5f), 1.2f * (frand(&st) - 0.5f), -1.0f};
                        float z = 1.0f / (imin + (imax - imin) * frand(&st));
                        if (fix_normal(&c, n, u, v))
                            try_plane(&c, &p, n, z, zmin, zmax, &bz, bn, &bc, &bp);
                    }
                    depth[i] = bz; cost[i] = bc; photo[i] = bp;
                    normal[3 * i] = bn[0]; normal[3 * i + 1] = bn[1]; normal[3 * i + 2] = bn[2];
                }
        }
    }
}

/* Median of the depths in a square window around each pixel. Zero means no
 * depth: such pixels are neither counted nor filled in. */
void median_filter(int w, int h, const float *depth, int radius, float *out) {
    enum { MAX_R = 4, MAX_N = (2 * MAX_R + 1) * (2 * MAX_R + 1) };
    if (radius > MAX_R) radius = MAX_R;
#pragma omp parallel for schedule(dynamic, 4)
    for (int v = 0; v < h; v++)
        for (int u = 0; u < w; u++) {
            int i = v * w + u;
            out[i] = depth[i];
            if (!(depth[i] > 0)) continue;
            float z[MAX_N];
            int n = 0;
            for (int y = v - radius; y <= v + radius; y++) {
                if (y < 0 || y >= h) continue;
                for (int x = u - radius; x <= u + radius; x++) {
                    if (x < 0 || x >= w) continue;
                    float value = depth[y * w + x];
                    if (!(value > 0)) continue;
                    int k = n++;                    /* insertion sort */
                    while (k > 0 && z[k - 1] > value) { z[k] = z[k - 1]; k--; }
                    z[k] = value;
                }
            }
            out[i] = z[(n - 1) / 2];
        }
}
