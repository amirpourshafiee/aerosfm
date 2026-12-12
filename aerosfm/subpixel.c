/* Subpixel alignment of one image patch to another by Gauss-Newton on the
 * zero mean, unit norm intensity difference (so exposure changes cancel).
 *
 * Pixel convention: the center of array element (i, j) is at (i + 0.5,
 * j + 0.5), as in COLMAP. */
#include <math.h>
#include <string.h>

#define MAX_RADIUS 15
#define MAX_SAMPLES ((2 * MAX_RADIUS + 1) * (2 * MAX_RADIUS + 1))

/* Value and gradient at (x, y). Returns 0 outside the image. */
static inline int sample(const unsigned char *img, int w, int h, float x, float y,
                         float *v, float *gx, float *gy)
{
    x -= 0.5f;
    y -= 0.5f;
    if (!(x >= 0.0f && y >= 0.0f && x < (float)(w - 1) && y < (float)(h - 1)))
        return 0;
    int ix = (int)x, iy = (int)y;
    float fx = x - ix, fy = y - iy;
    const unsigned char *p = img + (size_t)iy * w + ix;
    float a = p[0], b = p[1], c = p[w], d = p[w + 1];
    float top = a + fx * (b - a), bottom = c + fx * (d - c);
    *v = top + fy * (bottom - top);
    *gx = (1 - fy) * (b - a) + fy * (d - c);
    *gy = bottom - top;
    return 1;
}

/* Subtract the mean and return the norm of what is left. */
static float center(float *v, int n)
{
    float mean = 0, norm = 0;
    for (int k = 0; k < n; k++)
        mean += v[k];
    mean /= n;
    for (int k = 0; k < n; k++) {
        v[k] -= mean;
        norm += v[k] * v[k];
    }
    return sqrtf(norm);
}

static void align_one(const unsigned char *ref, int rw, int rh, const unsigned char *tgt,
                      int tw, int th, const double *p, const double *q, const double *A,
                      int radius, double max_shift, double *shift, float *score)
{
    float T[MAX_SAMPLES], I[MAX_SAMPLES], Jx[MAX_SAMPLES], Jy[MAX_SAMPLES];
    float ox[MAX_SAMPLES], oy[MAX_SAMPLES], gx, gy;
    int n = 0;
    shift[0] = shift[1] = 0;
    *score = -1.0f;
    for (int dy = -radius; dy <= radius; dy++)
        for (int dx = -radius; dx <= radius; dx++, n++) {
            if (!sample(ref, rw, rh, (float)(p[0] + dx), (float)(p[1] + dy), &T[n], &gx, &gy))
                return;
            ox[n] = (float)(A[0] * dx + A[1] * dy);
            oy[n] = (float)(A[2] * dx + A[3] * dy);
        }
    float tn = center(T, n);
    if (tn < 2.0f * n / radius) /* flat patch: nothing to align to */
        return;
    for (int k = 0; k < n; k++)
        T[k] /= tn;

    double sx = 0, sy = 0;
    float zncc = -1.0f;
    for (int iter = 0; iter < 20; iter++) {
        for (int k = 0; k < n; k++)
            if (!sample(tgt, tw, th, (float)(q[0] + sx) + ox[k], (float)(q[1] + sy) + oy[k],
                        &I[k], &Jx[k], &Jy[k]))
                return;
        float in = center(I, n);
        center(Jx, n);
        center(Jy, n);
        if (in < 1e-3f)
            return;
        double hxx = 0, hxy = 0, hyy = 0, bx = 0, by = 0, dot = 0;
        for (int k = 0; k < n; k++) {
            float v = I[k] / in, jx = Jx[k] / in, jy = Jy[k] / in;
            float e = T[k] - v;
            hxx += jx * jx;
            hxy += jx * jy;
            hyy += jy * jy;
            bx += jx * e;
            by += jy * e;
            dot += T[k] * v;
        }
        zncc = (float)dot;
        double det = hxx * hyy - hxy * hxy;
        if (det <= 1e-12 * (hxx + hyy) * (hxx + hyy)) /* a straight edge */
            return;
        double stepx = (hyy * bx - hxy * by) / det;
        double stepy = (hxx * by - hxy * bx) / det;
        double len = sqrt(stepx * stepx + stepy * stepy);
        if (len > 1.0) {
            stepx /= len;
            stepy /= len;
        }
        sx += stepx;
        sy += stepy;
        if (sx * sx + sy * sy > max_shift * max_shift)
            return;
        if (len < 0.01)
            break;
    }
    shift[0] = sx;
    shift[1] = sy;
    *score = zncc;
}

/* n independent alignments. Patch i: template around ref_xy[i] in image
 * ref_id[i], searched around tgt_xy[i] in image tgt_id[i], with affine[i]
 * (row major 2x2) mapping template offsets to target offsets. Writes the
 * correction to tgt_xy and the final correlation (-1 when it failed). */
void align_patches(const unsigned char **images, const int *widths, const int *heights, int n,
                   const int *ref_id, const int *tgt_id, const double *ref_xy,
                   const double *tgt_xy, const double *affine, int radius, double max_shift,
                   double *shift, float *score)
{
    if (radius > MAX_RADIUS)
        radius = MAX_RADIUS;
#pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < n; i++) {
        int r = ref_id[i], t = tgt_id[i];
        align_one(images[r], widths[r], heights[r], images[t], widths[t], heights[t],
                  ref_xy + 2 * i, tgt_xy + 2 * i, affine + 4 * i, radius, max_shift,
                  shift + 2 * i, score + i);
    }
}
